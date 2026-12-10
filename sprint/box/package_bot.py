#!/usr/bin/env python3
"""Build the submission ZIP for a bot, and optionally prove the ZIP plays on its own.

    python -m sprint.box.package_bot --kind hybrid --checkpoint runs/v1/ckpt-best.pt \
        --out dist/hybrid-v1.zip --check --python-bin ~/fow-sprint/.venv314/bin

``--kind net`` is the network playing alone; ``--kind hybrid`` is the search
guided by the network.  The ZIP holds ``run.sh`` at its root, the two starter
rule files, the handful of ``sprint`` modules the bot imports and a weights-only
model file.  The hybrid ZIP also carries the C++ sources of the search library
and a ``build.sh`` that compiles them on the arena host and then runs the bot's
self-test, so a library that does not build or load fails the upload instead of
quietly weakening the bot.  Nothing compiled on this machine goes in.

Entries are sorted and carry a fixed timestamp, so the same inputs give the same
bytes.  ``--check`` unpacks the ZIP into an empty directory, runs ``build.sh``
if there is one and plays one game per colour against the starter baseline with
nothing else on the import path.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

import chess
import torch

REPO = Path(__file__).resolve().parents[2]
MAX_ZIP_BYTES = 128 * 1024 * 1024
MAX_EXPANDED_BYTES = 512 * 1024 * 1024
FIXED_TIME = (2026, 1, 1, 0, 0, 0)
BUILD_TIMEOUT_SECONDS = 300  # the arena's own build limit
KINDS = ("net", "hybrid")
SOURCES = (
    "starter/referee.py",
    "starter/uniform_random.py",
    "sprint/__init__.py",
    "sprint/starter_rules.py",
    "sprint/bot/__init__.py",
    "sprint/bot/protocol.py",
    "sprint/bot/encoder.py",
    "sprint/bot/model_io.py",
    "sprint/bot/net_bot.py",
    "sprint/data/__init__.py",
    "sprint/data/features.py",
    "sprint/data/memory.py",
    "sprint/train/__init__.py",
    "sprint/train/model.py",
)
HYBRID_SOURCES = (
    "sprint/bot/search_bot.py",
    "sprint/bot/hybrid_bot.py",
    "sprint/bot/engine_adviser.py",
    "sprint/search/__init__.py",
    "sprint/search/pywrap.py",
    "sprint/search/build.sh",
    "sprint/engine/fow.cpp",
    "sprint/engine/fow.hpp",
)
HYBRID_PATTERNS = ("sprint/search/*.cpp", "sprint/search/*.hpp", "sprint/search/*.h")
EXECUTABLE = ("run.sh", "build.sh")
EVAL_FILE = "eval.json"  # the tuned evaluation's weights inside a hybrid ZIP
NET_FILE = "net.bin"  # the evaluation net added to them
HEAVY_NET_FILE = "net-heavy.bin"  # and the one for beliefs beyond net_max_particles
OPPONENT_FILE = "opp.bin"  # the learned opponent model inside a hybrid ZIP
FORMER_FILE = "former.bin"  # and its larger companion for the heaviest particles
TEAMS_FILE = "teams.bin"  # the teams a team-aware opponent model knows by name
PREPARED_FILE = "sprint/bot/prepared.json"  # stored lines against opponents that repeat themselves (sprint.bot.search_bot)
TRUTH_FILE = "truth.pt"  # a network whose truth head gives the search a second opinion on its candidate moves
ENGINE_DIR = "stockfish"  # the outside engine that advises the search: its sources, compiled by build.sh
ENGINE_BINARY = f"{ENGINE_DIR}/src/stockfish"
ENGINE_KEEP = ("Copying.txt", "AUTHORS")  # of its release, besides src/: the licence travels with the sources
ENGINE_NET_NAME = re.compile(r"nn-[0-9a-f]{12}\.nnue")  # a network file: named after the start of its SHA-256
ENVIRONMENT = "export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1"
RUN_SH = f"""#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
{ENVIRONMENT}
exec python3 -u -m sprint.bot.net_bot --checkpoint model.pt --temperature {{temperature}} "$@"
"""
HYBRID_RUN_SH = f"""#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
{ENVIRONMENT}
# The search library comes from build.sh; never compile it on the game clock.
export FOW_SEARCH_NO_BUILD=1
exec python3 -u -m sprint.bot.hybrid_bot --checkpoint model.pt --seed "$(( (RANDOM << 15) | RANDOM ))" \\
    --variety {{variety}}{{options}} "$@"
"""
HYBRID_BUILD_SH = f"""#!/bin/bash
# Compiles the search library on this host, then proves the bot starts with it.
set -euo pipefail
cd -- "$(dirname -- "$0")"
{ENVIRONMENT}
CXX="${{CXX:-g++}}" bash sprint/search/build.sh
python3 -u -m sprint.bot.hybrid_bot --checkpoint model.pt --self-test
"""
# Stockfish's own Makefile; where there is no make or it fails, the same sources through the compiler directly.
ENGINE_BUILD_SH = f"""# The outside engine that advises the search (GPLv3: {ENGINE_DIR}/Copying.txt), from its own sources.
arch=x86-64-sse41-popcnt
flags="-msse4.1 -mssse3 -msse2 -mpopcnt -DUSE_SSE41 -DUSE_SSSE3 -DUSE_SSE2 -DUSE_POPCNT"
if grep -qw avx2 /proc/cpuinfo 2>/dev/null; then
  arch=x86-64-avx2
  flags="$flags -mavx2 -mbmi -DUSE_AVX2"
fi
made=""
if command -v make > /dev/null; then  # getconf, not nproc: nproc answers 1 under OMP_NUM_THREADS=1
  make -C {ENGINE_DIR}/src -j"$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 2)" build ARCH="$arch" COMP=gcc > {ENGINE_DIR}/build.log 2>&1 \\
      && made=yes
fi
if [ -z "$made" ]; then  # no make here, or it failed
  (cd {ENGINE_DIR}/src && rm -f stockfish \\
      && "${{CXX:-g++}}" -O3 -std=c++17 -DNDEBUG -DIS_64BIT -DUSE_PTHREADS -m64 -funroll-loops -fno-exceptions $flags \\
      *.cpp nnue/*.cpp nnue/features/*.cpp syzygy/*.cpp -o stockfish -lpthread) >> {ENGINE_DIR}/build.log 2>&1 \\
      || {{ tail -n 40 {ENGINE_DIR}/build.log; exit 1; }}
fi
"""
CHECK_SCRIPT = """
import json, sys
sys.path.insert(0, sys.argv[1])
from referee import run_match
bot, base = ['bash', sys.argv[2]], [sys.executable, sys.argv[1] + '/baseline.py', '--seed', '7']
out = []
for white, black, side in ((bot, base, 'white'), (base, bot, 'black')):
    r = run_match(white, black, base=float(sys.argv[3]), increment=float(sys.argv[4]), max_plies=400)
    out.append({'result': r['result'], 'reason': r['reason'], 'plies': len(r['frames']) - 1,
                'failedSide': r.get('failedSide'), 'stderr': r.get('privateDiagnostics', {}).get(side, '')})
print(json.dumps(out))
"""


def slim_checkpoint(checkpoint: Path) -> bytes:
    """Weights and architecture only: no optimizer state, paths or training history."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = saved.get("config", {})
    slim = {"model": saved["model"], "config": {"channels": int(config["channels"]), "blocks": int(config["blocks"])}}
    buffer = io.BytesIO()
    torch.save(slim, buffer)
    return buffer.getvalue()


def _table_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """A JSON object as a dict, refusing a name given twice (the reader would silently keep the last)."""
    table = dict(pairs)
    if len(table) != len(pairs):
        raise ValueError("a key occurs twice")
    return table


def _entry_fault(entry: object) -> str | None:
    """What is wrong with one entry of a prepared table, or None: the bot ignores a faulty one without a word."""
    if not isinstance(entry, dict):
        return "is no object"
    move, fens, wait = entry.get("move"), entry.get("fens"), entry.get("wait")
    if move is None and fens is None:
        return "names neither a move nor positions"
    if move is not None:
        try:
            chess.Move.from_uci(move)
        except (ValueError, TypeError):
            return f"has no move in {move!r}"
    if fens is not None and not (isinstance(fens, list) and fens and all(isinstance(fen, str) for fen in fens)):
        return "must give its positions as a list of FENs"
    if wait is not None:
        numbers = isinstance(wait, list) and len(wait) == 2 and all(
            isinstance(bound, (int, float)) and not isinstance(bound, bool) for bound in wait)
        if not numbers or not 0.0 <= wait[0] <= wait[1]:
            return f"has no window [low, high] in {wait!r}"
    return None


def prepared_table(path: Path) -> bytes:
    """The file's bytes, once it is seen to be a table the bot can use (sprint.bot.search_bot).

    Keys are 32 hex digits (a 16-byte trail hash), none twice; an entry names a move in UCI, a list of
    positions, or both, and may carry a ``wait`` window of two rising numbers.
    """
    try:
        data = path.read_bytes()
        table = json.loads(data, object_pairs_hook=_table_pairs)
    except (OSError, ValueError) as error:
        raise ValueError(f"{path} is no prepared table: {error}") from error
    if not isinstance(table, dict):
        raise ValueError(f"{path} is no prepared table: it must map keys to entries")
    for key, entry in table.items():
        if len(key) != 32 or any(digit not in "0123456789abcdef" for digit in key):
            raise ValueError(f"{path} is no prepared table: the key {key!r} is not 32 hex digits")
        fault = _entry_fault(entry)
        if fault is not None:
            raise ValueError(f"{path} is no prepared table: the entry at {key} {fault}")
    return data


def source_names(kind: str) -> list[str]:
    """Repository files that go into a ZIP of this kind."""
    if kind not in KINDS:
        raise ValueError(f"unknown bot kind {kind!r}; expected one of {KINDS}")
    names = set(SOURCES)
    if kind == "hybrid":
        names.update(HYBRID_SOURCES)
        for pattern in HYBRID_PATTERNS:
            names.update(str(path.relative_to(REPO)) for path in REPO.glob(pattern))
    return sorted(names)


def engine_entries(source: Path, net: Path) -> dict[str, bytes]:
    """The engine's release tarball as ZIP entries under ENGINE_DIR — its src/ and its licence — with its network file."""
    entries: dict[str, bytes] = {}
    with tarfile.open(source) as archive:
        for member in archive.getmembers():
            _, _, inner = member.name.partition("/")  # without the release's own top folder
            if member.isfile() and (inner.startswith("src/") or inner in ENGINE_KEEP):
                entries[f"{ENGINE_DIR}/{inner}"] = archive.extractfile(member).read()
    if f"{ENGINE_DIR}/src/Makefile" not in entries:
        raise ValueError(f"{source.name} holds no src/Makefile: not the engine's sources")
    # The engine's build deletes a network that is not the one its sources name, or whose content does not match
    # its name, and fetches another: on a host with a network that goes unseen, on the arena's the build fails.
    network = net.read_bytes()
    named = ENGINE_NET_NAME.search(entries.get(f"{ENGINE_DIR}/src/evaluate.h", b"").decode(errors="replace"))
    if named is None or named.group(0) != net.name:
        raise ValueError(f"{net.name} is not the network src/evaluate.h names ({named.group(0) if named else 'none'})")
    if net.name != f"nn-{hashlib.sha256(network).hexdigest()[:12]}.nnue":
        raise ValueError(f"{net.name} is not named after its content: a broken download?")
    entries[f"{ENGINE_DIR}/src/{net.name}"] = network
    return entries


def build(checkpoint: Path, out: Path, temperature: float = 0.3, kind: str = "net", variety: int = 0,
          options: dict[str, float] | None = None, eval_weights: Path | None = None,
          opponent_net: Path | None = None, opponent_former: Path | None = None,
          opponent_teams: Path | None = None, eval_net: Path | None = None,
          guide: dict[str, float] | None = None, repertoire: str | None = None,
          eval_net_heavy: Path | None = None, engine_source: Path | None = None,
          engine_net: Path | None = None, truth_checkpoint: Path | None = None,
          prepared: Path | None = None) -> dict[str, object]:
    """Write the ZIP and return its manifest (also saved next to it).

    ``options`` are search-library settings the hybrid bot is started with (``--option NAME=VALUE``);
    ``eval_weights`` is a tuned-evaluation file (sprint.train.tune_eval) it searches with, ``eval_net``
    the net added to it (sprint.train.eval_net; ``eval_net_heavy`` the one for beliefs beyond the option
    net_max_particles) and ``opponent_net`` a learned opponent model
    (sprint.train.train_opp) for its belief; the ZIP's ``build.sh`` then also checks them against the
    library it has just compiled.  ``guide`` are the network guidance's settings (``--guide NAME=VALUE``)
    and ``repertoire`` the opening set-up the bot is started with.  ``engine_source`` (the release tarball
    of Stockfish) and ``engine_net`` (the network file that release embeds) give the bot the engine as its
    adviser (sprint.bot.engine_adviser): ``build.sh`` compiles it on the arena host and the self-test asks it.
    ``truth_checkpoint`` is a network with a truth head (sprint.train.train), weights only like ``model.pt``: the
    bot loads it and the self-test asks it; it speaks in decisions only with the options ``truth_weight`` or
    ``truth_thin`` (``options``).  ``prepared`` is a table of stored lines (sprint.bot.search_bot): it is put
    beside the bot, which reads it at start-up; without one the bot has no stored lines.
    """
    if prepared is not None and kind != "hybrid":
        raise ValueError("a prepared table goes with a hybrid bot only")
    entries: dict[str, bytes] = {name: (REPO / name).read_bytes() for name in source_names(kind)}
    if kind == "hybrid":
        flags = "".join(f" --option {name}={value}" for name, value in sorted((options or {}).items()))
        build_script = HYBRID_BUILD_SH
        if eval_weights is not None:
            entries[EVAL_FILE] = eval_weights.read_bytes()
            flags += f" --eval-weights {EVAL_FILE}"
            build_script = build_script.replace(" --self-test", f" --eval-weights {EVAL_FILE} --self-test")
        if eval_net is not None:
            if eval_weights is None:
                raise ValueError("the evaluation net needs the evaluation weights it corrects")
            entries[NET_FILE] = eval_net.read_bytes()
            flags += f" --eval-net {NET_FILE}"
            build_script = build_script.replace(" --self-test", f" --eval-net {NET_FILE} --self-test")
        if eval_net_heavy is not None:
            if eval_weights is None:
                raise ValueError("the evaluation net needs the evaluation weights it corrects")
            entries[HEAVY_NET_FILE] = eval_net_heavy.read_bytes()
            flags += f" --eval-net-heavy {HEAVY_NET_FILE}"
            build_script = build_script.replace(" --self-test", f" --eval-net-heavy {HEAVY_NET_FILE} --self-test")
        flags += "".join(f" --guide {name}={value}" for name, value in sorted((guide or {}).items()))
        if repertoire is not None:
            flags += f" --repertoire {repertoire}"
        if opponent_net is not None:
            entries[OPPONENT_FILE] = opponent_net.read_bytes()
            flags += f" --opponent-net {OPPONENT_FILE}"
            build_script = build_script.replace(" --self-test", f" --opponent-net {OPPONENT_FILE} --self-test")
        if opponent_teams is not None:
            if opponent_net is None:
                raise ValueError("the teams' vectors need the opponent model they belong to")
            entries[TEAMS_FILE] = opponent_teams.read_bytes()
            flags += f" --opponent-teams {TEAMS_FILE}"
            build_script = build_script.replace(" --self-test", f" --opponent-teams {TEAMS_FILE} --self-test")
        if opponent_former is not None:
            if opponent_net is None:
                raise ValueError("the larger opponent model needs the plain one beside it")
            entries[FORMER_FILE] = opponent_former.read_bytes()
            flags += f" --opponent-former {FORMER_FILE}"
            build_script = build_script.replace(" --self-test", f" --opponent-former {FORMER_FILE} --self-test")
        if truth_checkpoint is not None:
            # A fit on data without the labels saves a truth head as well: random numbers under the same names.
            fitted = torch.load(truth_checkpoint, map_location="cpu", weights_only=True)
            if not any(name.startswith("truth_from.") for name in fitted["model"]) or "loss_truth" not in fitted.get("eval", {}):
                raise ValueError(f"{truth_checkpoint} is no truth network: no truth head in it, or it was not fitted on truth labels")
            entries[TRUTH_FILE] = slim_checkpoint(truth_checkpoint)
            flags += f" --truth-checkpoint {TRUTH_FILE}"
            build_script = build_script.replace(" --self-test", f" --truth-checkpoint {TRUTH_FILE} --self-test")
        if engine_source is not None or engine_net is not None:
            if engine_source is None or engine_net is None:
                raise ValueError("the engine needs both its sources and its network file")
            entries.update(engine_entries(engine_source, engine_net))
            flags += f" --engine {ENGINE_BINARY}"
            build_script = build_script.replace("python3 -u -m sprint.bot.hybrid_bot", ENGINE_BUILD_SH + "python3 -u -m sprint.bot.hybrid_bot")
            build_script = build_script.replace(" --self-test", f" --engine {ENGINE_BINARY} --self-test")
        if prepared is not None:
            entries[PREPARED_FILE] = prepared_table(prepared)
        entries["run.sh"] = HYBRID_RUN_SH.format(variety=variety, options=flags).encode()
        entries["build.sh"] = build_script.encode()
    else:
        entries["run.sh"] = RUN_SH.format(temperature=temperature).encode()
    entries["model.pt"] = slim_checkpoint(checkpoint)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name in sorted(entries):
            info = zipfile.ZipInfo(name, date_time=FIXED_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (0o755 if name in EXECUTABLE else 0o644) << 16
            archive.writestr(info, entries[name])
    expanded = sum(len(data) for data in entries.values())
    if out.stat().st_size > MAX_ZIP_BYTES or expanded > MAX_EXPANDED_BYTES:
        raise ValueError("package exceeds the arena size limits")
    settings: dict[str, object] = {"variety": variety} if kind == "hybrid" else {"temperature": temperature}
    if kind == "hybrid" and options:
        settings["options"] = dict(sorted(options.items()))
    if kind == "hybrid" and eval_weights is not None:
        settings["eval_weights"] = hashlib.sha256(entries[EVAL_FILE]).hexdigest()
    if kind == "hybrid" and eval_net is not None:
        settings["eval_net"] = hashlib.sha256(entries[NET_FILE]).hexdigest()
    if kind == "hybrid" and eval_net_heavy is not None:
        settings["eval_net_heavy"] = hashlib.sha256(entries[HEAVY_NET_FILE]).hexdigest()
    if kind == "hybrid" and guide:
        settings["guide"] = dict(sorted(guide.items()))
    if kind == "hybrid" and repertoire is not None:
        settings["repertoire"] = repertoire
    if kind == "hybrid" and opponent_net is not None:
        settings["opponent_net"] = hashlib.sha256(entries[OPPONENT_FILE]).hexdigest()
    if kind == "hybrid" and opponent_former is not None:
        settings["opponent_former"] = hashlib.sha256(entries[FORMER_FILE]).hexdigest()
    if kind == "hybrid" and opponent_teams is not None:
        settings["opponent_teams"] = hashlib.sha256(entries[TEAMS_FILE]).hexdigest()
    if kind == "hybrid" and truth_checkpoint is not None:
        settings["truth_checkpoint"] = hashlib.sha256(entries[TRUTH_FILE]).hexdigest()
    if kind == "hybrid" and prepared is not None:
        settings["prepared"] = hashlib.sha256(entries[PREPARED_FILE]).hexdigest()
    if kind == "hybrid" and engine_source is not None:
        settings["engine"] = {"source": hashlib.sha256(engine_source.read_bytes()).hexdigest(),
                              "net": hashlib.sha256(engine_net.read_bytes()).hexdigest()}
    manifest = {
        "zip": out.name,
        "zip_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "zip_bytes": out.stat().st_size,
        "expanded_bytes": expanded,
        "kind": kind,
        **settings,
        "entries": {name: hashlib.sha256(data).hexdigest() for name, data in sorted(entries.items())},
    }
    out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def _search_report(stderr: str) -> dict[str, object]:
    """What the search bot's own log says about a game: moves it searched, fallbacks, problems.

    The referee keeps only the tail of stderr, so the first line may be cut short;
    the fallback counter is cumulative, so the last complete line has the total.
    """
    lines = []
    for text in stderr.splitlines():
        if text.startswith("{") and text.endswith("}"):
            try:
                lines.append(json.loads(text))
            except ValueError:
                continue
    return {
        "searched_moves": sum(1 for line in lines if line.get("depth", 0) >= 1),
        "fallbacks": max((int(line.get("fallbacks", 0)) for line in lines), default=0),
        "problems": [text for text in stderr.splitlines() if "problem" in text or text.startswith("[protocol]")],
    }


def check(package: Path, python_bin: Path, base: float = 60.0, increment: float = 1.0) -> dict[str, object]:
    """Unpack into an empty directory, build if asked to, and play both colours against the starter baseline."""
    with tempfile.TemporaryDirectory(prefix="fow-package-check-") as temp:
        with zipfile.ZipFile(package) as archive:
            archive.extractall(temp)
        env = {
            "PATH": os.pathsep.join([str(python_bin), "/usr/bin", "/bin"]),
            "PYTHONDONTWRITEBYTECODE": "1",
            "HOME": temp,
        }
        searching = (Path(temp) / "build.sh").is_file()
        if searching:
            built = subprocess.run(["bash", str(Path(temp) / "build.sh")], cwd="/", env=env, capture_output=True,
                                   text=True, timeout=BUILD_TIMEOUT_SECONDS, check=False)
            if built.returncode != 0:
                raise RuntimeError(f"build.sh failed ({built.returncode}):\n{built.stdout[-2000:]}\n{built.stderr[-2000:]}")
        done = subprocess.run(
            [str(python_bin / "python3"), "-c", CHECK_SCRIPT, str(REPO / "starter"), str(Path(temp) / "run.sh"),
             str(base), str(increment)],
            cwd="/", env=env, capture_output=True, text=True, timeout=1800, check=False,
        )
        if done.returncode != 0:
            raise RuntimeError(f"check run failed:\n{done.stderr[-2000:]}")
        games = json.loads(done.stdout.strip().splitlines()[-1])
        leftovers = sorted(str(path.relative_to(temp)) for path in Path(temp).rglob("*.pyc"))
    passed = all(game["failedSide"] is None and game["result"] in ("1-0", "0-1", "1/2-1/2") for game in games)
    for game in games:
        stderr = game.pop("stderr")
        if searching:
            game.update(_search_report(stderr))
            passed = passed and game["searched_moves"] > 0 and game["fallbacks"] == 0 and not game["problems"]
    return {"passed": passed and not leftovers, "built": searching, "games": games, "bytecode_written": leftovers,
            "python": str(python_bin)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--kind", choices=KINDS, default="net")
    parser.add_argument("--temperature", type=float, default=0.3, help="net: sampling temperature")
    parser.add_argument("--variety", type=int, default=0, help="hybrid: first moves varied among near-equal ones")
    parser.add_argument("--option", action="append", default=[], metavar="NAME=VALUE",
                        help="hybrid: a search-library option to start the bot with (repeatable)")
    parser.add_argument("--eval-weights", type=Path, default=None,
                        help="hybrid: eval.json from sprint.train.tune_eval to search with")
    parser.add_argument("--eval-net", type=Path, default=None,
                        help="hybrid: net.bin from sprint.train.eval_net, added to the --eval-weights evaluation")
    parser.add_argument("--eval-net-heavy", type=Path, default=None,
                        help="hybrid: a (smaller) net.bin for beliefs of more particles than the option net_max_particles")
    parser.add_argument("--guide", action="append", default=[], metavar="NAME=VALUE",
                        help="hybrid: a setting of the network's guidance to start the bot with (repeatable)")
    parser.add_argument("--repertoire", default=None, help="hybrid: the opening set-up to start the bot with")
    parser.add_argument("--opponent-net", type=Path, default=None,
                        help="hybrid: opp.bin from sprint.train.train_opp for the belief")
    parser.add_argument("--opponent-former", type=Path, default=None,
                        help="hybrid: former.bin from sprint.train.train_opp, the larger model for the heaviest particles")
    parser.add_argument("--opponent-teams", type=Path, default=None,
                        help="hybrid: teams.bin, the teams a team-aware opp.bin knows (the bot then guesses its opponent)")
    parser.add_argument("--truth-checkpoint", type=Path, default=None,
                        help="hybrid: a checkpoint with a truth head, the search's second opinion (needs --option truth_weight)")
    parser.add_argument("--prepared", type=Path, default=None,
                        help="hybrid: a table of stored lines, put beside the bot (sprint/bot/prepared.json)")
    parser.add_argument("--engine-source", type=Path, default=None,
                        help="hybrid: Stockfish's release tarball; the bot then takes its advice (needs --engine-net)")
    parser.add_argument("--engine-net", type=Path, default=None,
                        help="hybrid: the network file that release embeds (nn-<hash>.nnue)")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--base", type=float, default=60.0, help="check: base time in seconds")
    parser.add_argument("--increment", type=float, default=1.0, help="check: increment in seconds")
    parser.add_argument("--python-bin", type=Path, default=Path(sys.executable).parent,
                        help="directory whose python3 runs the checked games")
    args = parser.parse_args(argv)
    out = args.out.expanduser()
    options = {name: float(value) for name, _, value in (item.partition("=") for item in args.option)}
    guide = {name: float(value) for name, _, value in (item.partition("=") for item in args.guide)}
    manifest = build(args.checkpoint.expanduser(), out, args.temperature, args.kind, args.variety, options,
                     args.eval_weights.expanduser() if args.eval_weights else None,
                     args.opponent_net.expanduser() if args.opponent_net else None,
                     args.opponent_former.expanduser() if args.opponent_former else None,
                     args.opponent_teams.expanduser() if args.opponent_teams else None,
                     args.eval_net.expanduser() if args.eval_net else None, guide, args.repertoire,
                     args.eval_net_heavy.expanduser() if args.eval_net_heavy else None,
                     args.engine_source.expanduser() if args.engine_source else None,
                     args.engine_net.expanduser() if args.engine_net else None,
                     args.truth_checkpoint.expanduser() if args.truth_checkpoint else None,
                     args.prepared.expanduser() if args.prepared else None)
    sys.stdout.write(json.dumps({k: v for k, v in manifest.items() if k != "entries"}) + "\n")
    if args.check:
        report = check(out, args.python_bin.expanduser(), args.base, args.increment)
        out.with_suffix(".check.json").write_text(json.dumps(report, indent=1) + "\n")
        sys.stdout.write(json.dumps(report) + "\n")
        return 0 if report["passed"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
