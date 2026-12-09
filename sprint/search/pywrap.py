"""ctypes wrapper around libfowsearch (the C interface in ``fowsearch.h``).

    engine = SearchEngine(chess.WHITE, seed=1, max_particles=2000, threads=2)
    engine.observe(view)                    # every observation, in order
    uci, stats = engine.choose(clock, budget)
    engine.record_move(uci)                 # the move that was actually sent

Colours follow python-chess here (``True`` is White); the conversion to the
engine's 0 = white, 1 = black happens in this file and nowhere else.
"""
from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

SEARCH_DIR = Path(__file__).resolve().parent
BUILD_SCRIPT = SEARCH_DIR / "build.sh"
LIBRARY_NAME = "libfowsearch.dylib" if sys.platform == "darwin" else "libfowsearch.so"
DEFAULT_LIBRARY = SEARCH_DIR / "build" / LIBRARY_NAME
# The same library compiled to use the population-count instruction (build.sh makes it on x86-64).
POPCNT_LIBRARY = SEARCH_DIR / "build" / "libfowsearch-popcnt.so"
# And one that may also use 256-bit vectors (the learned opponent model is sums over rows of floats).
AVX2_LIBRARY = SEARCH_DIR / "build" / "libfowsearch-avx2.so"
CPU_INFO = Path("/proc/cpuinfo")
LIBRARY_ENV = "FOW_SEARCH_LIBRARY"  # use this file instead of the default build
NO_BUILD_ENV = "FOW_SEARCH_NO_BUILD"  # set: a missing library is an error, never a compile (arena games)
KEY_BYTES = 80  # FOWSEARCH_KEY_BYTES
UCI_BYTES = 8
STATS_BYTES = 16384
DECISION_BYTES = 65536
SQUARE_PRIOR_SIZE = 64 * 7
MESSAGE_BYTES = 512
MAX_MOVES = 256  # fow::MAX_MOVES
BUILD_TIMEOUT_SECONDS = 600
ERRORS = {-1: "bad argument", -2: "bad state", -3: "no move available", -4: "internal failure"}

_loaded: dict[str, ctypes.CDLL] = {}


class SearchError(RuntimeError):
    """The library refused a call; the message says which and why."""


def build_library() -> Path:
    """Run build.sh; raises with the compiler output if it fails."""
    done = subprocess.run(
        ["bash", str(BUILD_SCRIPT)], capture_output=True, text=True, timeout=BUILD_TIMEOUT_SECONDS, check=False
    )
    if done.returncode != 0 or not DEFAULT_LIBRARY.is_file():
        raise SearchError(f"search build failed ({done.returncode}):\n{done.stdout}\n{done.stderr}")
    return DEFAULT_LIBRARY


def _declare(lib: ctypes.CDLL) -> None:
    handle, text, number = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_double
    numbers = ctypes.POINTER(ctypes.c_double)
    signatures = {
        "fowsearch_version": (text, []),
        "fowsearch_create": (handle, [ctypes.c_int, ctypes.c_ulonglong, ctypes.c_int, ctypes.c_int]),
        "fowsearch_destroy": (None, [handle]),
        "fowsearch_set_option": (ctypes.c_int, [handle, text, number]),
        "fowsearch_get_option": (ctypes.c_int, [handle, text, numbers]),
        "fowsearch_observe": (ctypes.c_int, [handle, text]),
        "fowsearch_record_move": (ctypes.c_int, [handle, text]),
        "fowsearch_choose": (ctypes.c_int, [handle, number, number, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]),
        "fowsearch_last_decision": (ctypes.c_int, [handle, ctypes.c_char_p, ctypes.c_int]),
        "fowsearch_set_root_prior": (ctypes.c_int, [handle, text, numbers, ctypes.c_int]),
        "fowsearch_set_root_risk": (ctypes.c_int, [handle, text, numbers, ctypes.c_int]),
        "fowsearch_set_root_hang": (ctypes.c_int, [handle, text, numbers, ctypes.c_int]),
        "fowsearch_capture_gain": (ctypes.c_int, [text]),
        "fowsearch_game_move_losses": (ctypes.c_int, [text, ctypes.POINTER(ctypes.c_ubyte), ctypes.POINTER(ctypes.c_ubyte),
                                                      ctypes.POINTER(ctypes.c_ubyte), ctypes.POINTER(ctypes.c_short),
                                                      ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]),
        "fowsearch_set_square_prior": (ctypes.c_int, [handle, numbers, number, number]),
        "fowsearch_set_check_probability": (ctypes.c_int, [handle, number, number]),
        "fowsearch_search_weights": (ctypes.c_int, [handle, numbers, ctypes.c_int]),
        "fowsearch_particle_count": (ctypes.c_int, [handle]),
        "fowsearch_particles": (ctypes.c_int, [handle, ctypes.c_int, ctypes.c_int, ctypes.c_char_p, numbers]),
        "fowsearch_weight_of": (number, [handle, text]),
        "fowsearch_belief_stats": (ctypes.c_int, [handle, ctypes.c_char_p, ctypes.c_int]),
        "fowsearch_check": (ctypes.c_int, [handle, ctypes.c_char_p, ctypes.c_int]),
        "fowsearch_reset": (ctypes.c_int, [handle, text, numbers, ctypes.c_int]),
        "fowsearch_debug_captures": (ctypes.c_int, [text, ctypes.c_char_p, ctypes.c_int]),
        "fowsearch_debug_search": (ctypes.c_int, [text, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                                  ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_longlong)]),
        "fowsearch_debug_solve": (ctypes.c_int, [ctypes.c_int, ctypes.c_int, ctypes.c_int, numbers, numbers, numbers,
                                                 ctypes.c_int, number, number, numbers, numbers, numbers]),
        "fowsearch_set_eval_weights": (ctypes.c_int, [handle, ctypes.POINTER(ctypes.c_int), ctypes.c_int]),
        "fowsearch_eval_layout": (ctypes.c_int, [ctypes.c_char_p, ctypes.c_int]),
        "fowsearch_evaluate": (ctypes.c_int, [text, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
                                              ctypes.POINTER(ctypes.c_int)]),
        # A net travels as the bytes of its file: c_char_p hands them over as they are, zeros included.
        "fowsearch_set_eval_net": (ctypes.c_int, [handle, text, ctypes.c_int]),
        "fowsearch_set_eval_net_heavy": (ctypes.c_int, [handle, text, ctypes.c_int]),
        "fowsearch_evaluate_net": (ctypes.c_int, [text, ctypes.POINTER(ctypes.c_int), ctypes.c_int, text, ctypes.c_int,
                                                  ctypes.POINTER(ctypes.c_int)]),
        "fowsearch_game_features": (ctypes.c_int, [text, ctypes.POINTER(ctypes.c_ubyte), ctypes.POINTER(ctypes.c_short),
                                                   ctypes.POINTER(ctypes.c_int), ctypes.c_int]),
        "fowsearch_set_opponent_net": (ctypes.c_int, [handle, ctypes.POINTER(ctypes.c_float), ctypes.c_longlong,
                                                      ctypes.c_int, ctypes.c_int]),
        "fowsearch_set_opponent_context": (ctypes.c_int, [handle, ctypes.POINTER(ctypes.c_float), ctypes.c_int]),
        "fowsearch_set_opponent_teams": (ctypes.c_int, [handle, ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int]),
        "fowsearch_opponent_evidence": (ctypes.c_int, [handle, numbers, ctypes.c_int]),
        "fowsearch_set_opponent_former": (ctypes.c_int, [handle, ctypes.POINTER(ctypes.c_float), ctypes.c_longlong, ctypes.c_int,
                                                         ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]),
        "fowsearch_debug_former_scores": (ctypes.c_int, [text, ctypes.POINTER(ctypes.c_float), ctypes.c_longlong, ctypes.c_int,
                                                         ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, text,
                                                         ctypes.POINTER(ctypes.c_float), ctypes.c_int]),
        "fowsearch_debug_opp_scores": (ctypes.c_int, [text, ctypes.POINTER(ctypes.c_float), ctypes.c_longlong, ctypes.c_int,
                                                      ctypes.c_int, ctypes.POINTER(ctypes.c_ushort), ctypes.c_int,
                                                      ctypes.POINTER(ctypes.c_float)]),
        "fowsearch_game_tokens": (ctypes.c_int, [text, ctypes.POINTER(ctypes.c_int), ctypes.c_int, number, number, number,
                                                 number, ctypes.POINTER(ctypes.c_short), ctypes.POINTER(ctypes.c_short),
                                                 ctypes.POINTER(ctypes.c_ushort), ctypes.POINTER(ctypes.c_ubyte),
                                                 ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_short),
                                                 ctypes.POINTER(ctypes.c_short), ctypes.POINTER(ctypes.c_ubyte), ctypes.c_int,
                                                 ctypes.c_int]),
        "fowsearch_game_tokens_memory": (ctypes.c_int, [text, ctypes.POINTER(ctypes.c_int), ctypes.c_int, number, number, number,
                                                 number, ctypes.POINTER(ctypes.c_short), ctypes.POINTER(ctypes.c_short),
                                                 ctypes.POINTER(ctypes.c_ushort), ctypes.POINTER(ctypes.c_ubyte),
                                                 ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_short),
                                                 ctypes.POINTER(ctypes.c_short), ctypes.POINTER(ctypes.c_ubyte), ctypes.c_int,
                                                 ctypes.c_int, ctypes.POINTER(ctypes.c_short)]),
    }
    for name, (result, arguments) in signatures.items():
        function = getattr(lib, name, None)
        if function is None:  # an older build: whatever needs the function says so when it calls it
            continue
        function.restype = result
        function.argtypes = arguments


def cpu_has(*wanted: str) -> bool:
    """Whether this host's CPU reports all of the given instruction sets (Linux only; False when unknown)."""
    try:
        lines = CPU_INFO.read_text().splitlines()
    except OSError:
        return False
    return any(line.startswith("flags") and set(wanted) <= set(line.split()) for line in lines)


def cpu_counts_bits() -> bool:
    """Whether this host's CPU reports the population-count instruction."""
    return cpu_has("popcnt")


def default_library() -> Path:
    """The build to load when none is named: the fastest copy that exists and that the CPU can run."""
    if AVX2_LIBRARY.is_file() and cpu_has("popcnt", "avx2"):
        return AVX2_LIBRARY
    return POPCNT_LIBRARY if POPCNT_LIBRARY.is_file() and cpu_counts_bits() else DEFAULT_LIBRARY


def load_library(path: str | os.PathLike[str] | None = None) -> ctypes.CDLL:
    """The shared library, built first if the default one does not exist yet (unless NO_BUILD_ENV is set)."""
    chosen = Path(path or os.environ.get(LIBRARY_ENV) or default_library())
    if not chosen.is_file():
        if chosen != DEFAULT_LIBRARY or os.environ.get(NO_BUILD_ENV):
            raise SearchError(f"search library not found: {chosen}")
        build_library()
        chosen = default_library()
    key = str(chosen.resolve())
    if key not in _loaded:
        lib = ctypes.CDLL(key)
        _declare(lib)
        _loaded[key] = lib
    return _loaded[key]


def loaded_libraries() -> list[str]:
    """File names of the builds this process has loaded (for logs: which copy is playing)."""
    return sorted(Path(key).name for key in _loaded)


def library_version(path: str | os.PathLike[str] | None = None) -> str:
    """E.g. "fowsearch 0.1"; ends in "debug" for a FOW_SEARCH_DEBUG build."""
    return load_library(path).fowsearch_version().decode()


def capture_moves(fen: str) -> list[str]:
    """The moves the quiescence search tries in a position (for the tests)."""
    out = ctypes.create_string_buffer(STATS_BYTES)
    if load_library().fowsearch_debug_captures(fen.encode(), out, STATS_BYTES) < 0:
        raise SearchError(f"fowsearch_debug_captures: malformed FEN {fen!r}")
    return out.value.decode().split()


def debug_search(fen: str, depth: int, table_megabytes: int = 0, null_reduction: int = 0,
                 late_reduction: int = 0) -> tuple[int, int]:
    """(score, nodes) of the alpha-beta by itself: every depth up to ``depth``, full window, hand-written evaluation."""
    score, nodes = ctypes.c_int(), ctypes.c_longlong()
    if load_library().fowsearch_debug_search(fen.encode(), depth, table_megabytes, null_reduction, late_reduction,
                                             ctypes.byref(score), ctypes.byref(nodes)) < 0:
        raise SearchError(f"fowsearch_debug_search: bad FEN or arguments ({fen!r})")
    return score.value, nodes.value


def debug_solve(kind: str, payoff: Sequence[Sequence[float]], iterations: int = 1000, model_share: float = 0.0,
                model: Sequence[float] | None = None, tremble: float = 0.0,
                bonus: Sequence[float] | None = None) -> tuple[list[float], list[float]]:
    """(values, my root strategy) of the hidden-information solver on a matrix of my utilities, one particle.

    ``kind`` "theirs": the rows are root moves of mine that the opponent cannot tell apart, the columns its
    replies; one value per row.  "seen": the same, but the opponent sees which move I made.  "mine": one root
    move, the rows are replies that I cannot tell apart, the columns my answers; one value.  ``model`` is the
    learned opponent's probability of each reply; ``tremble`` is how much of every root move the opponent
    reckons with on top of my strategy (0: next to nothing, an equilibrium); ``bonus`` is added to each root
    move's value while my strategy is learned.
    """
    kinds = {"theirs": 0, "mine": 1, "seen": 2}
    rows = len(payoff)
    columns = len(payoff[0]) if rows else 0
    replies = rows if kind == "mine" else columns
    if kind not in kinds or rows == 0 or any(len(row) != columns for row in payoff):
        raise SearchError(f"debug_solve: kind {kind!r} with a {rows}-row matrix that is not rectangular or not known")
    if model is not None and len(model) != replies:
        raise SearchError(f"debug_solve: {len(model)} model probabilities for {replies} replies")
    flat = (ctypes.c_double * (rows * columns))(*[float(value) for row in payoff for value in row])
    given = (ctypes.c_double * replies)(*[float(value) for value in model]) if model is not None else None
    count = 1 if kind == "mine" else rows
    if bonus is not None and len(bonus) != count:
        raise SearchError(f"debug_solve: {len(bonus)} bonuses for {count} root moves")
    extra = (ctypes.c_double * count)(*[float(value) for value in bonus]) if bonus is not None else None
    values, strategy, open_values = (ctypes.c_double * count)(), (ctypes.c_double * count)(), (ctypes.c_double * count)()
    if load_library().fowsearch_debug_solve(kinds[kind], rows, columns, flat, given, extra, iterations,
                                            float(model_share), float(tremble), values, strategy, open_values) < 0:
        raise SearchError("fowsearch_debug_solve: bad arguments")
    return list(values), list(strategy)


def debug_solve_open(kind: str, payoff: Sequence[Sequence[float]], model_share: float = 0.0,
                     model: Sequence[float] | None = None) -> list[float]:
    """The root moves' values in the game of ``debug_solve`` played with nothing hidden."""
    kinds = {"theirs": 0, "mine": 1, "seen": 2}
    rows, columns = len(payoff), len(payoff[0])
    replies = rows if kind == "mine" else columns
    flat = (ctypes.c_double * (rows * columns))(*[float(value) for row in payoff for value in row])
    given = (ctypes.c_double * replies)(*[float(value) for value in model]) if model is not None else None
    count = 1 if kind == "mine" else rows
    values, strategy, open_values = (ctypes.c_double * count)(), (ctypes.c_double * count)(), (ctypes.c_double * count)()
    if load_library().fowsearch_debug_solve(kinds[kind], rows, columns, flat, given, None, 1, float(model_share), 0.0,
                                            values, strategy, open_values) < 0:
        raise SearchError("fowsearch_debug_solve: bad arguments")
    return list(open_values)


def eval_layout() -> list[str]:
    """Names of the tuned evaluation's features, in the order its weights use."""
    out = ctypes.create_string_buffer(STATS_BYTES)
    if load_library().fowsearch_eval_layout(out, STATS_BYTES) < 0:
        raise SearchError("fowsearch_eval_layout failed")
    return out.value.decode().split()


def eval_weight_count() -> int:
    """Length of the flat weight list: piece-square tables, both feature sets and the tempo, for two game phases."""
    return 2 * 6 * 64 + 4 * len(eval_layout()) + 2


def read_eval_weights(path: str | os.PathLike[str]) -> list[int]:
    """The weights in a file written by sprint.train.tune_eval, laid out for this library's features.

    A file fitted before the library gained a feature is still good: the features it does not
    know weigh nothing.  A file that names a feature the library does not compute is refused.
    """
    saved = json.loads(Path(path).read_text())
    known, layout = list(saved.get("features") or []), eval_layout()
    unknown = sorted(set(known) - set(layout))
    if unknown or len(set(known)) != len(known):
        raise SearchError(f"{path}: fitted for features this library does not compute: {unknown or 'duplicates'}")
    weights = [int(value) for value in saved["weights"]]
    squares = 2 * 6 * 64
    if len(weights) != squares + 4 * len(known) + 2:
        raise SearchError(f"{path}: {len(weights)} weights for {len(known)} features")
    column = {name: index for index, name in enumerate(known)}
    out = weights[:squares]
    for block in range(4):  # own and other, each for the two ends of the game
        start = squares + block * len(known)
        out.extend(weights[start + column[name]] if name in column else 0 for name in layout)
    return out + weights[-2:]


EVAL_NET_MAGIC = b"FOWNET1\0"  # net.bin: this, four little-endian int32 (H, D, out_bias, N), int16 weights, N bytes of names
EVAL_NET_HEADER = 24
START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"  # what a net file is tried on


def read_eval_net(path: str | os.PathLike[str]) -> bytes:
    """The bytes of an evaluation net written by sprint.train.eval_net, checked by the library (evalnet.hpp).

    A net with dense inputs is good for the features it was fitted to and no others: unlike a weights
    file, one that names another list of features than this library's is refused.
    """
    raw = Path(path).read_bytes()
    if len(raw) < EVAL_NET_HEADER or raw[:len(EVAL_NET_MAGIC)] != EVAL_NET_MAGIC:
        raise SearchError(f"{path}: not an evaluation net file")
    hidden, dense, _, text = (int.from_bytes(raw[at:at + 4], "little", signed=True) for at in range(8, EVAL_NET_HEADER, 4))
    weights = (ctypes.c_int * eval_weight_count())()
    score = ctypes.c_int()
    if load_library().fowsearch_evaluate_net(START_FEN.encode(), weights, len(weights), raw, len(raw),
                                             ctypes.byref(score)) < 0:
        raise SearchError(f"{path}: the library refuses this evaluation net: {len(raw)} bytes for {hidden} hidden units, "
                          f"{dense} dense inputs and {text} bytes of feature names (the library's own "
                          f"{len(eval_layout())} features make {2 * len(eval_layout()) + 1} inputs)")
    return raw


def evaluate(fen: str, weights: Sequence[int] | None = None, net: bytes | None = None) -> int:
    """The static score of a position for its side to move; tuned with ``weights``, hand-written without.

    ``net`` (see read_eval_net) is added to the tuned score as a search adds it; it needs the weights.
    """
    values = (ctypes.c_int * max(1, len(weights or ())))(*(weights or ()))
    score = ctypes.c_int()
    if net is not None:
        if load_library().fowsearch_evaluate_net(fen.encode(), values, len(weights or ()), bytes(net), len(net),
                                                 ctypes.byref(score)) < 0:
            raise SearchError(f"fowsearch_evaluate_net: bad FEN, weight count or net ({fen!r})")
        return score.value
    if load_library().fowsearch_evaluate(fen.encode(), values, len(weights or ()), ctypes.byref(score)) < 0:
        raise SearchError(f"fowsearch_evaluate: bad FEN or weight count ({fen!r})")
    return score.value


def game_features(moves: Sequence[str]) -> tuple[int, ctypes.Array, ctypes.Array, ctypes.Array]:
    """Fitting data for a game: (rows, boards, features, phases), one row per position before a move.

    The arrays are ctypes buffers of rows * 64 bytes, rows * 2 * len(eval_layout()) shorts and
    rows ints (see fowsearch_game_features).
    """
    capacity = len(moves)
    width = 2 * len(eval_layout())
    boards = (ctypes.c_ubyte * (64 * max(1, capacity)))()
    features = (ctypes.c_short * (width * max(1, capacity)))()
    phases = (ctypes.c_int * max(1, capacity))()
    rows = load_library().fowsearch_game_features(" ".join(moves).encode(), boards, features, phases, capacity)
    if rows < 0:
        raise SearchError("fowsearch_game_features: a move in the list cannot be played")
    return rows, boards, features, phases


OPP_MAX_TOKENS = 36   # oppnet.hpp: kOppMaxTokens
OPP_MAX_LEGAL = 128   # kOppMaxLegal
OPP_MEMORY_TOKENS = 64 * 6  # oppnet.hpp: kOppMemoryTokens
OPP_MAX_MEMORY = 16         # kOppMaxMemory
OPP_TOKENS = 64 * 24 + 4
OPP_RELATION_TOKENS = 64 * 96 + 4   # a model told which pieces are attacked and which are guarded (kOppRelationTokens)
OPP_CLASSES = 64 * 64


OPP_MAGIC = b"FOWO"    # opp.bin: this, three little-endian int32 (version, first, second), then float32 weights
OPP_VERSION = 1


def opp_flat_size(first: int, second: int, relations: bool = False) -> int:
    """Floats in the flat layout of an opponent network with these hidden widths (OppNet::flat_size)."""
    tokens = OPP_RELATION_TOKENS if relations else OPP_TOKENS
    return tokens * first + first + second * first + second + OPP_CLASSES * second + OPP_CLASSES


def write_opponent_net(path: str | os.PathLike[str], first: int, second: int, flat: Sequence[float]) -> None:
    import numpy as np

    weights = np.asarray(flat, dtype="<f4").ravel()
    if weights.size not in (opp_flat_size(first, second), opp_flat_size(first, second, True)):
        raise SearchError(f"{weights.size} weights for hidden widths {first} and {second}")
    Path(path).write_bytes(OPP_MAGIC + np.asarray([OPP_VERSION, first, second], dtype="<i4").tobytes() + weights.tobytes())


def read_opponent_net(path: str | os.PathLike[str]) -> tuple[int, int, "np.ndarray"]:
    """(first, second, weights) of a learned opponent model written by sprint.train.train_opp."""
    import numpy as np

    raw = Path(path).read_bytes()
    if len(raw) < 16 or raw[:4] != OPP_MAGIC:
        raise SearchError(f"{path}: not an opponent network file")
    version, first, second = (int(v) for v in np.frombuffer(raw, dtype="<i4", count=3, offset=4))
    weights = np.frombuffer(raw, dtype="<f4", offset=16)
    if (version != OPP_VERSION or first <= 0 or second <= 0
            or weights.size not in (opp_flat_size(first, second), opp_flat_size(first, second, True))):
        raise SearchError(f"{path}: version {version}, widths {first}/{second}, {weights.size} weights")
    if not np.isfinite(weights).all():
        raise SearchError(f"{path}: weights that are not numbers")
    return first, second, weights


MEMORY_MAGIC = b"FOWM"  # memory.bin: this, three little-endian int32 (version, rows, width), then float32 rows


def write_opponent_memory(path: str | os.PathLike[str], table: "np.ndarray") -> None:
    """The first-layer vectors of remembered pieces (train_opp.py --memory): one row per square and piece type."""
    import numpy as np

    values = np.asarray(table, dtype="<f4")
    if values.ndim != 2 or values.shape[0] != OPP_MEMORY_TOKENS or not np.isfinite(values).all():
        raise SearchError(f"not a table of memory vectors: shape {values.shape}")
    Path(path).write_bytes(MEMORY_MAGIC + np.asarray([OPP_VERSION, *values.shape], dtype="<i4").tobytes() + values.tobytes())


def read_opponent_memory(path: str | os.PathLike[str]) -> "np.ndarray":
    import numpy as np

    raw = Path(path).read_bytes()
    if len(raw) < 16 or raw[:4] != MEMORY_MAGIC:
        raise SearchError(f"{path}: not a memory table file")
    version, rows, width = (int(v) for v in np.frombuffer(raw, dtype="<i4", count=3, offset=4))
    values = np.frombuffer(raw, dtype="<f4", offset=16)
    if version != OPP_VERSION or rows != OPP_MEMORY_TOKENS or width <= 0 or values.size != rows * width or not np.isfinite(values).all():
        raise SearchError(f"{path}: version {version}, {rows} rows of {width}, {values.size} numbers")
    return values.reshape(rows, width)


TEAMS_MAGIC = b"FOWT"   # teams.bin: this, three little-endian int32 (version, rows, width), then float32 rows


def write_opponent_teams(path: str | os.PathLike[str], table: "np.ndarray") -> None:
    """The first-layer vectors of the teams a team-aware network knows, one per row; the last row is anybody else."""
    import numpy as np

    values = np.asarray(table, dtype="<f4")
    if values.ndim != 2 or values.shape[0] < 2 or not np.isfinite(values).all():
        raise SearchError(f"not a table of team vectors: shape {values.shape}")
    Path(path).write_bytes(TEAMS_MAGIC + np.asarray([OPP_VERSION, *values.shape], dtype="<i4").tobytes() + values.tobytes())


def read_opponent_teams(path: str | os.PathLike[str]) -> "np.ndarray":
    import numpy as np

    raw = Path(path).read_bytes()
    if len(raw) < 16 or raw[:4] != TEAMS_MAGIC:
        raise SearchError(f"{path}: not a team table file")
    version, rows, width = (int(v) for v in np.frombuffer(raw, dtype="<i4", count=3, offset=4))
    values = np.frombuffer(raw, dtype="<f4", offset=16)
    if version != OPP_VERSION or rows < 2 or width <= 0 or values.size != rows * width or not np.isfinite(values).all():
        raise SearchError(f"{path}: version {version}, {rows} rows of {width}, {values.size} numbers")
    return values.reshape(rows, width)


FORMER_MAGIC = b"FOWF"  # former.bin: this, six little-endian int32 (version, width, layers, heads, inner, key), float32 weights


def former_flat_size(width: int, layers: int, inner: int, key: int) -> int:
    """Floats in the flat layout of the larger opponent model (OppFormer::flat_size)."""
    block = 4 * width + 4 * (width * width + width) + (inner * width + inner) + (width * inner + width)
    return OPP_TOKENS * width + layers * block + 2 * width + 2 * (key * width + key) + 64 * key


def write_opponent_former(path: str | os.PathLike[str], shape: Sequence[int], flat: Sequence[float]) -> None:
    import numpy as np

    width, layers, heads, inner, key = (int(v) for v in shape)
    weights = np.asarray(flat, dtype="<f4").ravel()
    if weights.size != former_flat_size(width, layers, inner, key):
        raise SearchError(f"{weights.size} weights for a former of shape {tuple(shape)}")
    header = np.asarray([OPP_VERSION, width, layers, heads, inner, key], dtype="<i4").tobytes()
    Path(path).write_bytes(FORMER_MAGIC + header + weights.tobytes())


def read_opponent_former(path: str | os.PathLike[str]) -> tuple[tuple[int, int, int, int, int], "np.ndarray"]:
    """((width, layers, heads, inner, key), weights) of a larger opponent model written by sprint.train.train_opp."""
    import numpy as np

    raw = Path(path).read_bytes()
    if len(raw) < 28 or raw[:4] != FORMER_MAGIC:
        raise SearchError(f"{path}: not an opponent former file")
    version, width, layers, heads, inner, key = (int(v) for v in np.frombuffer(raw, dtype="<i4", count=6, offset=4))
    weights = np.frombuffer(raw, dtype="<f4", offset=28)
    if (version != OPP_VERSION or min(width, layers, heads, inner, key) <= 0 or width % heads
            or weights.size != former_flat_size(width, layers, inner, key)):
        raise SearchError(f"{path}: version {version}, shape {(width, layers, heads, inner, key)}, {weights.size} weights")
    if not np.isfinite(weights).all():
        raise SearchError(f"{path}: weights that are not numbers")
    return (width, layers, heads, inner, key), weights


def former_scores(fen: str, former: tuple[Sequence[int], "np.ndarray"], moves: Sequence[str]) -> list[float]:
    """The larger opponent model's scores for moves (UCI) of a position."""
    import numpy as np

    (width, layers, heads, inner, key), weights = former
    weights = np.ascontiguousarray(weights, dtype=np.float32)
    out = (ctypes.c_float * max(1, len(moves)))()
    done = load_library().fowsearch_debug_former_scores(
        fen.encode(), weights.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), weights.size, width, layers, heads, inner, key,
        " ".join(moves).encode(), out, len(moves))
    if done != len(moves):
        raise SearchError(f"fowsearch_debug_former_scores: bad FEN, moves or weights ({fen!r})")
    return list(out)[:len(moves)]


def opp_scores(fen: str, net: tuple[int, int, "np.ndarray"], classes: Sequence[int]) -> list[float]:
    """The opponent network's scores for move classes (from * 64 + to from the mover's side) of a position."""
    import numpy as np

    first, second, weights = net
    weights = np.ascontiguousarray(weights, dtype=np.float32)
    wanted = (ctypes.c_ushort * max(1, len(classes)))(*classes)
    out = (ctypes.c_float * max(1, len(classes)))()
    if load_library().fowsearch_debug_opp_scores(fen.encode(), weights.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                                 weights.size, first, second, wanted, len(classes), out) < 0:
        raise SearchError(f"fowsearch_debug_opp_scores: bad FEN, classes or weights ({fen!r})")
    return list(out)[:len(classes)]


def game_tokens(moves: Sequence[str], weights: Sequence[int] | None = None, strength: float = 0.75,
                capture_weight: float = 1.0, check_weight: float = 0.4, castle_weight: float = 12.0,
                relations: bool = False, memory: bool = False) -> dict:
    """Fitting data of the learned opponent model for a game, one row per position before a move.

    numpy arrays: ``tokens`` (rows, 36) int16, ``history`` (rows, 4) int16, ``legal`` (rows, 128) uint16,
    ``flags`` (rows, 128) uint8, ``hand`` (rows, 128) float32 (the hand-written model's weights; only with
    ``weights``), ``counts`` and ``played`` (rows,) int16, ``quiet`` (rows,) uint8 — see fowsearch_game_tokens;
    with ``memory`` also ``memory`` (rows, 16) int16, the pieces the mover remembers from earlier turns.
    """
    import numpy as np

    rows = max(1, len(moves))
    tokens = np.empty((rows, OPP_MAX_TOKENS), dtype=np.int16)
    history = np.empty((rows, 4), dtype=np.int16)
    legal = np.empty((rows, OPP_MAX_LEGAL), dtype=np.uint16)
    flags = np.empty((rows, OPP_MAX_LEGAL), dtype=np.uint8)
    hand = np.zeros((rows, OPP_MAX_LEGAL), dtype=np.float32) if weights else None
    counts = np.empty(rows, dtype=np.int16)
    played = np.empty(rows, dtype=np.int16)
    quiet = np.empty(rows, dtype=np.uint8)
    remembered = np.empty((rows, OPP_MAX_MEMORY), dtype=np.int16) if memory else None
    values = (ctypes.c_int * max(1, len(weights or ())))(*(weights or ()))
    pointer = lambda array, kind: array.ctypes.data_as(ctypes.POINTER(kind))
    done = load_library().fowsearch_game_tokens_memory(
        " ".join(moves).encode(), values, len(weights or ()), strength, capture_weight, check_weight, castle_weight,
        pointer(tokens, ctypes.c_short), pointer(history, ctypes.c_short), pointer(legal, ctypes.c_ushort),
        pointer(flags, ctypes.c_ubyte), pointer(hand, ctypes.c_float) if hand is not None else None,
        pointer(counts, ctypes.c_short), pointer(played, ctypes.c_short), pointer(quiet, ctypes.c_ubyte), len(moves),
        int(relations), pointer(remembered, ctypes.c_short) if remembered is not None else None)
    if done != len(moves):
        raise SearchError("fowsearch_game_tokens: a move in the list cannot be played")
    out = {"tokens": tokens[:done], "history": history[:done], "legal": legal[:done], "flags": flags[:done],
           "counts": counts[:done], "played": played[:done], "quiet": quiet[:done]}
    if remembered is not None:
        out["memory"] = remembered[:done]
    if hand is not None:
        out["hand"] = hand[:done]
    return out


def capture_gain(fen: str) -> int:
    """Centipawns (0..1000) the side to move can win by captures and promotions alone."""
    gain = load_library().fowsearch_capture_gain(fen.encode())
    if gain < 0:
        raise SearchError(f"fowsearch_capture_gain: malformed FEN {fen!r}")
    return gain


def game_move_losses(moves: Sequence[str]) -> list[dict[tuple[int, int, int], int]]:
    """For every position of a game (before each move): {(from, to, promotion piece type or 0): centipawns
    the reply to that move can win by captures}, over all the moves available there."""
    capacity = len(moves)
    move_capacity = MAX_MOVES * max(1, capacity)
    squares = ctypes.c_ubyte * move_capacity
    origin, target, promo = squares(), squares(), squares()
    loss = (ctypes.c_short * move_capacity)()
    counts = (ctypes.c_int * max(1, capacity))()
    rows = load_library().fowsearch_game_move_losses(" ".join(moves).encode(), origin, target, promo, loss, counts,
                                                     move_capacity, capacity)
    if rows < 0:
        raise SearchError("fowsearch_game_move_losses: a move in the list cannot be played")
    out, start = [], 0
    for row in range(rows):
        stop = start + counts[row]
        out.append({(origin[i], target[i], promo[i]): loss[i] for i in range(start, stop)})
        start = stop
    return out


class SearchEngine:
    """Belief and search for one side of one game."""

    def __init__(
        self,
        white: bool,
        seed: int = 1,
        max_particles: int = 2000,
        threads: int = 1,
        library: str | os.PathLike[str] | None = None,
    ) -> None:
        self._lib = load_library(library)
        self.white = bool(white)
        self._handle = self._lib.fowsearch_create(0 if white else 1, seed, max_particles, threads)
        if not self._handle:
            raise SearchError(f"fowsearch_create({white=}, {seed=}, {max_particles=}, {threads=}) failed")

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.fowsearch_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> SearchEngine:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def _call(self, name: str, *arguments: object) -> int:
        code = getattr(self._lib, name)(self._handle, *arguments)
        if code < 0:
            raise SearchError(f"{name} failed: {ERRORS.get(code, code)}")
        return code

    # ------------------------------------------------------------------ playing

    def set_option(self, name: str, value: float) -> None:
        self._call("fowsearch_set_option", name.encode(), float(value))

    def get_option(self, name: str) -> float:
        value = ctypes.c_double()
        self._call("fowsearch_get_option", name.encode(), ctypes.byref(value))
        return value.value

    def observe(self, view: str) -> None:
        self._call("fowsearch_observe", view.encode())

    def record_move(self, uci: str) -> None:
        self._call("fowsearch_record_move", uci.encode())

    def choose(self, clock: float, budget: float) -> tuple[str, dict]:
        """(move in UCI, statistics) within about ``budget`` seconds."""
        uci = ctypes.create_string_buffer(UCI_BYTES)
        stats = ctypes.create_string_buffer(STATS_BYTES)
        self._call("fowsearch_choose", float(clock), float(budget), uci, stats, STATS_BYTES)
        return uci.value.decode(), json.loads(stats.value.decode() or "{}")

    def last_decision(self) -> dict:
        """The latest choose() with every root move under "top" (m, v, l, h, p)."""
        text = ctypes.create_string_buffer(DECISION_BYTES)
        self._call("fowsearch_last_decision", text, DECISION_BYTES)
        return json.loads(text.value.decode())

    def set_eval_weights(self, weights: Sequence[int] | None) -> None:
        """Search with the tuned evaluation and these weights (see read_eval_weights); None: the hand-written one."""
        values = (ctypes.c_int * max(1, len(weights or ())))(*(weights or ()))
        self._call("fowsearch_set_eval_weights", values, len(weights or ()))

    def set_eval_net(self, data: bytes | None) -> None:
        """Add a net to the tuned evaluation (see read_eval_net); None removes it.  It counts only with weights set."""
        self._call("fowsearch_set_eval_net", bytes(data or b""), len(data or b""))

    def set_eval_net_heavy(self, data: bytes | None) -> None:
        """The net for beliefs of more particles than the option net_max_particles (None: the tuned evaluation alone there)."""
        self._call("fowsearch_set_eval_net_heavy", bytes(data or b""), len(data or b""))

    def set_opponent_net(self, net: tuple[int, int, "np.ndarray"] | None) -> None:
        """Weight the other side's moves in the belief by a learned model (see read_opponent_net); None: the hand-written one."""
        if net is None:
            self._call("fowsearch_set_opponent_net", None, 0, 0, 0)
            return
        import numpy as np

        first, second, weights = net
        weights = np.ascontiguousarray(weights, dtype=np.float32)
        self._call("fowsearch_set_opponent_net", weights.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), weights.size,
                   first, second)

    def set_opponent_context(self, context: Sequence[float] | None) -> None:
        """Tell a network fitted with the teams' names who the opponent is (its first-layer vector); None: not said."""
        if context is None:
            self._call("fowsearch_set_opponent_context", None, 0)
            return
        import numpy as np

        values = np.ascontiguousarray(context, dtype=np.float32)
        self._call("fowsearch_set_opponent_context", values.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), values.size)

    def set_opponent_teams(self, table: "np.ndarray | None") -> None:
        """The teams a team-aware network knows, one first-layer vector per row (the last: anybody else); None removes them."""
        if table is None:
            self._call("fowsearch_set_opponent_teams", None, 0, 0)
            return
        import numpy as np

        values = np.ascontiguousarray(table, dtype=np.float32)
        self._call("fowsearch_set_opponent_teams", values.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), values.shape[0],
                   values.shape[1])

    def opponent_evidence(self) -> list[float]:
        """Per team given to set_opponent_teams: summed log-likelihood of what was observed (differences count); [] before any."""
        capacity = 256
        out = (ctypes.c_double * capacity)()
        count = self._call("fowsearch_opponent_evidence", out, capacity)
        return list(out)[:min(count, capacity)]

    def set_opponent_former(self, former: tuple[Sequence[int], "np.ndarray"] | None) -> None:
        """Give the belief the larger opponent model for its heaviest particles (see read_opponent_former); None removes it."""
        if former is None:
            self._call("fowsearch_set_opponent_former", None, 0, 0, 0, 0, 0, 0)
            return
        import numpy as np

        (width, layers, heads, inner, key), weights = former
        weights = np.ascontiguousarray(weights, dtype=np.float32)
        self._call("fowsearch_set_opponent_former", weights.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), weights.size,
                   width, layers, heads, inner, key)

    def set_root_prior(self, prior: Mapping[str, float] | None) -> None:
        """Probabilities for the next choice, by UCI move; None or empty clears them."""
        items = list((prior or {}).items())
        values = (ctypes.c_double * max(1, len(items)))(*[float(p) for _, p in items])
        self._call("fowsearch_set_root_prior", " ".join(uci for uci, _ in items).encode(), values, len(items))

    def set_root_risk(self, risk: Mapping[str, float] | None) -> None:
        """Chance that each listed move (UCI) leaves my king capturable, for the next choice only.

        It counts in the final choice with the weight of the option ``risk_strength``; None or empty clears it.
        """
        items = list((risk or {}).items())
        values = (ctypes.c_double * max(1, len(items)))(*[float(p) for _, p in items])
        self._call("fowsearch_set_root_risk", " ".join(uci for uci, _ in items).encode(), values, len(items))

    def set_root_hang(self, hang: Mapping[str, float] | None) -> None:
        """Expected material the reply to each listed move (UCI) wins, as a share of 1000 centipawns, for the
        next choice only.  It counts with the weight of the option ``hang_strength``; None or empty clears it."""
        items = list((hang or {}).items())
        values = (ctypes.c_double * max(1, len(items)))(*[float(p) for _, p in items])
        self._call("fowsearch_set_root_hang", " ".join(uci for uci, _ in items).encode(), values, len(items))

    def set_square_prior(
        self, log_prob: Sequence[float] | None, thin_strength: float = 0.0, weight_strength: float = 0.0
    ) -> None:
        """A guess at the hidden squares, in force until replaced; None removes it.

        ``log_prob`` holds 64 x 7 log-probabilities, row-major [square a1..h8][class]
        (class 0 = no enemy piece, 1..6 = enemy pawn..king); a flat sequence or
        anything with ``ravel()`` such as a NumPy array.  Set it before feeding the
        observations it should help with.  See fowsearch.h for the two strengths.
        """
        if log_prob is None:
            self._call("fowsearch_set_square_prior", None, 0.0, 0.0)
            return
        flat = log_prob.ravel() if hasattr(log_prob, "ravel") else log_prob
        if len(flat) != SQUARE_PRIOR_SIZE:
            self._call("fowsearch_set_square_prior", None, 0.0, 0.0)  # nothing stays in force
            raise ValueError(f"a square prior has {SQUARE_PRIOR_SIZE} entries (64 squares x 7 classes), got {len(flat)}")
        values = (ctypes.c_double * SQUARE_PRIOR_SIZE)(*[float(value) for value in flat])
        self._call("fowsearch_set_square_prior", values, float(thin_strength), float(weight_strength))

    def set_check_probability(self, probability: float | None, strength: float = 0.0) -> None:
        """The network's "I am in check now" for the next choose(); None (or < 0) clears it.

        The particles in which my king is attacked are rescaled as a group towards
        that probability: their weight m becomes (1 - strength) * m + strength * p.
        """
        self._call("fowsearch_set_check_probability", -1.0 if probability is None else float(probability), float(strength))

    # --------------------------------------------------------------- inspection

    def search_weights(self) -> list[float]:
        """The weight choose() would give each particle now (square prior and check probability applied)."""
        count = self.particle_count()
        weights = (ctypes.c_double * max(1, count))()
        written = self._call("fowsearch_search_weights", weights, count)
        return [weights[i] for i in range(written)]

    def particle_count(self) -> int:
        return self._call("fowsearch_particle_count")

    def particles(self) -> list[tuple[str, float]]:
        """(position key, weight) of every particle; see fowsearch.h for the key."""
        count = self.particle_count()
        keys = ctypes.create_string_buffer(max(1, count) * KEY_BYTES)
        weights = (ctypes.c_double * max(1, count))()
        written = self._call("fowsearch_particles", 0, count, keys, weights)
        raw = keys.raw
        return [
            (raw[i * KEY_BYTES : (i + 1) * KEY_BYTES].split(b"\0", 1)[0].decode(), weights[i]) for i in range(written)
        ]

    def weight_of(self, fen: str) -> float:
        weight = self._lib.fowsearch_weight_of(self._handle, fen.encode())
        if weight < 0:
            raise SearchError(f"fowsearch_weight_of: malformed FEN {fen!r}")
        return weight

    def stats(self) -> dict:
        text = ctypes.create_string_buffer(STATS_BYTES)
        self._call("fowsearch_belief_stats", text, STATS_BYTES)
        return json.loads(text.value.decode())

    def check(self) -> str:
        """Empty if every belief invariant holds, else what is wrong."""
        message = ctypes.create_string_buffer(MESSAGE_BYTES)
        return message.value.decode() if self._call("fowsearch_check", message, MESSAGE_BYTES) else ""

    def reset(self, fens: Sequence[str], weights: Sequence[float] | None = None) -> None:
        """Continue from known positions (same side to move in all of them)."""
        values = None if weights is None else (ctypes.c_double * len(fens))(*weights)
        self._call("fowsearch_reset", "\n".join(fens).encode(), values, len(fens))
