#!/usr/bin/env python3
"""Is the live opponent model out of date?  opp-a on the moves teams play now, against its figures at fitting time.

    PYTHONPATH=~/fow-sprint/repo python stale.py REPLAYS OPP_BIN LEADERBOARD [SINCE=2026-11-21] [OLD_FROM=2026-11-10]

opp-a was fitted on archive games up to 2026-11-20 (one game in 20 held out, by the hash of its id).  The rows
are the ones sprint.data.build_oppdata makes and the number is the one the belief lives on, as
sprint.train.train_opp.evaluate reports it: -log P(move played | the moves the other side cannot tell from it),
with the belief's floor mixed in, on the moves that changed nothing in the other side's view ("quiet"), in
nats.  Two sets of games are scored, team by team (movers rated 1850 or more on the given leaderboard):

  new   games played from SINCE on -- none of them was in the fit (a game dated earlier is refused)
  old   the HELD-OUT games of the old archive played from OLD_FROM on -- the like-for-like figure at fitting time

and next to the network the hand-written model and a uniform guess, which say how hard a team's moves are to
call at all.  A team whose new figure stands well above its old one is a team the model no longer knows.
One-off analysis script; a few minutes on one core for 5,000 games.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from sprint.data.build_dataset import game_index_for
from sprint.data.build_oppdata import encode_game
from sprint.data.replay_store import _shard_paths, iter_shard_records
from sprint.search import pywrap
from sprint.train import train_opp

FITTED_UNTIL = "2026-11-20"   # the last day of the archive opp-a was fitted on
STRONG = 1850.0
FLOOR_RATING = 1500.0         # build_oppdata's --min-rating
BATCH = 4096
ROOT = Path.home() / "fow-sprint"


def model_from(path: Path) -> torch.nn.Module:
    """The plain network of an opp.bin (the order OppModel.flat writes)."""
    first, second, weights = pywrap.read_opponent_net(path)
    model = train_opp.OppModel(first, second, False)
    sizes = [("embed", (train_opp.TOKENS, first)), ("bias1", (first,)), ("dense.weight", (second, first)), ("dense.bias", (second,)),
             ("out.weight", (train_opp.CLASSES, second)), ("out.bias", (train_opp.CLASSES,))]
    if weights.size != sum(int(np.prod(shape)) for _, shape in sizes):
        raise SystemExit(f"{path}: {weights.size} weights, not a plain {first}/{second} network")
    at = 0
    with torch.no_grad():
        for name, shape in sizes:
            block = torch.from_numpy(weights[at:at + int(np.prod(shape))].reshape(shape).copy())
            at += int(np.prod(shape))
            if name == "embed":
                model.embed.weight[:train_opp.TOKENS] = block
            elif name == "bias1":
                model.bias1.copy_(block)
            else:
                dict(model.named_parameters())[name].copy_(block)
    return model.eval()


@torch.no_grad()
def losses(model: torch.nn.Module, rows: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Per row: the network's, the hand-written model's and a uniform guess's loss within the same-observation set."""
    count = len(rows["played"])
    data = {"tokens": torch.from_numpy(rows["tokens"]), "history": torch.from_numpy(rows["history"]),
            "legal": torch.from_numpy(rows["legal"].astype(np.int32)), "team": torch.zeros(count, dtype=torch.int64)}
    out = {name: np.empty(count, dtype=np.float32) for name in ("net", "hand", "uniform")}
    for start in range(0, count, BATCH):
        pick = torch.arange(start, min(count, start + BATCH))
        scores, real = train_opp.batch_scores(model, data, pick)
        played = torch.from_numpy(rows["played"][start:start + BATCH].astype(np.int64))
        same = (torch.from_numpy(rows["flags"][start:start + BATCH]) & 1).bool() & real
        hand = torch.from_numpy(rows["hand"][start:start + BATCH].astype(np.float32)).masked_fill(~real, float("-inf"))
        guesses = {"net": train_opp.with_floor(torch.log_softmax(scores.float(), dim=1), real),
                   "hand": train_opp.with_floor(torch.log_softmax(hand, dim=1), real),
                   "uniform": torch.log_softmax(torch.zeros_like(scores).masked_fill(~real, float("-inf")), dim=1)}
        for name, log_probability in guesses.items():
            out[name][start:start + BATCH] = train_opp.restricted(log_probability, same, played).numpy()
    return out


def main() -> None:
    replays, opp_bin, leaderboard = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser(), Path(sys.argv[3]).expanduser()
    since = sys.argv[4] if len(sys.argv) > 4 else "2026-11-21"
    old_from = sys.argv[5] if len(sys.argv) > 5 else "2026-11-10"
    if since <= FITTED_UNTIL:
        raise SystemExit(f"SINCE {since} is inside the days the model was fitted on (to {FITTED_UNTIL})")
    torch.set_num_threads(1)
    board = json.loads(leaderboard.read_text())
    rating = {player["id"]: float(player["rating"]) for player in board["players"] if player.get("rating") is not None}
    name = {player["id"]: player["name"] for player in board["players"]}
    weights = list(pywrap.read_eval_weights(ROOT / "runs/eval-v4/eval.json"))
    model = model_from(opp_bin)
    # per (set, team, version): sums of the three losses over quiet rows, rows, games
    sums: dict[tuple, np.ndarray] = defaultdict(lambda: np.zeros(4))
    games: dict[tuple, set] = defaultdict(set)
    days: dict[tuple, np.ndarray] = defaultdict(lambda: np.zeros(4))
    seen: set[str] = set()
    counts = {"new": 0, "old": 0}
    for shard in _shard_paths(replays, "compact"):
        for record in iter_shard_records(shard):
            day = str(record.get("createdAt") or "")[:10]
            if not record.get("moves") or record["id"] in seen or not day:
                continue
            if day >= since:
                which = "new"
            elif old_from <= day <= FITTED_UNTIL and game_index_for(record["id"]) % train_opp.HOLDOUT_EVERY == 0:
                which = "old"
            else:
                continue
            seen.add(record["id"])
            try:
                rows = encode_game(record, rating, FLOOR_RATING, weights)
            except (pywrap.SearchError, KeyError):
                continue
            if rows is None:
                continue
            counts[which] += 1
            quiet = rows["quiet"].astype(bool) & (rows["mover_rating"] >= STRONG)
            if not quiet.any():
                continue
            each = losses(model, {key: value[quiet] for key, value in rows.items()})
            white = rows["white"][quiet]
            for colour, player, version in ((True, record.get("whitePlayerId"), record.get("whiteVersion")),
                                            (False, record.get("blackPlayerId"), record.get("blackVersion"))):
                mine = white == colour
                if not mine.any():
                    continue
                add = np.array([each["net"][mine].sum(), each["hand"][mine].sum(), each["uniform"][mine].sum(), mine.sum()])
                for key in ((which, name.get(player, "?"), version), (which, "ALL", 0)):
                    sums[key] += add
                    games[key].add(record["id"])
                days[(which, day)] += add
    print(f"games scored: {counts['new']} new (from {since}), {counts['old']} old held-out ({old_from}..{FITTED_UNTIL}); "
          f"movers rated {STRONG:.0f}+ on {leaderboard.name}; quiet moves only; nats, lower is better")
    for which in ("old", "new"):
        total = sums[(which, "ALL", 0)]
        if total[3]:
            print(f"  {which}: network {total[0] / total[3]:.3f}, hand-written {total[1] / total[3]:.3f}, uniform {total[2] / total[3]:.3f}"
                  f" over {int(total[3])} moves of {len(games[(which, 'ALL', 0)])} games")
    print("\nby day (network / hand-written / uniform, moves)")
    for (which, day), total in sorted(days.items(), key=lambda item: item[0][1]):
        print(f"  {day} {which}: {total[0] / total[3]:.3f} / {total[1] / total[3]:.3f} / {total[2] / total[3]:.3f}  {int(total[3])}")
    print("\nby team and version, new games (300 moves or more), with the team's old held-out figure over all its versions then")
    old_team: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(4))
    for (which, team, _), total in sums.items():
        if which == "old" and team != "ALL":
            old_team[team] += total
    rows_out = []
    for (which, team, version), total in sums.items():
        if which != "new" or team == "ALL" or total[3] < 300:
            continue
        old = old_team.get(team)
        rows_out.append((rating_of(team, board), team, version, total, old))
    for strength, team, version, total, old in sorted(rows_out, key=lambda item: -item[0]):
        then = f"{old[0] / old[3]:.3f} (uniform {old[2] / old[3]:.3f}, {int(old[3])} moves)" if old is not None and old[3] >= 100 else "-"
        print(f"  {team[:22]:22s} v{version:<3} {strength:6.0f} | now {total[0] / total[3]:.3f}  hand {total[1] / total[3]:.3f}  uniform {total[2] / total[3]:.3f}"
              f"  {int(total[3]):6d} moves {len(games[('new', team, version)]):4d} games | then {then}")


def rating_of(team: str, board: dict) -> float:
    return next((float(player["rating"]) for player in board["players"] if player["name"] == team and player.get("rating") is not None), 0.0)


if __name__ == "__main__":
    main()
