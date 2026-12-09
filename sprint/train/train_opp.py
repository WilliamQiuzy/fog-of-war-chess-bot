#!/usr/bin/env python3
"""Fit the learned opponent model (sprint/search/oppnet.hpp) to the rows of sprint.data.build_oppdata.

    python -m sprint.train.train_opp --data ~/fow/data/oppdata --out ~/fow/runs/opp-v1 --first 512 --second 512

The network scores every (from, to) pair; the loss is the cross-entropy of the move played among the mover's
moves, rows weighted by the mover's rating.  What the belief needs is narrower: the other side saw something,
and the question is which of the moves that look the same to it was played.  That number — the log-loss within
the same-observation set, and on the moves that changed nothing in the other side's view — is reported on
held-out games next to a uniform guess and the hand-written model, and decides whether the network is worth
its time in the belief.  ``opp.bin`` holds the weights in the order OppNet::load reads them.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import time
from pathlib import Path

import numpy as np
import torch

LOG = logging.getLogger("train_opp")
CODES = 24             # oppnet.hpp: kOppCodes, or kOppRelationCodes (96) for rows built with --relations
TOKENS = 64 * CODES + 4


def use_codes(codes: int) -> None:
    """Switch the input vocabulary (before any model is made): 24 plain codes or 96 with attacked / guarded."""
    global CODES, TOKENS
    if codes not in (24, 96):
        raise ValueError(f"{codes} codes")
    CODES, TOKENS = codes, 64 * codes + 4

CLASSES = 64 * 64
PAD_CLASS = 0xFFFF
HOLDOUT_EVERY = 20
STRONG = 1850.0
FLOOR = 0.05           # the belief's prior_floor: this much of a uniform guess is mixed into any model
RECENT_DAYS = 10.0     # "recent" in the held-out numbers: the last so many days of the archive


MEMORY = 64 * 6        # oppnet.hpp: kOppMemoryTokens, one per square and type of a piece the mover remembers
TEAMS = 48             # --teams: the most frequent movers get an input of their own, the rest share the last one
TEAM_DROP = 0.3        # how often a known team is hidden while fitting, so that the model also plays unnamed


class OppModel(torch.nn.Module):
    def __init__(self, first: int, second: int, history: bool, teams: bool = False, late: bool = False,
                 factor: bool = False, memory: bool = False) -> None:
        super().__init__()
        # memory: one more first-layer vector per piece of the other side that the mover remembers from earlier
        # turns.  At play these are added up once a turn and handed to the network as its context.
        self.memory = torch.nn.EmbeddingBag(MEMORY + 1, first, mode="sum", padding_idx=MEMORY) if memory else None
        # factor (rows with the attacked / guarded codes): a piece keeps its plain token and "attacked" and
        # "guarded" become tokens of their own, one per square and owner, instead of quadrupling the vocabulary.
        self.factor = factor
        self.relation = torch.nn.EmbeddingBag(4 * 64 + 1, first, mode="sum", padding_idx=4 * 64) if factor else None
        # The team enters the first layer, or (late) the second: late costs a belief only the last layer per team.
        self.late = late
        self.team = torch.nn.Embedding(TEAMS + 1, second if late else first) if teams else None
        plain = 64 * 24 + 4 if factor else TOKENS
        self.embed = torch.nn.EmbeddingBag(plain + 1, first, mode="sum", padding_idx=plain)
        self.bias1 = torch.nn.Parameter(torch.zeros(first))
        # the mover's previous move and the other side's last move, as four squares (64: none)
        self.history = torch.nn.ModuleList([torch.nn.Embedding(65, first) for _ in range(4)]) if history else None
        self.dense = torch.nn.Linear(first, second)
        self.out = torch.nn.Linear(second, CLASSES)
        torch.nn.init.normal_(self.embed.weight, std=0.05)
        with torch.no_grad():
            self.embed.weight[plain].zero_()
            if self.memory is not None:
                self.memory.weight.zero_()

    def forward(self, tokens: torch.Tensor, history: torch.Tensor | None, team: torch.Tensor | None = None,
                memory: torch.Tensor | None = None) -> torch.Tensor:
        if self.factor:   # tokens carry 96 codes: split each into the plain token and up to two relation tokens
            piece = tokens < 64 * CODES
            square, code = tokens // CODES, tokens % CODES
            base = torch.where(piece, square * 24 + code % 24, torch.where(tokens < TOKENS, tokens - 64 * CODES + 64 * 24, torch.full_like(tokens, 64 * 24 + 4)))
            owner = (code % 24 >= 12).long()   # 0: the mover's piece, 1: the other side's
            none = torch.full_like(tokens, 4 * 64)
            attacked = torch.where(piece & ((code // 24) % 2 == 1), owner * 64 + square, none)
            guarded = torch.where(piece & (code // 48 == 1), (2 + owner) * 64 + square, none)
            hidden = self.embed(base) + self.relation(torch.cat([attacked, guarded], dim=1)) + self.bias1
        else:
            hidden = self.embed(tokens) + self.bias1
        if self.team is not None and team is not None and not self.late:
            hidden = hidden + self.team(team)
        if self.memory is not None and memory is not None:
            hidden = hidden + self.memory(memory)
        if self.history is not None and history is not None:
            for column, table in enumerate(self.history):
                hidden = hidden + table(history[:, column])
        second = self.dense(torch.relu(hidden))
        if self.team is not None and team is not None and self.late:
            second = second + self.team(team)
        return self.out(torch.relu(second))

    def flat(self) -> np.ndarray:
        """The weights as OppNet::load reads them (a model with history has no such file)."""
        parts = [self.embed.weight[:TOKENS], self.bias1, self.dense.weight, self.dense.bias, self.out.weight, self.out.bias]
        return np.concatenate([part.detach().float().cpu().numpy().ravel() for part in parts]).astype("<f4")


class GridModel(torch.nn.Module):
    """A larger model of the same thing, too slow for the belief: a transformer over the 64 squares.

    It answers how much of the small network's error is the network's and how much is in the moves themselves,
    and serves as the teacher a small network can be fitted to (``--teacher``).
    """

    def __init__(self, width: int, layers: int, heads: int = 8, key: int = 64) -> None:
        super().__init__()
        self.square = torch.nn.Embedding(CODES + 1, width)   # the piece codes of oppnet.hpp, the last: empty
        self.position = torch.nn.Parameter(torch.zeros(64, width))
        self.rights = torch.nn.Embedding(16, width)      # which of the four castling rights are held
        layer = torch.nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0.0, batch_first=True, norm_first=True)
        self.encoder = torch.nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = torch.nn.LayerNorm(width)
        self.origin = torch.nn.Linear(width, key)
        self.target = torch.nn.Linear(width, key)
        self.scale = key ** -0.5
        torch.nn.init.normal_(self.position, std=0.02)

    def forward(self, tokens: torch.Tensor, history: torch.Tensor | None = None, team: torch.Tensor | None = None) -> torch.Tensor:
        piece = tokens < 64 * CODES
        where = torch.where(piece, tokens // CODES, torch.full_like(tokens, 64))   # column 64 takes what is not a piece
        grid = torch.full((tokens.shape[0], 65), CODES, dtype=torch.long, device=tokens.device)
        grid.scatter_(1, where, torch.where(piece, tokens % CODES, torch.full_like(tokens, CODES)))
        rights = torch.zeros(tokens.shape[0], dtype=torch.long, device=tokens.device)
        for bit in range(4):
            rights = rights + ((tokens == 64 * CODES + bit).any(dim=1).long() << bit)
        hidden = self.square(grid[:, :64]) + self.position + self.rights(rights)[:, None, :]
        hidden = self.norm(self.encoder(hidden))
        scores = torch.bmm(self.origin(hidden), self.target(hidden).transpose(1, 2)) * self.scale
        return scores.reshape(tokens.shape[0], CLASSES)


class PieceModel(torch.nn.Module):
    """A transformer over the pieces only (about two dozen tokens instead of 64 squares): small enough to run on a
    CPU for the particles that carry most of a belief's weight.  A move's score is the moving piece's vector
    against the target square's, plus the vector of whatever stands on that square."""

    def __init__(self, width: int, layers: int, heads: int = 4, key: int = 64, expand: int = 2) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(TOKENS + 1, width, padding_idx=TOKENS)
        layer = torch.nn.TransformerEncoderLayer(width, heads, expand * width, dropout=0.0, batch_first=True, norm_first=True)
        self.encoder = torch.nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = torch.nn.LayerNorm(width)
        self.origin = torch.nn.Linear(width, key)
        self.onto = torch.nn.Linear(width, key)          # what a piece adds to the square it stands on, as a target
        self.square = torch.nn.Parameter(torch.zeros(64, key))
        self.scale = key ** -0.5
        torch.nn.init.normal_(self.square, std=0.1)

    def forward(self, tokens: torch.Tensor, history: torch.Tensor | None = None, team: torch.Tensor | None = None) -> torch.Tensor:
        pad = tokens >= TOKENS
        hidden = self.norm(self.encoder(self.embed(tokens), src_key_padding_mask=pad))
        piece = tokens < 64 * CODES
        where = torch.where(piece, tokens // CODES, torch.full_like(tokens, 64))[:, :, None]   # column 64: not a piece
        rows, key = tokens.shape[0], self.square.shape[1]
        moving, standing = self.origin(hidden).float(), self.onto(hidden).float()   # whatever precision the encoder ran in
        origin = torch.zeros(rows, 65, key, device=tokens.device)
        target = torch.zeros(rows, 65, key, device=tokens.device)
        origin.scatter_(1, where.expand(-1, -1, key), moving)
        target.scatter_(1, where.expand(-1, -1, key), standing)
        target = target[:, :64] + self.square.float()
        return (torch.bmm(origin[:, :64], target.transpose(1, 2)) * self.scale).reshape(rows, CLASSES)

    def shape(self) -> tuple[int, int, int, int, int]:
        """(width, layers, heads, inner, key) as OppFormer::load wants them."""
        first = self.encoder.layers[0]
        return (self.embed.embedding_dim, len(self.encoder.layers), first.self_attn.num_heads, first.linear1.out_features,
                self.square.shape[1])

    def flat(self) -> np.ndarray:
        """The weights in the order OppFormer::load reads them."""
        width = self.embed.embedding_dim
        parts = [self.embed.weight[:TOKENS]]
        for layer in self.encoder.layers:
            w, b = layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias
            parts += [layer.norm1.weight, layer.norm1.bias, w[:width], w[width:2 * width], w[2 * width:],
                      b[:width], b[width:2 * width], b[2 * width:], layer.self_attn.out_proj.weight, layer.self_attn.out_proj.bias,
                      layer.norm2.weight, layer.norm2.bias, layer.linear1.weight, layer.linear1.bias,
                      layer.linear2.weight, layer.linear2.bias]
        parts += [self.norm.weight, self.norm.bias, self.origin.weight, self.origin.bias, self.onto.weight, self.onto.bias,
                  self.square]
        return np.concatenate([part.detach().float().cpu().numpy().ravel() for part in parts]).astype("<f4")


def load_model(path: Path, device: torch.device) -> torch.nn.Module:
    """A model saved by this script (either kind), ready to score."""
    saved = torch.load(path, map_location=device, weights_only=False)
    if saved.get("codes", 24) != CODES:
        raise SystemExit(f"{path} was fitted with {saved.get('codes', 24)} codes, the rows have {CODES}")
    if saved.get("arch") == "pieces":
        model: torch.nn.Module = PieceModel(saved["width"], saved["layers"], expand=saved.get("expand", 2))
    elif saved.get("arch") == "grid":
        model = GridModel(saved["width"], saved["layers"])
    else:
        model = OppModel(saved["first"], saved["second"], saved.get("history", False), saved.get("teams", False),
                         saved.get("late", False), memory=saved.get("memory", False))
    model.load_state_dict(saved["model"])
    return model.to(device).eval()


def load(directory: Path, device: torch.device, limit: int | None) -> dict[str, torch.Tensor]:
    paths = sorted(directory.glob("opp-*.npz"))[:limit]
    if not paths:
        raise SystemExit(f"no opp-*.npz in {directory}")
    keys = ("tokens", "history", "legal", "flags", "hand", "counts", "played", "quiet", "mover_rating", "game", "day")
    parts: dict[str, list[np.ndarray]] = {key: [] for key in keys}
    relations = set()
    for path in paths:
        with np.load(path) as data:
            relations.add(int(data["relations"]) if "relations" in data.files else 0)
            for key in keys:
                parts[key].append(data[key] if key in data.files else np.full(len(data["played"]), -1.0, dtype=np.float32))
    if len(relations) != 1:
        raise SystemExit(f"{directory} mixes rows with and without the attacked / guarded codes")
    use_codes(96 if relations.pop() else 24)
    arrays = {key: np.concatenate(value) for key, value in parts.items()}
    remembered = []
    for path in paths:   # rows built with --memory carry what the mover remembers
        with np.load(path) as data:
            if "memory" not in data.files:
                remembered = []
                break
            remembered.append(data["memory"])
    out = {
        "tokens": torch.from_numpy(arrays["tokens"]).to(device),
        "history": torch.from_numpy(arrays["history"]).to(device),
        "legal": torch.from_numpy(arrays["legal"].astype(np.int32)).to(device),
        "flags": torch.from_numpy(arrays["flags"]).to(device),
        "hand": torch.from_numpy(arrays["hand"]).to(device),
        "played": torch.from_numpy(arrays["played"].astype(np.int64)).to(device),
        "quiet": torch.from_numpy(arrays["quiet"].astype(bool)).to(device),
        "rating": torch.from_numpy(arrays["mover_rating"]).to(device),
        "game": torch.from_numpy(arrays["game"]).to(device),
        "day": torch.from_numpy(arrays["day"]).to(device),
    }
    # A team is known by its rating (one value per team in a leaderboard snapshot): the TEAMS most frequent
    # movers are numbered by frequency, everyone else is TEAMS.
    values, inverse, counts = np.unique(arrays["mover_rating"], return_inverse=True, return_counts=True)
    rank = np.full(len(values), TEAMS, dtype=np.int64)
    rank[np.argsort(-counts)[:TEAMS]] = np.arange(min(TEAMS, len(values)))
    out["team"] = torch.from_numpy(rank[inverse]).to(device)
    if remembered:
        out["memory"] = torch.from_numpy(np.concatenate(remembered)).to(device)
    LOG.info("%d rows from %d shards, %d teams", len(out["played"]), len(paths), len(values))
    return out


def batch_scores(model: torch.nn.Module, data: dict[str, torch.Tensor], rows: torch.Tensor,
                 named: float = 1.0, mirror: float | torch.Tensor = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Scores of each row's moves (rows, 128) with -inf where there is no move, and the mask of real moves.

    ``named``: the share of rows whose team the model is told (the others get the anonymous team).
    ``mirror``: the share of the rows without castling rights that are shown with the files reversed (a
    position and its mirror image are the same game once nobody can castle), or a mask saying which rows to
    try (so that two models can be shown the same ones).
    """
    tokens = data["tokens"][rows].long()
    tokens = torch.where(tokens < 0, torch.full_like(tokens, TOKENS), tokens)
    history = data["history"][rows].long()
    history = torch.where(history < 0, torch.full_like(history, 64), history)
    legal = data["legal"][rows].long()
    real = legal != PAD_CLASS
    if isinstance(mirror, torch.Tensor) or mirror > 0.0:
        pieces = tokens < 64 * CODES
        chosen = mirror if isinstance(mirror, torch.Tensor) else torch.rand(len(rows), device=tokens.device) < mirror
        flip = ~((tokens >= 64 * CODES) & (tokens < TOKENS)).any(dim=1) & chosen
        tokens = torch.where(flip[:, None] & pieces, ((tokens // CODES) ^ 7) * CODES + tokens % CODES, tokens)
        legal = torch.where(flip[:, None] & real, (((legal >> 6) ^ 7) << 6) | ((legal & 63) ^ 7), legal)
        history = torch.where(flip[:, None] & (history < 64), history ^ 7, history)
    team = data["team"][rows]
    if named < 1.0:
        team = torch.where(torch.rand(len(rows), device=team.device) < named, team, torch.full_like(team, TEAMS))
    if getattr(model, "memory", None) is not None and "memory" in data:
        memory = data["memory"][rows].long()
        memory = torch.where(memory < 0, torch.full_like(memory, MEMORY), memory)
        if isinstance(mirror, torch.Tensor) or mirror > 0.0:
            memory = torch.where(flip[:, None] & (memory < MEMORY), ((memory // 6) ^ 7) * 6 + memory % 6, memory)
        scores = model(tokens, history, team, memory)
    else:
        scores = model(tokens, history, team)
    scores = scores.gather(1, torch.where(real, legal, torch.zeros_like(legal)))
    return scores.masked_fill(~real, float("-inf")), real


def scores_in_half(model: torch.nn.Module) -> bool:
    """The large model runs in half precision on a GPU."""
    return isinstance(model, (GridModel, PieceModel)) and next(model.parameters()).is_cuda


def restricted(log_probability: torch.Tensor, same: torch.Tensor, played: torch.Tensor) -> torch.Tensor:
    """-log P(move played | it is one of the moves the other side cannot tell from it), per row."""
    # The move played is in its own set whatever its class's flag says (an under-promotion shares a class
    # with the queen's, whose flag it is).
    same = same.scatter(1, played[:, None], torch.ones_like(same[:, :1]))
    inside = torch.logsumexp(log_probability.masked_fill(~same, float("-inf")), dim=1)
    return inside - log_probability.gather(1, played[:, None])[:, 0]


def with_floor(log_probability: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
    """The model as the belief uses it: FLOOR of a uniform guess over the mover's moves mixed in."""
    count = real.sum(dim=1, keepdim=True).clamp(min=1)
    mixed = (1.0 - FLOOR) * log_probability.exp() + FLOOR / count
    return torch.where(real, mixed.log(), torch.full_like(mixed, float("-inf")))


@torch.no_grad()
def evaluate(model: torch.nn.Module, data: dict[str, torch.Tensor], rows: torch.Tensor, batch: int, blend: float = 0.0,
             named: float = 1.0) -> dict[str, float]:
    """Held-out numbers; ``blend`` adds that much of the hand-written model's log-weight to the scores."""
    model.eval()
    sums: dict[str, float] = {}
    counts: dict[str, float] = {}

    def add(name: str, values: torch.Tensor, pick: torch.Tensor) -> None:
        sums[name] = sums.get(name, 0.0) + float(values[pick].sum())
        counts[name] = counts.get(name, 0.0) + float(pick.sum())

    amp = scores_in_half(model)
    for start in range(0, len(rows), batch):
        chunk = rows[start:start + batch]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            scores, real = batch_scores(model, data, chunk, named)
        scores = scores.float()
        hand = data["hand"][chunk].float().masked_fill(~real, float("-inf"))
        if blend:
            scores = scores + blend * hand.clamp(min=-30.0)
        played, quiet = data["played"][chunk], data["quiet"][chunk]
        same = (data["flags"][chunk] & 1).bool() & real
        strong = data["rating"][chunk] >= STRONG
        recent = data["day"][chunk] >= data["day"].max() - RECENT_DAYS
        everyone = torch.ones_like(quiet)
        net = torch.log_softmax(scores, dim=1)
        uniform = torch.log_softmax(torch.zeros_like(scores).masked_fill(~real, float("-inf")), dim=1)
        models = {"net": with_floor(net, real), "hand": with_floor(torch.log_softmax(hand, dim=1), real), "uniform": uniform}
        add("full", -net.gather(1, played[:, None])[:, 0], everyone)
        add("top1", (scores.argmax(dim=1) == played).float(), everyone)
        for name, log_probability in models.items():
            loss = restricted(log_probability, same, played)
            add(f"same/{name}", loss, everyone)
            add(f"quiet/{name}", loss, quiet)
            add(f"strong-quiet/{name}", loss, quiet & strong)
            add(f"recent-same/{name}", loss, recent)
            add(f"recent-strong-quiet/{name}", loss, quiet & strong & recent)
            # unseen moves that newly attack a piece: one the mover remembers, one it does not know of
            kind = data["flags"][chunk].gather(1, played[:, None])[:, 0]
            add(f"strong-aims-known/{name}", loss, quiet & strong & ((kind & 8) > 0))
            add(f"strong-aims-unknown/{name}", loss, quiet & strong & ((kind & 24) == 16))
    model.train()
    return {name: sums[name] / max(1.0, counts[name]) for name in sums} | {"quiet_rows": counts["quiet/net"], "strong_quiet_rows": counts["strong-quiet/net"]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--first", type=int, default=512)
    parser.add_argument("--second", type=int, default=512)
    parser.add_argument("--history", action="store_true", help="also feed the two previous moves (no C++ reader yet)")
    parser.add_argument("--arch", choices=("mlp", "grid", "pieces"), default="mlp",
                        help="grid: the large transformer over squares; pieces: a small one over the pieces (no opp.bin)")
    parser.add_argument("--expand", type=int, default=2, help="pieces: width of the feed-forward layers, in widths")
    parser.add_argument("--width", type=int, default=256, help="grid: width")
    parser.add_argument("--layers", type=int, default=6, help="grid: layers")
    parser.add_argument("--teacher", type=Path, default=None,
                        help="opp.pt of a model whose distribution over the mover's moves the fit also follows")
    parser.add_argument("--teacher-weight", type=float, default=1.0)
    parser.add_argument("--mirror", type=float, default=0.0,
                        help="share of the rows without castling rights fitted with the files reversed")
    parser.add_argument("--strong", type=float, nargs=2, default=(1800.0, 100.0), metavar=("CENTRE", "WIDTH"),
                        help="rows weigh 0.1 + sigmoid((mover's rating - CENTRE) / WIDTH)")
    parser.add_argument("--factor", action="store_true",
                        help="rows with the attacked / guarded codes: feed them as tokens of their own (no opp.bin yet)")
    parser.add_argument("--late", action="store_true", help="with --teams: the team enters the second layer")
    parser.add_argument("--halflife", type=float, default=0.0,
                        help="rows lose half their weight for every so many days of age (0: age does not matter)")
    parser.add_argument("--memory", action="store_true",
                        help="rows built with --memory: also feed the pieces the mover remembers from earlier turns")
    parser.add_argument("--teams", action="store_true",
                        help="tell the model which team moves (an experiment: what knowing the opponent is worth)")
    parser.add_argument("--objective", choices=("full", "same", "both"), default="both",
                        help="cross-entropy among all moves, among the same-observation moves, or their sum")
    parser.add_argument("--batch", type=int, default=8192)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--epochs", type=float, default=6.0)
    parser.add_argument("--limit-shards", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    data = load(args.data.expanduser(), device, args.limit_shards)
    held = data["game"] % HOLDOUT_EVERY == 0
    train_rows, val_rows = torch.nonzero(~held)[:, 0], torch.nonzero(held)[:, 0]
    weight = 0.1 + torch.sigmoid((data["rating"] - args.strong[0]) / args.strong[1])
    if args.halflife > 0.0:   # teams change their bots: what they played lately says more about what they play now
        weight = weight * torch.pow(0.5, (data["day"].max() - data["day"]).clamp(min=0.0) / args.halflife)
    if args.arch == "grid":
        model: torch.nn.Module = GridModel(args.width, args.layers).to(device)
    elif args.arch == "pieces":
        model = PieceModel(args.width, args.layers, expand=args.expand).to(device)
    else:
        if args.memory and "memory" not in data:
            raise SystemExit(f"{args.data} was built without --memory")
        model = OppModel(args.first, args.second, args.history, args.teams, args.late, args.factor, args.memory).to(device)
    teacher = load_model(args.teacher.expanduser(), device) if args.teacher else None
    amp = device.type == "cuda" and args.arch != "mlp"
    steps = max(1, int(args.epochs * len(train_rows) / args.batch))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=steps, pct_start=0.05)
    LOG.info("%d training rows, %d held out, %d steps, %s", len(train_rows), len(val_rows), steps, vars(args))
    started = time.time()
    report: dict[str, object] = {"args": {k: str(v) for k, v in vars(args).items()}, "rows": int(len(train_rows)), "held_out": int(len(val_rows))}
    for step in range(steps):
        rows = train_rows[torch.randint(len(train_rows), (args.batch,), device=device)]
        flip = torch.rand(len(rows), device=device) < args.mirror   # the same rows for the model and its teacher
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            scores, real = batch_scores(model, data, rows, 1.0 - TEAM_DROP if args.teams else 1.0, flip)
        scores = scores.float()
        played = data["played"][rows]
        log_probability = torch.log_softmax(scores, dim=1)
        loss_rows = torch.zeros(len(rows), device=device)
        if teacher is not None:  # cross-entropy to the teacher's distribution over the same moves
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                taught, _ = batch_scores(teacher, data, rows, mirror=flip)
            target = torch.softmax(taught.float(), dim=1)
            loss_rows = loss_rows - args.teacher_weight * (target * log_probability.masked_fill(~real, 0.0)).sum(dim=1)
        if args.objective in ("full", "both"):
            loss_rows = loss_rows - log_probability.gather(1, played[:, None])[:, 0]
        if args.objective in ("same", "both"):
            loss_rows = loss_rows + restricted(log_probability, (data["flags"][rows] & 1).bool() & real, played)
        w = weight[rows]
        loss = (loss_rows * w).sum() / w.sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % 1000 == 0 or step == steps - 1:
            LOG.info("step %d/%d loss %.4f (%.0f s)", step, steps, float(loss), time.time() - started)
    summary = evaluate(model, data, val_rows, args.batch)
    report["held_out_metrics"] = summary
    for blend in (0.25, 0.5, 1.0):
        mixed = evaluate(model, data, val_rows, args.batch, blend)
        report[f"blend_{blend}"] = {key: mixed[key] for key in ("same/net", "quiet/net", "strong-quiet/net")}
    if args.teams:  # the same rows with the team hidden
        unnamed = evaluate(model, data, val_rows, args.batch, named=0.0)
        report["team_hidden"] = unnamed
        LOG.info("team hidden: %s", json.dumps({k: round(v, 4) for k, v in unnamed.items()}))
    LOG.info("held out: %s", json.dumps({k: round(v, 4) for k, v in summary.items()}))
    for key in ("blend_0.25", "blend_0.5", "blend_1.0"):
        LOG.info("%s: %s", key, json.dumps({k: round(v, 4) for k, v in report[key].items()}))
    torch.save({"model": model.state_dict(), "first": args.first, "second": args.second, "history": args.history,
                "teams": args.teams, "late": args.late, "memory": args.memory, "codes": CODES, "expand": args.expand, "arch": args.arch, "width": args.width, "layers": args.layers}, out / "opp.pt")
    if args.arch == "pieces" and CODES == 24:
        from sprint.search.pywrap import write_opponent_former

        write_opponent_former(out / "former.bin", model.shape(), model.flat())
    if args.arch == "mlp" and args.teams and not args.late and not args.history and not args.factor:
        # The plain file, and beside it the vectors that say who moves: one per known team (by its rating in the
        # leaderboard snapshot the rows were built with) and a last one for anybody else.
        from sprint.search.pywrap import write_opponent_net

        write_opponent_net(out / "opp.bin", args.first, args.second, model.flat())
        ratings, counts = np.unique(data["rating"].cpu().numpy(), return_counts=True)
        order = np.argsort(-counts)[:TEAMS]
        np.savez(out / "teams.npz", table=model.team.weight.detach().float().cpu().numpy(), ratings=ratings[order])
    if args.arch == "mlp" and not args.history and not args.teams and not args.factor:
        from sprint.search.pywrap import write_opponent_net

        flat = model.flat()
        write_opponent_net(out / "opp.bin", args.first, args.second, flat)
        report["flat_floats"] = int(flat.size)
        if args.memory:   # beside it, the vectors of the remembered pieces
            from sprint.search.pywrap import write_opponent_memory

            write_opponent_memory(out / "memory.bin", model.memory.weight[:MEMORY].detach().float().cpu().numpy())
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(f"{out.name}: full {summary['full']:.4f} top1 {summary['top1']:.3f} | same-observation set: net {summary['same/net']:.4f} hand {summary['same/hand']:.4f} uniform {summary['same/uniform']:.4f}"
          f" | unseen moves: net {summary['quiet/net']:.4f} hand {summary['quiet/hand']:.4f} uniform {summary['quiet/uniform']:.4f}"
          f" | unseen moves of teams rated {STRONG:.0f}+: net {summary['strong-quiet/net']:.4f} hand {summary['strong-quiet/hand']:.4f} uniform {summary['strong-quiet/uniform']:.4f}"
          f" | unseen moves of strong teams that newly attack a piece they remember: net {summary.get('strong-aims-known/net', float('nan')):.4f} hand {summary.get('strong-aims-known/hand', float('nan')):.4f} uniform {summary.get('strong-aims-known/uniform', float('nan')):.4f}, one they do not know of: net {summary.get('strong-aims-unknown/net', float('nan')):.4f} hand {summary.get('strong-aims-unknown/hand', float('nan')):.4f}"
          f" | last {RECENT_DAYS:.0f} days: same-observation {summary.get('recent-same/net', float('nan')):.4f} (hand {summary.get('recent-same/hand', float('nan')):.4f}), strong unseen {summary.get('recent-strong-quiet/net', float('nan')):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
