"""What telling the team-aware network the opponent *as guessed from its thinking times* is worth, per move.

Histograms of thinking time per team and stretch of the game from the training games; on held-out games the guess
after each of a seat's moves (naive Bayes, tempered, with a share kept for "somebody else") is turned into the
network's first-layer vector as the mixture of the teams' vectors, and the move played is scored with it.
Compared: told the right team, told nothing, the timing guess mixed, and the timing guess taken at its word.
    python timing-mix.py MODEL.pt [noise seconds]"""
import sys
from pathlib import Path
import numpy as np, torch
from sprint.train import train_opp as T
HOME = Path.home()
device = torch.device("cuda")
DIR = HOME / "fow/data/oppdata3"
data = T.load(DIR, device, None)
import glob
extra = {k: np.concatenate([np.load(f)[k] for f in sorted(glob.glob(str(DIR / "opp-*.npz")))]) for k in ("used", "seat_move", "white")}
used = torch.from_numpy(extra["used"]).to(device); seat_move = torch.from_numpy(extra["seat_move"].astype(np.int64)).to(device)
white = torch.from_numpy(extra["white"]).to(device)
noise = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1
model = T.load_model(Path(sys.argv[1]), device)
EDGES = torch.tensor([0.4, 0.7, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.5, 8.0, 10.0, 15.0], device=device)   # coarse below 0.4 s: overhead cannot be told from thought
stretch = torch.where(seat_move < 3, 0, torch.where(seat_move < 8, 1, torch.where(seat_move < 16, 2, 3)))
team = data["team"]
K = T.TEAMS
held_game = data["game"] % T.HOLDOUT_EVERY == 0
valid = used >= 0
# histograms from the training games (with the measurement noise the bot will have)
torch.manual_seed(0)
measured = (used + noise * torch.rand_like(used)).clamp(min=0.0)
bins = torch.bucketize(measured, EDGES)
hist = torch.ones(K + 1, 4, len(EDGES) + 1, device=device)
train = ~held_game & valid & (team < K)
hist.index_put_((team[train], stretch[train], bins[train]), torch.ones(int(train.sum()), device=device), accumulate=True)
everyone = hist[:K].sum(dim=0)
hist[K] = everyone / everyone.sum() * 1000 + 1      # "somebody else": the average team
logp = torch.log(hist / hist.sum(dim=2, keepdim=True))
count = torch.bincount(team[~held_game], minlength=K + 1).float()
prior = torch.log((count + 1) / (count + 1).sum())
# held-out seats: rows of one game and colour, in order
rows = torch.nonzero(held_game & valid)[:, 0]
key = data["game"][rows] * 2 + white[rows].long()
order = torch.argsort(key * 1000 + seat_move[rows])
rows = rows[order]; key = key[order]
new_seat = torch.ones(len(rows), dtype=torch.bool, device=device); new_seat[1:] = key[1:] != key[:-1]
step = logp[:, stretch[rows], bins[rows]].T                     # (rows, K+1): this move's evidence
TEMPER, OTHER = 0.8, 0.15
post = torch.zeros(len(rows), K + 1, device=device)
running = prior.clone()
for i in range(len(rows)):                                      # a plain loop: 760k rows
    if new_seat[i]:
        running = prior.clone()
    running = running + TEMPER * step[i]
    post[i] = running
post = torch.softmax(post, dim=1)
post = post * (1 - OTHER)
post[:, K] += OTHER
table = model.team.weight.detach()
strong_quiet = data["quiet"][rows] & (data["rating"][rows] >= T.STRONG)
def score(context):
    out = []
    with torch.no_grad():
        for start in range(0, len(rows), 8192):
            chunk = rows[start:start + 8192]
            tokens = data["tokens"][chunk].long(); tokens = torch.where(tokens < 0, torch.full_like(tokens, T.TOKENS), tokens)
            hidden = model.embed(tokens) + model.bias1 + context[start:start + 8192]
            scores = model.out(torch.relu(model.dense(torch.relu(hidden))))
            legal = data["legal"][chunk].long(); real = legal != T.PAD_CLASS
            scores = scores.gather(1, torch.where(real, legal, torch.zeros_like(legal))).masked_fill(~real, float("-inf"))
            same = (data["flags"][chunk] & 1).bool() & real
            out.append(T.restricted(T.with_floor(torch.log_softmax(scores, dim=1), real), same, data["played"][chunk]))
    loss = torch.cat(out)
    return loss
truth = team[rows]
results = {"told the right team": score(table[truth]), "told nothing": score(table[torch.full_like(truth, K)]),
           "timing guess, mixed": score(post @ table), "timing guess, at its word": score(table[post[:, :K].argmax(dim=1)])}
sure = post.max(dim=1).values >= 0.8
results["timing guess where 80% sure, else nothing"] = score(torch.where(sure[:, None], table[post.argmax(dim=1)], table[torch.full_like(truth, K)]))
print(f"{len(rows)} held-out rows, {int(strong_quiet.sum())} of them unseen moves of teams rated 1850+; measurement noise up to {noise} s")
for name, loss in results.items():
    print(f"  {name:44s} all moves {float(loss.mean()):.4f} | unseen strong {float(loss[strong_quiet].mean()):.4f}")
right = post[:, :K].argmax(dim=1) == truth
for low, high in ((0, 3), (3, 8), (8, 16), (16, 200)):
    m = (seat_move[rows] >= low) & (seat_move[rows] < high) & (truth < K)
    print(f"  own moves {low:2d}-{high:3d}: right team first {float(right[m].float().mean()):5.1%} | probability on it {float(post[m, truth[m]].mean()):5.1%} | sure (80%+) {float(sure[m].float().mean()):5.1%}, and then right {float(right[m & sure].float().mean()):5.1%}")
