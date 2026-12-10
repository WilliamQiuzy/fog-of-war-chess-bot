"""What a wrong guess of the opponent costs the team-aware network: held-out unseen moves of teams rated 1850+,
told the right team, told nothing, told another team picked at random among the known ones, and told the team its
thinking times would most plausibly be mistaken for (here: a random team of similar rating, within 80 points)."""
import sys
from pathlib import Path
import torch
from sprint.train import train_opp as T
HOME = Path.home()
device = torch.device("cuda")
data = T.load(HOME / "fow/data/oppdata", device, None)
model = T.load_model(Path(sys.argv[1]), device)
held = torch.nonzero((data["game"] % T.HOLDOUT_EVERY == 0) & data["quiet"] & (data["rating"] >= T.STRONG))[:, 0]
teams = data["team"]
known = torch.unique(teams[teams < T.TEAMS])
# mean rating per team index
mean_rating = torch.zeros(T.TEAMS + 1, device=device)
for k in known.tolist():
    mean_rating[k] = data["rating"][teams == k][:1000].mean()
torch.manual_seed(0)
def run(pick):
    out = []
    with torch.no_grad():
        for start in range(0, len(held), 8192):
            chunk = held[start:start + 8192]
            saved = data["team"]
            data["team"] = saved.clone()
            data["team"][chunk] = pick(saved[chunk])
            scores, real = T.batch_scores(model, data, chunk)
            data["team"] = saved
            same = (data["flags"][chunk] & 1).bool() & real
            out.append(T.restricted(T.with_floor(torch.log_softmax(scores.float(), dim=1), real), same, data["played"][chunk]))
    loss = torch.cat(out)
    return f"mean {float(loss.mean()):.4f} | worst tenth {float(loss.topk(len(loss) // 10).values.mean()):.2f}"
def random_other(t):
    other = known[torch.randint(len(known), t.shape, device=device)]
    return torch.where(other == t, known[(torch.randint(len(known), t.shape, device=device))], other)
def similar(t):
    r = mean_rating[t]
    out = t.clone()
    for i in range(len(t)):
        near = known[(mean_rating[known] - r[i]).abs() < 80]
        near = near[near != t[i]]
        if len(near):
            out[i] = near[torch.randint(len(near), (1,), device=device)]
    return out
print("told the right team      ", run(lambda t: t))
print("told nothing             ", run(lambda t: torch.full_like(t, T.TEAMS)))
print("told a random other team ", run(random_other))
