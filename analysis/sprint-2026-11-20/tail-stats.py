"""How often is the move played a surprise to each model?  Held-out unseen moves of teams rated 1850+: mean loss and the
share of moves the model gave less than 5%, 1% and 0.2% within the same-observation set (with the belief's floor).
    python tail-stats.py NAME=RUN[:told] ..."""
import sys
from pathlib import Path
import torch
from sprint.train import train_opp as T
HOME = Path.home()
device = torch.device("cuda")
data = T.load(HOME / "fow/data/oppdata", device, None)
held = torch.nonzero((data["game"] % T.HOLDOUT_EVERY == 0) & data["quiet"] & (data["rating"] >= T.STRONG))[:, 0]
print(len(held), "held-out unseen moves of teams rated 1850+")
def losses(model, named):
    out = []
    with torch.no_grad():
        for start in range(0, len(held), 4096):
            chunk = held[start:start + 4096]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=T.scores_in_half(model)):
                scores, real = T.batch_scores(model, data, chunk, named)
            same = (data["flags"][chunk] & 1).bool() & real
            out.append(T.restricted(T.with_floor(torch.log_softmax(scores.float(), dim=1), real), same, data["played"][chunk]))
    return torch.cat(out)
def show(name, loss):
    p = torch.exp(-loss)
    print(f"  {name:28s} mean {float(loss.mean()):.4f} | below 5%: {float((p < 0.05).float().mean()):5.1%} | below 1%: {float((p < 0.01).float().mean()):5.1%} | below 0.2%: {float((p < 0.002).float().mean()):5.2%} | mean loss of the worst tenth {float(loss.topk(len(loss) // 10).values.mean()):.3f}")
# the hand-written model and a uniform guess, for scale
out_h, out_u = [], []
for start in range(0, len(held), 8192):
    chunk = held[start:start + 8192]
    legal = data["legal"][chunk].long(); real = legal != T.PAD_CLASS
    same = (data["flags"][chunk] & 1).bool() & real
    hand = data["hand"][chunk].float().masked_fill(~real, float("-inf"))
    out_h.append(T.restricted(T.with_floor(torch.log_softmax(hand, dim=1), real), same, data["played"][chunk]))
    uniform = torch.log_softmax(torch.zeros_like(hand).masked_fill(~real, float("-inf")), dim=1)
    out_u.append(T.restricted(uniform, same, data["played"][chunk]))
show("uniform", torch.cat(out_u)); show("hand-written", torch.cat(out_h))
for item in sys.argv[1:]:
    name, run = item.split("=")
    told = run.endswith(":told")
    model = T.load_model(HOME / "fow/runs" / run.replace(":told", "") / "opp.pt", device)
    show(name, losses(model, 1.0 if told else 0.0))
    del model
