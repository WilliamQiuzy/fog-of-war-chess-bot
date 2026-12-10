"""The uniform share mixed into the model (the belief's prior_floor) and a temperature, scored per move on held-out
unseen moves of teams rated 1850+ (same-observation set).   python floor-scan.py RUN ..."""
import sys
from pathlib import Path
import torch
from sprint.train import train_opp as T
HOME = Path.home()
device = torch.device("cuda")
data = T.load(HOME / "fow/data/oppdata", device, None)
held = torch.nonzero((data["game"] % T.HOLDOUT_EVERY == 0) & (data["rating"] >= T.STRONG))[:, 0]
quiet = data["quiet"][held]
for run in sys.argv[1:]:
    model = T.load_model(HOME / "fow/runs" / run / "opp.pt", device)
    scores, reals, sames, played = [], [], [], []
    with torch.no_grad():
        for start in range(0, len(held), 8192):
            chunk = held[start:start + 8192]
            s, real = T.batch_scores(model, data, chunk)
            scores.append(s.float()); reals.append(real); sames.append((data["flags"][chunk] & 1).bool() & real); played.append(data["played"][chunk])
    scores, real, same, played = torch.cat(scores), torch.cat(reals), torch.cat(sames), torch.cat(played)
    print(run)
    for sharp in (1.0, 0.85, 0.7):
        logp = torch.log_softmax(sharp * scores, dim=1)
        row = []
        for floor in (0.0, 0.02, 0.05, 0.1, 0.2, 0.35):
            T.FLOOR = floor
            loss = T.restricted(T.with_floor(logp, real) if floor > 0 else logp, same, played)
            row.append(f"floor {floor:4.2f}: all {float(loss.mean()):.4f} unseen {float(loss[quiet].mean()):.4f} worst tenth {float(loss[quiet].topk(int(quiet.sum()) // 10).values.mean()):.2f}")
        print(f"  sharpness {sharp:4.2f} | " + " | ".join(row))
