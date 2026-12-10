"""Write opp.bin and teams.npz for a team-aware network that was fitted before the trainer wrote them itself.
    PYTHONPATH=. python export-teams.py RUN_DIR [DATA_DIR]"""
import glob, sys
from pathlib import Path
import numpy as np, torch
from sprint.search.pywrap import write_opponent_net
from sprint.train import train_opp as T
run = Path(sys.argv[1]); data = Path(sys.argv[2]) if len(sys.argv) > 2 else Path.home() / "fow/data/oppdata"
model = T.load_model(run / "opp.pt", torch.device("cpu"))
assert model.team is not None and not model.late
first, second = model.dense.in_features, model.dense.out_features
write_opponent_net(run / "opp.bin", first, second, model.flat())
rating = np.concatenate([np.load(f)["mover_rating"] for f in sorted(glob.glob(str(data / "opp-*.npz")))])
values, counts = np.unique(rating, return_counts=True)
order = np.argsort(-counts)[:T.TEAMS]
np.savez(run / "teams.npz", table=model.team.weight.detach().float().numpy(), ratings=values[order])
print(run.name, first, second, "teams:", len(order), "table", model.team.weight.shape)
