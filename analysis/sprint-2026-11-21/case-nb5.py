import json, sys
from pathlib import Path
import numpy as np, torch
from sprint.search import pywrap
from sprint.train import train_opp
moves = "d2d4 d7d5 c1f4 c7c5 g1f3 b8c6 c2c3 c5d4 c3d4 c8f5 b1c3 e7e6 e2e3 f8d6 f4d6 d8d6 f3h4 g8f6 c3b5".split()
data = pywrap.game_tokens(moves, memory=True)
ply = 18
legal = data["legal"][ply].astype(np.int64)
real = legal != 0xFFFF
same = (data["flags"][ply] & 1).astype(bool) & real
name = lambda cls: "abcdefgh"[(cls // 64) % 8] + str((cls // 64) // 8 + 1) + "abcdefgh"[(cls % 64) % 8] + str((cls % 64) // 8 + 1)
for run in sys.argv[1:]:
    model = train_opp.load_model(Path.home() / "fow/runs" / run / "opp.pt", torch.device("cpu"))
    tokens = torch.from_numpy(data["tokens"][ply:ply + 1].astype(np.int64)); tokens[tokens < 0] = train_opp.TOKENS
    memory = torch.from_numpy(data["memory"][ply:ply + 1].astype(np.int64)); memory[memory < 0] = train_opp.MEMORY
    with torch.no_grad():
        scores = model(tokens, None, None, memory) if getattr(model, "memory", None) is not None else model(tokens, None, None)
    s = scores[0, torch.from_numpy(np.where(real, legal, 0))].masked_fill(~torch.from_numpy(real), float("-inf"))
    p_all = torch.softmax(s, 0).numpy()
    p_same = torch.softmax(s.masked_fill(~torch.from_numpy(same), float("-inf")), 0).numpy()
    order = np.argsort(-p_all)[:8]
    print(run, "| all moves:", ", ".join(f"{name(int(legal[i]))} {p_all[i]:.3f}" for i in order))
    order = np.argsort(-p_same)[:8]
    print("   among the moves that look the same to us:", ", ".join(f"{name(int(legal[i]))} {p_same[i]:.3f}" for i in order))
