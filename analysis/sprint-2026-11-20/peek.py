import json, sys
from pathlib import Path
p = Path.home() / "fow/runs/arena" / sys.argv[1] / "pair0003-aw.json"
d = json.loads(p.read_text())
def show(x, depth=0, key=""):
    pad = "  " * depth
    if isinstance(x, dict):
        print(pad + key + " {" + ", ".join(list(x)[:25]) + "}")
        if depth < 2:
            for k, v in list(x.items())[:25]:
                if isinstance(v, (dict, list)):
                    show(v, depth + 1, k)
                else:
                    print(pad + "  " + k + " = " + repr(v)[:160])
    elif isinstance(x, list):
        print(pad + key + f" [list of {len(x)}]")
        if x and depth < 3:
            show(x[min(20, len(x) - 1)], depth + 1, key + "[i]")
    else:
        print(pad + key + " = " + repr(x)[:200])
show(d)
