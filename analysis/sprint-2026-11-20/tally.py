import re, sys
from pathlib import Path
for name in sys.argv[1:]:
    log = Path.home() / "fow/runs/logs" / f"arena-{name}.log"
    a = n = 0.0
    reasons = {}
    for line in log.read_text().splitlines():
        m = re.search(r"pair (\d+) A=(white|black): (\S+) \(([^,]+),", line)
        if not m:
            continue
        colour, result, reason = m.group(2), m.group(3), m.group(4)
        n += 1
        if result == "1/2-1/2":
            a += 0.5
        elif (result == "1-0") == (colour == "white"):
            a += 1
        reasons[reason] = reasons.get(reason, 0) + 1
    print(f"{name}: A {a}/{int(n)} = {100*a/max(1,n):.1f}%  {reasons}")
