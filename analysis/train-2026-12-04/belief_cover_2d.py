import sys
import numpy as np
t = dict(np.load(sys.argv[1]))
blind = t["capture"] & (t["unseen"] | ~t["attacked"])
quiet = ~t["capture"] & (t["unseen"] | ~t["attacked"])
mine = t["attacked"] & t["unseen"] & (t["loss"] >= 0.10) & (t["hang"] >= 100)
B = ((0, 0.02), (0.02, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 1.01))
for title, kind in (("blind captures (open)", blind), ("quiet moves N+ (open)", quiet)):
    print(f"\n{title}: rows = belief says, columns = network says; cell = moves, truly attacked")
    print("  belief \\ net  | " + " | ".join(f"{lo:.2f}-{hi:.2f}    " for lo, hi in B))
    for lo, hi in B:
        cells = []
        for l2, h2 in B:
            p = kind & (t["belief"] >= lo) & (t["belief"] < hi) & (t["head"] >= l2) & (t["head"] < h2)
            cells.append(f"{p.sum():5d} {t['attacked'][p].mean():4.0%}  " if p.sum() >= 5 else f"{p.sum():5d}   -   ")
        print(f"  {lo:.2f}-{hi:.2f}     | " + " | ".join(cells))
    print("  the belief's calibration by its size (particles): says under 0.10 -> truly attacked | says 0.10-0.60 -> | says 0.60+ ->")
    for lo, hi in ((1, 30), (30, 100), (100, 1000), (1000, 10**9)):
        s = kind & (t["particles"] >= lo) & (t["particles"] < hi)
        a, b, c = s & (t["belief"] < 0.1), s & (t["belief"] >= 0.1) & (t["belief"] < 0.6), s & (t["belief"] >= 0.6)
        ha = s & (t["head"] < 0.1)
        print(f"    {lo:5d}-{hi if hi < 10**9 else 'up':>5}: {s.sum():6d} moves | {a.sum():5d} {t['attacked'][a].mean():5.1%} | {b.sum():5d} {t['attacked'][b].mean():4.0%} | {c.sum():5d} {t['attacked'][c].mean():4.0%} || network under 0.10: {ha.sum():5d} {t['attacked'][ha].mean():5.1%}"
              f" || log loss belief {-np.mean(np.where(t['attacked'][s], np.log(np.clip(t['belief'][s], .005, .995)), np.log(1 - np.clip(t['belief'][s], .005, .995)))):.3f}"
              f" network {-np.mean(np.where(t['attacked'][s], np.log(np.clip(t['head'][s], .005, .995)), np.log(1 - np.clip(t['head'][s], .005, .995)))):.3f}")
    # the played ones in the disagreement cell
    d = kind & (t["belief"] < 0.1) & (t["head"] >= 0.6)
    p = d & t["played"]
    print(f"  belief under 0.10 and network 0.60+: open {d.sum()}, truly attacked {t['attacked'][d].mean():.0%}; played {p.sum()}, mines among them {(p & mine).sum()} (losses {t['loss'][p & mine].sum():.2f}), mean loss of the played {100 * t['loss'][p].mean() if p.sum() else 0:.2f}%, played and near best {(t['loss'][p] <= 0.03).sum()}")
    for k in (30, 100, 300):
        small = kind & (t["particles"] < k)
        d2 = small & (t["belief"] < 0.3) & (t["head"] >= 0.6)
        p2 = d2 & t["played"]
        print(f"  under {k} particles, belief under 0.30, network 0.60+: open {d2.sum()}, truly attacked {t['attacked'][d2].mean() if d2.sum() else 0:.0%}; played {p2.sum()}, mines {(p2 & mine).sum()} (losses {t['loss'][p2 & mine].sum():.2f}), near best {(t['loss'][p2] <= 0.03).sum()}, sum of all their losses {t['loss'][p2].sum():.2f}")
