import sys
import numpy as np
t = dict(np.load(sys.argv[1]))
blind = t["capture"] & (t["unseen"] | ~t["attacked"])
mine = t["attacked"] & t["unseen"] & (t["loss"] >= 0.10) & (t["hang"] >= 100)
good = t["loss"] <= 0.03
print("blind captures open:", blind.sum(), "played:", (blind & t["played"]).sum(), "versions", np.unique(t["version"]))
print("\nplayed blind captures by what the BELIEF said of cover: n | truly covered | mines (sum of losses) | mean loss | share of open ones in the bin that we played")
for lo, hi in ((0, 0.02), (0.02, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 0.85), (0.85, 1.01)):
    b = blind & (t["belief"] >= lo) & (t["belief"] < hi)
    p = b & t["played"]
    print(f"  {lo:.2f}-{hi:.2f}: {p.sum():4d} | {t['attacked'][p].mean() if p.sum() else 0:4.0%} | {(p & mine).sum():3d} ({t['loss'][p & mine].sum():4.1f}) | {100*t['loss'][p].mean() if p.sum() else 0:5.2f}% | {p.sum()/max(b.sum(),1):5.1%} of {b.sum()}")
print("\nthe same by the NETWORK's danger")
for lo, hi in ((0, 0.02), (0.02, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 0.85), (0.85, 1.01)):
    b = blind & (t["head"] >= lo) & (t["head"] < hi)
    p = b & t["played"]
    print(f"  {lo:.2f}-{hi:.2f}: {p.sum():4d} | {t['attacked'][p].mean() if p.sum() else 0:4.0%} | {(p & mine).sum():3d} ({t['loss'][p & mine].sum():4.1f}) | {100*t['loss'][p].mean() if p.sum() else 0:5.2f}% | {p.sum()/max(b.sum(),1):5.1%} of {b.sum()}")
print("\nthe played blind-capture mines one by one: version man victim | belief network | loss hang | status particles truth-weight")
for i in np.flatnonzero(blind & mine & t["played"]):
    print(f"  v{t['version'][i]} {t['man'][i]}x{t['victim'][i]} | {t['belief'][i]:.2f} {t['head'][i]:.2f} | {t['loss'][i]:.2f} {t['hang'][i]:4d} | {('remembered','home','secret')[t['status'][i]]:10s} {t['particles'][i]:6d} {t['truth_weight'][i]:.4f}")
# when the belief says the cover is likely and we take all the same: was the capture still right by the truth?
p = blind & t["played"] & (t["belief"] >= 0.6)
print(f"\nplayed although the belief said cover 0.6+: {p.sum()}; truly covered {t['attacked'][p].mean():.0%}; truth-best or near (loss<=0.03) {good[p].mean():.0%}; mines {(p & mine).sum()}; mean loss {100*t['loss'][p].mean():.2f}%")
p = blind & t["played"] & (t["belief"] < 0.1)
print(f"played with the belief under 0.1: {p.sum()}; truly covered {t['attacked'][p].mean():.0%}; near best {good[p].mean():.0%}; mines {(p & mine).sum()} (losses {t['loss'][p & mine].sum():.1f}); mean loss {100*t['loss'][p].mean():.2f}%")
