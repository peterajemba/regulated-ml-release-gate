"""Fig. 1 of the JBHI paper: sensitivity of the released version over eight
updates on the thyroid data, under each comparison policy (results/biocreep.json).

Usage (from src/): python make_figure.py
"""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
d = [r for r in json.load(open(sys.argv[1] if len(sys.argv) > 1 else "../results/biocreep.json")) if r["dataset"] == "sick"]
K = len(d[0]["bars"])
def mean(pol):
    a = np.array([[r["anchor_truth_sens"]] + [s["deployed_truth_sens"] for s in r[pol]] for r in d])
    return a.mean(0)
x = np.arange(K + 1)
plt.rcParams.update({"font.family": "serif", "font.size": 7.5})
fig, ax = plt.subplots(figsize=(3.45, 2.3))
for pol, lab, st in [("ni_anchored", "Non-inferiority vs anchor", "o-"),
                     ("bars", "Bars on point estimates", "s-"),
                     ("harm_anchored", "Harm checks vs anchor", "^-"),
                     ("harm_chain", "Harm checks vs last version", "v-"),
                     ("harm_anchored_budget", "Harm vs anchor, error budget", "d-")]:
    m = mean(pol)
    ax.plot(x, m, st, ms=3, lw=1, label=lab)
    print(pol, round(m[0], 3), round(m[-1], 3))
c = np.array([[r["anchor_truth_sens"]] + r["cand_truth_sens"] for r in d]).mean(0)
ax.plot(x[:len(c)], c, "k--", lw=0.8, label="Candidates (no gate)")
ax.set_xlabel("Updates put through the gate")
ax.set_ylabel("Sensitivity of released version")
ax.set_xticks(x)
ax.grid(alpha=0.3, lw=0.4)
ax.legend(fontsize=6, frameon=False, loc="lower left")
fig.tight_layout(pad=0.3)
fig.savefig("../results/fig_biocreep.pdf")
fig.savefig("../results/fig_biocreep.png", dpi=200)
print(len(d), "reps")
