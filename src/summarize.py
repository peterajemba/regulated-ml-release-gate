"""Turn the stored benchmark runs into the paper's tables."""
import json
import os
import sys
from collections import defaultdict

import numpy as np

import bench
import gate

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")

if __name__ == "__main__":
    recs = json.load(open(os.path.join(OUT, "bench_raw.json")))
    rows = []
    for r in recs:
        rows += bench.evaluate_rec(r)
    json.dump(rows, open(os.path.join(OUT, "bench_rows.json"), "w"))
    checks = list(rows[0]["checks"].keys())
    suites = list(gate.SUITES.keys())
    table = defaultdict(lambda: defaultdict(list))
    eff = defaultdict(lambda: defaultdict(list))
    for x in rows:
        key = (x["dataset"], x["test"], x["regression"], x["severity"])
        for s in suites:
            table[key]["S:" + s].append(not x["suites"][s])   # True = caught
        for c in checks:
            table[key]["C:" + c].append(not x["checks"][c])
        for m in ("d_auc", "d_sens", "d_spec", "d_sens_group", "oe", "nfr", "discord_pos", "n_pos"):
            eff[key][m].append(x[m])
    summary = []
    for key in sorted(table):
        d = {k: float(np.mean(v)) for k, v in table[key].items()}
        e = {k: float(np.median(v)) for k, v in eff[key].items()}
        summary.append(dict(dataset=key[0], test=key[1], regression=key[2], severity=key[3],
                            n=len(table[key]["S:Full gate"]), caught=d, effect=e))
    json.dump(summary, open(os.path.join(OUT, "bench_summary.json"), "w"), indent=1)
    churn = {n: float(np.median([r["churn_bound"] for r in recs if r["dataset"] == n]))
             for n in ("sick", "mammography")}
    print("median churn bound", churn)
    for tag in ("full", "half"):
        print("\n=== test", tag)
        print(f"{'dataset':12s} {'regression':38s} {'sev':12s} " + " ".join(f"{s[:10]:>10s}" for s in suites)
              + " | " + " ".join(f"{c[:8]:>8s}" for c in checks)
              + " | dAUC dSens dSpec dSg O/E nfr")
        for s_ in summary:
            if s_["test"] != tag:
                continue
            c = s_["caught"]; e = s_["effect"]
            print(f"{s_['dataset']:12s} {s_['regression'][:38]:38s} {s_['severity'][:12]:12s} "
                  + " ".join(f"{c['S:'+s]:10.2f}" for s in suites) + " | "
                  + " ".join(f"{c['C:'+k]:8.2f}" for k in checks)
                  + f" | {e['d_auc']:+.3f} {e['d_sens']:+.3f} {e['d_spec']:+.3f} {e['d_sens_group']:+.3f}"
                  f" {e['oe']:.2f} {e['nfr']:.3f} npos={e['n_pos']:.0f}")
