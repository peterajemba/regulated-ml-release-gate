"""Successive updates each a little worse: chained comparison versus an
anchored one.

Each update k retrains on development plus new data and sets its threshold
for a sensitivity target that slips by 0.03 per update (0.90, 0.87, ...),
so each step loses less than the 0.05 sensitivity margin. The test set is
split once: a gate half (used by every decision, as a reused sequestered
set would be) and a truth half (never used for decisions; it measures what
was actually deployed).

Policies
  chain     paired non-inferiority against the last released version only
  anchored  paired non-inferiority against the cleared anchor and the last
            released version
  anchored_budget  as anchored, with alpha/2^k for update k (total < alpha)
  bars      absolute bars on point estimates, from the anchor's cleared values
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import bench
import data
import gate
from build import build, row_hashes

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
K = 8


def ni_pass(y, cand, ref, plan, alpha=None):
    a = plan["alpha"] if alpha is None else alpha
    pos = y == 1
    aucs, cov = gate.delong_paired(y, cand["p"], ref["p"])
    dse = np.sqrt(max(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1], 1e-12))
    ok_auc = (aucs[0] - aucs[1]) - gate.Z(1 - a) * dse > -plan["margin_auc"]
    d, se, _ = gate.paired_prop_diff((cand["yhat"] == y)[pos], (ref["yhat"] == y)[pos])
    ok_s = d - gate.Z(1 - a) * se > -plan["margin_sens"]
    d, se, _ = gate.paired_prop_diff((cand["yhat"] == y)[~pos], (ref["yhat"] == y)[~pos])
    ok_p = d - gate.Z(1 - a) * se > -plan["margin_spec"]
    return bool(ok_auc and ok_s and ok_p)


def harm_ok(y, cand, ref, plan, alpha=None):
    """Harm mode: refuse only on evidence of a loss beyond the margin (Holm
    over AUC, sensitivity, specificity)."""
    a = plan["alpha"] if alpha is None else alpha
    pos = y == 1
    aucs, cov = gate.delong_paired(y, cand["p"], ref["p"])
    dse = np.sqrt(max(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1], 1e-12))
    cn, co = cand["yhat"] == y, ref["yhat"] == y
    ps = [gate.stats.norm.cdf((aucs[0] - aucs[1] + plan["margin_auc"]) / dse)]
    for mask, mg in ((pos, plan["margin_sens"]), (~pos, plan["margin_spec"])):
        d, se, _ = gate.paired_prop_diff(cn[mask], co[mask])
        ps.append(gate.stats.norm.cdf((d + mg) / se))
    return not gate.holm(ps, a)


POLICIES = ("bars", "ni_chain", "ni_anchored", "harm_chain", "harm_anchored",
            "harm_anchored_budget")


def run(args):
    name, rep = args
    X, y, groups, meta = data.LOADERS[name]()
    H = row_hashes(X)
    rng = np.random.default_rng(9000 + rep)
    dev, new, test = bench.split(y, H, rng)
    test = np.array(test)
    rng.shuffle(test)
    gset, tset = np.sort(test[: len(test) // 2]), np.sort(test[len(test) // 2:])
    a_tr, a_va = bench.tv(dev, rng)
    anchor = build(bench.manifest(a_tr, a_va, seed=rep), X, y)
    c_tr, c_va = bench.tv(sorted(list(dev) + list(new)), rng)
    cands = [build(bench.manifest(c_tr, c_va, seed=100 * rep + k,
                                  sens_target=0.90 - 0.03 * k), X, y) for k in range(1, K + 1)]
    yg, yt = y[gset], y[tset]
    A_g, A_t = anchor.predict(X.iloc[gset]), anchor.predict(X.iloc[tset])
    G = [c.predict(X.iloc[gset]) for c in cands]
    T = [c.predict(X.iloc[tset]) for c in cands]
    cleared = {"auc": gate.auc_ci(yg, A_g["p"])[0], "sens": A_g["yhat"][yg == 1].mean(),
               "spec": 1 - A_g["yhat"][yg == 0].mean()}
    plan = gate.DEFAULT_PLAN

    def truth(o):
        return float(o["yhat"][yt == 1].mean())

    out = dict(dataset=name, rep=rep, anchor_truth_sens=truth(A_t),
               cand_truth_sens=[truth(t) for t in T])
    for pol in POLICIES:
        cur_g, cur_t, path = A_g, A_t, []
        for k in range(K):
            c = G[k]
            ak = plan["alpha"] / 2 ** (k + 1)
            if pol == "bars":
                ok = (gate.auc_ci(yg, c["p"])[0] >= cleared["auc"] - plan["margin_auc"]
                      and c["yhat"][yg == 1].mean() >= cleared["sens"] - plan["margin_sens"]
                      and 1 - c["yhat"][yg == 0].mean() >= cleared["spec"] - plan["margin_spec"])
            elif pol == "ni_chain":
                ok = ni_pass(yg, c, cur_g, plan)
            elif pol == "ni_anchored":
                ok = ni_pass(yg, c, A_g, plan) and ni_pass(yg, c, cur_g, plan)
            elif pol == "harm_chain":
                ok = harm_ok(yg, c, cur_g, plan)
            elif pol == "harm_anchored":
                ok = harm_ok(yg, c, A_g, plan) and harm_ok(yg, c, cur_g, plan)
            else:
                ok = harm_ok(yg, c, A_g, plan, ak) and harm_ok(yg, c, cur_g, plan, ak)
            if ok:
                cur_g, cur_t = c, T[k]
            path.append(dict(accepted=bool(ok), deployed_truth_sens=truth(cur_t)))
        out[pol] = path
    return out


if __name__ == "__main__":
    reps = int(sys.argv[1])
    jobs = [(n, r) for n in ("sick", "mammography") for r in range(reps)]
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 4) as ex:
        res = list(ex.map(run, jobs))
    with open(os.path.join(OUT, "biocreep.json"), "w") as fh:
        json.dump(res, fh)
    for name in ("sick", "mammography"):
        rr = [r for r in res if r["dataset"] == name]
        base = np.mean([r["anchor_truth_sens"] for r in rr])
        print(name, "anchor truth sens", round(base, 3))
        for pol in POLICIES:
            fin = np.mean([r[pol][-1]["deployed_truth_sens"] for r in rr])
            acc = np.mean([sum(p["accepted"] for p in r[pol]) for r in rr])
            print(" ", pol, "final truth sens", round(fin, 3), "drop", round(base - fin, 3),
                  "accepted/8", round(acc, 2))
