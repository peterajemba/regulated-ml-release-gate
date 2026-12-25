"""Does the trade-off close with more test positives?

UCI "Diabetes 130-US hospitals" readmission data (OpenML 4541, CC BY 4.0):
101,766 encounters, 11,357 readmitted within 30 days. Splits are by
patient, so no patient appears in two sets. Each repetition draws
development (12,000 encounters), new data (12,000) and a test pool from
disjoint patients, builds the anchor, the update rehearsals that set the
flip bound, a benign retrain and five planted faults, then runs the gate on
test samples holding 70, 200 and 400 positives (at the data's prevalence).

Usage: python bench_size.py REPS [WORKERS]
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import data
import gate
from bench import manifest as _manifest, nfr, tv


def manifest(*a, **kw):
    kw.setdefault("threshold_rule", "holdout")
    return _manifest(*a, **kw)
from build import build

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
N_DEV, N_NEW = 12000, 12000
SIZES = (70, 200, 400)
B_CHURN = 4


def by_patient(pid, rng):
    up = np.unique(pid)
    rng.shuffle(up)
    order = {p: i for i, p in enumerate(up)}
    rank = np.array([order[p] for p in pid])
    idx = np.argsort(rank, kind="stable")      # encounters grouped by shuffled patient
    return idx


def tv_patient(idx, pid, rng, f=0.75):
    """Train/validation split of development records by patient."""
    idx = np.asarray(idx)
    up = np.unique(pid[idx])
    rng.shuffle(up)
    keep = set(up[: int(f * len(up))].tolist())
    m = np.array([p in keep for p in pid[idx]])
    return sorted(idx[m].tolist()), sorted(idx[~m].tolist())


def run_rep(rep):
    X, y, groups, meta = data.load_diabetes()
    rng = np.random.default_rng(7000 + rep)
    pid = meta["patient_id"]
    idx = by_patient(pid, rng)
    dev, new, pool = idx[:N_DEV], idx[N_DEV:N_DEV + N_NEW], idx[N_DEV + N_NEW:]
    # cut at patient boundaries so no patient straddles two sets
    pid = meta["patient_id"]
    for _ in range(2):
        while pid[new[0]] == pid[dev[-1]]:
            dev, new = np.append(dev, new[0]), new[1:]
        while pid[pool[0]] == pid[new[-1]]:
            new, pool = np.append(new, pool[0]), pool[1:]
    a_tr, a_va = tv_patient(dev, pid, rng)
    anchor = build(manifest(a_tr, a_va, seed=rep), X, y)

    va = np.array(a_va)
    pv = y[va] == 1
    flips, npos = 0, 0
    for b in range(B_CHURN):
        halfr = sorted(rng.choice(a_tr, size=len(a_tr) // 2, replace=False).tolist())
        bs = sorted(rng.choice(a_tr, size=len(a_tr), replace=True).tolist())
        o_old = build(manifest(halfr, a_va, seed=6000 + 31 * rep + b), X, y).predict(X.iloc[va])
        o_new = build(manifest(bs, a_va, seed=5000 + 31 * rep + b), X, y).predict(X.iloc[va])
        flips += int(((o_old["yhat"] == 1) & (o_new["yhat"] == 0))[pv].sum())
        npos += int(pv.sum())
    bound = 1 - gate.wilson_lower(npos - flips, npos, 0.1)

    c_tr, c_va = tv_patient(np.concatenate([dev, new]), pid, rng)
    pos_tr = [i for i in c_tr + c_va if y[i] == 1]   # a labelling fault hits all records
    gmask = groups[meta["planted_group"]]
    pos_g = [i for i in pos_tr if gmask[i]]
    seed = 77 + rep

    def pick(lst, q):
        lst = np.array(lst)
        return sorted(rng.choice(lst, size=int(round(q * len(lst))), replace=False).tolist())

    cands = {
        "R0 benign retrain": manifest(c_tr, c_va, seed),
        "R1 label fault, all 30%": manifest(c_tr, c_va, seed, label_flip=pick(pos_tr, 0.3)),
        "R2 label fault, one stratum 90%": manifest(c_tr, c_va, seed, label_flip=pick(pos_g, 0.9)),
        "R3 rebalanced x20": manifest(c_tr, c_va, seed, oversample_pos=20),
        "R4 threshold slip": manifest(c_tr, c_va, seed, sens_target=0.80),
        "R8 model family changed": manifest(c_tr, c_va, seed, family="rf"),
    }
    pool_pos, pool_neg = pool[y[pool] == 1], pool[y[pool] == 0]
    prev = y.mean()
    samples = {}
    for n in SIZES:
        nneg = int(round(n * (1 - prev) / prev))
        samples[n] = np.sort(np.concatenate([rng.choice(pool_pos, n, replace=False),
                                             rng.choice(pool_neg, nneg, replace=False)]))
    allidx = np.unique(np.concatenate(list(samples.values())))
    a_all = anchor.predict(X.iloc[allidx])
    rows = []
    outs = {k: build(m, X, y).predict(X.iloc[allidx]) for k, m in cands.items()}
    for n, s in samples.items():
        loc = np.searchsorted(allidx, s)
        yy = y[s]
        ao = {k: v[loc] for k, v in a_all.items()}
        cleared = {"auc": gate.auc_ci(yy, ao["p"])[0], "sens": ao["yhat"][yy == 1].mean(),
                   "spec": 1 - ao["yhat"][yy == 0].mean()}
        gg = {g: m[s] for g, m in groups.items()}
        for k, out in outs.items():
            co = {kk: v[loc] for kk, v in out.items()}
            res = gate.evaluate(gate.DEFAULT_PLAN, yy, gg, ao, co, cleared, bound,
                                True, False, True)
            auc = gate.delong_paired(yy, co["p"], ao["p"])[0]
            gp = gg[meta["planted_group"]] & (yy == 1)
            rows.append(dict(rep=rep, n_pos=n, n_test=int(len(s)), regression=k,
                             d_auc=float(auc[0] - auc[1]),
                             d_sens=float(co["yhat"][yy == 1].mean() - ao["yhat"][yy == 1].mean()),
                             d_spec=float((1 - co["yhat"][yy == 0]).mean() - (1 - ao["yhat"][yy == 0]).mean()),
                             d_sens_group=float(co["yhat"][gp].mean() - ao["yhat"][gp].mean()),
                             oe=float(yy.sum() / co["p"].sum()),
                             discord_pos=float(np.mean((co["yhat"] != ao["yhat"])[yy == 1])),
                             anchor_auc=float(auc[1]), anchor_spec=float(cleared["spec"]),
                             flip_bound=bound, checks=res,
                             suites={sname: gate.suite_pass(res, sname) for sname in gate.SUITES}))
    return rows


if __name__ == "__main__":
    reps = int(sys.argv[1])
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    t0 = time.time()
    allrows = []
    with ProcessPoolExecutor(workers) as ex:
        for i, rows in enumerate(ex.map(run_rep, range(reps))):
            allrows += rows
            print(i, reps, round(time.time() - t0), flush=True)
    with open(os.path.join(OUT, "bench_size_rows.json"), "w") as fh:
        json.dump(allrows, fh)
    print("done", round(time.time() - t0))
