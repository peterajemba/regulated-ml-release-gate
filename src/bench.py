"""Planted-regression benchmark.

For each dataset and each repetition:
  1. split de-duplicated records into development (anchor), new data, and a
     sequestered test set;
  2. build the cleared anchor and set the churn bound from bootstrap
     rebuilds on development data only (so the bound is fixed before any
     candidate is seen, as a change plan requires);
  3. build a benign retrain and one candidate per planted regression;
  4. run every gate check on the full test set and on a random half of it.

Usage: python bench.py REPS [WORKERS]
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import data
import gate
from build import CLEAN, build, row_hashes

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
UNIT_FACTOR = {"sick": 1000.0, "mammography": 10.0}
B_CHURN = 6
CHURN_MULT = 1.5


def split(y, hashes, rng, fr=(0.35, 0.35, 0.30)):
    """Split unique records so that identical rows never straddle sets."""
    uniq, first, inv = np.unique(hashes, return_index=True, return_inverse=True)
    yu = y[first]
    parts = [[], [], []]
    for cls in (0, 1):
        u = np.where(yu == cls)[0]
        rng.shuffle(u)
        a = int(round(fr[0] * len(u)))
        b = int(round((fr[0] + fr[1]) * len(u)))
        parts[0] += list(u[:a]); parts[1] += list(u[a:b]); parts[2] += list(u[b:])
    sets = []
    for p in parts:
        mask = np.isin(inv, p)
        sets.append(np.where(mask)[0])
    return sets


def tv(idx, rng, f=0.75):
    idx = np.array(idx).copy()
    rng.shuffle(idx)
    k = int(f * len(idx))
    return sorted(idx[:k].tolist()), sorted(idx[k:].tolist())


def manifest(train, val, seed, **kw):
    m = dict(family="hgb", seed=seed, train_idx=train, val_idx=val, sens_target=0.9,
             train_pipe=CLEAN, infer_pipe=CLEAN, oversample_pos=1, label_flip=[])
    m.update(kw)
    return m


def nfr(anchor_out, cand_out, y):
    ca, cc = anchor_out["yhat"] == y, cand_out["yhat"] == y
    return float(np.mean(ca & ~cc))


def frames_equal(A, B):
    a, b = A.to_numpy(), B.to_numpy()
    return bool(np.array_equal(np.isnan(a), np.isnan(b)) and
                np.allclose(np.nan_to_num(a), np.nan_to_num(b), rtol=0, atol=0))


def run_rep(args):
    name, rep = args
    X, y, groups, meta = data.LOADERS[name]()
    H = row_hashes(X)
    rng = np.random.default_rng(1000 + rep)
    dev, new, test = split(y, H, rng)
    a_tr, a_va = tv(dev, rng)
    anchor = build(manifest(a_tr, a_va, seed=rep), X, y)

    # churn bound from update rehearsals on development data only: a model
    # fit on a random half of the anchor's training records is "updated" to
    # one fit on a bootstrap of all of them (the data roughly doubles, as in
    # a real update), and negative flips are counted on the anchor's
    # validation records
    churn, churn_pos = [], []
    va = np.array(a_va)
    for b in range(B_CHURN):
        halfr = sorted(rng.choice(a_tr, size=len(a_tr) // 2, replace=False).tolist())
        bs = sorted(rng.choice(a_tr, size=len(a_tr), replace=True).tolist())
        m_old = build(manifest(halfr, a_va, seed=6000 + 31 * rep + b), X, y)
        m_new = build(manifest(bs, a_va, seed=5000 + 31 * rep + b), X, y)
        o_old, o_new = m_old.predict(X.iloc[va]), m_new.predict(X.iloc[va])
        churn.append(nfr(o_old, o_new, y[va]))
        pv = y[va] == 1
        churn_pos.append(nfr({k: v[pv] for k, v in o_old.items()},
                             {k: v[pv] for k, v in o_new.items()}, y[va][pv]))
    churn_bound = CHURN_MULT * max(churn)
    churn_bound_pos = CHURN_MULT * max(churn_pos)

    c_tr, c_va = tv(sorted(list(dev) + list(new)), rng)
    pos_tr = [i for i in c_tr if y[i] == 1]
    gmask = groups[meta["planted_group"]]
    pos_g = [i for i in pos_tr if gmask[i]]
    seed = 77 + rep

    def pick(lst, q):
        lst = np.array(lst)
        k = int(round(q * len(lst)))
        return sorted(rng.choice(lst, size=k, replace=False).tolist()) if k else []

    cands = {
        ("R0 benign retrain", "-"): manifest(c_tr, c_va, seed),
        ("R1 label fault, all", "30%"): manifest(c_tr, c_va, seed, label_flip=pick(pos_tr, 0.3)),
        ("R1 label fault, all", "60%"): manifest(c_tr, c_va, seed, label_flip=pick(pos_tr, 0.6)),
        ("R2 label fault, one stratum", "50%"): manifest(c_tr, c_va, seed, label_flip=pick(pos_g, 0.5)),
        ("R2 label fault, one stratum", "90%"): manifest(c_tr, c_va, seed, label_flip=pick(pos_g, 0.9)),
        ("R3 rebalanced, not recalibrated", "x5"): manifest(c_tr, c_va, seed, oversample_pos=5),
        ("R3 rebalanced, not recalibrated", "x20"): manifest(c_tr, c_va, seed, oversample_pos=20),
        ("R4 threshold slip", "sens 0.80"): manifest(c_tr, c_va, seed, sens_target=0.80),
        ("R5 unit change at input", f"x{UNIT_FACTOR[name]:g}"): manifest(
            c_tr, c_va, seed, infer_pipe=dict(CLEAN, scale={meta["unit_feature"]: UNIT_FACTOR[name]})),
        ("R7 two columns swapped at input", "-"): manifest(
            c_tr, c_va, seed, infer_pipe=dict(CLEAN, swap=list(meta["swap_features"]))),
        ("R8 model family changed", "random forest"): manifest(c_tr, c_va, seed, family="rf"),
        ("R9 test records leaked into training", "50%"): manifest(
            sorted(c_tr + pick(list(test), 0.5)), c_va, seed),
        ("R10 unseeded build", "-"): manifest(c_tr, c_va, None),
    }
    if meta["has_missing"]:
        cands[("R6 missing values filled with 0", "-")] = manifest(
            c_tr, c_va, seed, infer_pipe=dict(CLEAN, fill_missing=0.0))

    test = np.array(test)
    half = np.sort(rng.choice(test, size=len(test) // 2, replace=False))
    Htest = set(H[test])
    a_full = anchor.predict(X.iloc[test])
    a_feat = anchor.features(X.iloc[test])
    rec = dict(dataset=name, rep=rep, test_idx=test.tolist(),
               half_idx=half.tolist(), churn=churn, churn_bound=churn_bound,
               churn_pos=churn_pos, churn_bound_pos=churn_bound_pos,
               anchor_p=a_full["p"].tolist(), anchor_yhat=a_full["yhat"].tolist(),
               cands=[])
    for (reg, sev), m in cands.items():
        cand = build(m, X, y)
        again = build(m, X, y)
        out = cand.predict(X.iloc[test])
        rec["cands"].append(dict(
            regression=reg, severity=sev,
            p=out["p"].tolist(), yhat=out["yhat"].tolist(),
            repro=bool(np.array_equal(out["p"], again.predict(X.iloc[test])["p"])),
            pipe_equal=frames_equal(a_feat, cand.features(X.iloc[test])),
            overlap=bool(set(H[m["train_idx"]]) & Htest)))
    return rec


def evaluate_rec(rec, plan=None):
    """Run the gate on a stored repetition (full and half test sets)."""
    plan = plan or gate.DEFAULT_PLAN
    X, y, groups, meta = data.LOADERS[rec["dataset"]]()
    test = np.array(rec["test_idx"])
    # churn bound among positives: pooled rehearsal flips over all rehearsals,
    # upper one-sided 95% Wilson bound (a single rehearsal on ~20 validation
    # positives often shows no flip at all, so its maximum is no bound)
    rng = np.random.default_rng(1000 + rec["rep"])
    dev, _, _ = split(y, row_hashes(X), rng)
    _, a_va = tv(dev, rng)
    npos = int(y[a_va].sum())
    k = int(round(sum(rec["churn_pos"]) * npos))
    N = npos * len(rec["churn_pos"])
    bound = 1 - gate.wilson_lower(N - k, N, 2 * plan["alpha"])
    a_full = {"p": np.array(rec["anchor_p"]), "yhat": np.array(rec["anchor_yhat"])}
    cleared = {"auc": gate.auc_ci(y[test], a_full["p"])[0],
               "sens": a_full["yhat"][y[test] == 1].mean(),
               "spec": 1 - a_full["yhat"][y[test] == 0].mean()}
    rows = []
    for c in rec["cands"]:
        out = {"p": np.array(c["p"]), "yhat": np.array(c["yhat"])}
        for tag, idx in (("full", test), ("half", np.array(rec["half_idx"]))):
            pos_in = np.isin(test, idx)
            yy = y[idx]
            ao = {k: v[pos_in] for k, v in a_full.items()}
            co = {k: v[pos_in] for k, v in out.items()}
            gg = {g: msk[idx] for g, msk in groups.items()}
            res = gate.evaluate(plan, yy, gg, ao, co, cleared, bound,
                                c["pipe_equal"], c["overlap"], c["repro"])
            auc = gate.delong_paired(yy, co["p"], ao["p"])[0]
            gp = gg[meta["planted_group"]] & (yy == 1)
            rows.append(dict(
                dataset=rec["dataset"], rep=rec["rep"], regression=c["regression"],
                severity=c["severity"], test=tag, n_test=int(len(idx)), n_pos=int(yy.sum()),
                d_auc=float(auc[0] - auc[1]),
                d_sens=float(co["yhat"][yy == 1].mean() - ao["yhat"][yy == 1].mean()),
                d_spec=float((1 - co["yhat"][yy == 0]).mean() - (1 - ao["yhat"][yy == 0]).mean()),
                d_sens_group=float(co["yhat"][gp].mean() - ao["yhat"][gp].mean()),
                oe=float(yy.sum() / co["p"].sum()),
                nfr=nfr(ao, co, yy), churn_bound=bound,
                nfr_pos=nfr({k: v[yy == 1] for k, v in ao.items()},
                            {k: v[yy == 1] for k, v in co.items()}, yy[yy == 1]),
                discord_pos=float(np.mean((co["yhat"] != ao["yhat"])[yy == 1])),
                checks=res,
                suites={s: gate.suite_pass(res, s) for s in gate.SUITES}))
    return rows


if __name__ == "__main__":
    reps = int(sys.argv[1])
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    jobs = [(n, r) for n in ("sick", "mammography") for r in range(reps)]
    t0 = time.time()
    recs = []
    with ProcessPoolExecutor(workers) as ex:
        for i, rec in enumerate(ex.map(run_rep, jobs)):
            recs.append(rec)
            if i % 10 == 0:
                print(i, len(jobs), round(time.time() - t0), flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "bench_raw.json"), "w") as fh:
        json.dump(recs, fh)
    print("done", len(recs), round(time.time() - t0))
