"""Worked example of the release record: build it, verify it, tamper with it.

1. Clear an anchor on the thyroid data and record it.
2. Put four candidate updates through the gate and record every decision,
   released or not (a refused update is evidence too).
3. Verify: the chain links hold, every version id is the hash of its
   manifest, and rebuilding each version and rerunning the gate reproduces
   the recorded results.
4. Tamper three ways and show which check catches each.
"""
import copy
import json
import os
import time

import numpy as np

import audit
import bench
import data
import gate
from build import CLEAN, build, row_hashes, sha

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
PLAN = gate.DEFAULT_PLAN


def gate_run(X, y, groups, test, anchor_m, cand_m, churn_bound, H):
    A = build(anchor_m, X, y)
    C = build(cand_m, X, y)
    C2 = build(cand_m, X, y)
    ao, co = A.predict(X.iloc[test]), C.predict(X.iloc[test])
    cleared = {"auc": gate.auc_ci(y[test], ao["p"])[0], "sens": ao["yhat"][y[test] == 1].mean(),
               "spec": 1 - ao["yhat"][y[test] == 0].mean()}
    res = gate.evaluate(PLAN, y[test], {g: m[test] for g, m in groups.items()}, ao, co,
                        cleared, churn_bound,
                        bench.frames_equal(A.features(X.iloc[test]), C.features(X.iloc[test])),
                        bool(set(H[cand_m["train_idx"]]) & set(H[test])),
                        bool(np.array_equal(co["p"], C2.predict(X.iloc[test])["p"])))
    return res


def verify(log, X, y, groups, H):
    ok, bad = audit.verify_chain(log)
    if not ok:
        return f"chain broken at entry {bad}"
    by_id = {}
    for i, e in enumerate(log):
        if sha(e["manifest"]) != e["version_id"]:
            return f"entry {i}: version id is not the hash of its manifest"
        by_id[e["version_id"]] = e["manifest"]
        if e["kind"] == "gate":
            test = np.array(e["test_idx"])
            if sha(sorted(H[test].tolist())) != e["test_set_hash"]:
                return f"entry {i}: test set differs from the one recorded"
            res = gate_run(X, y, groups, test, by_id[e["anchor_id"]], e["manifest"],
                           e["churn_bound"], H)
            if res != e["results"]:
                return f"entry {i}: rerun gives different results"
    return "verified"


if __name__ == "__main__":
    X, y, groups, meta = data.load_sick()
    H = row_hashes(X)
    rng = np.random.default_rng(2026)
    dev, new, test = bench.split(y, H, rng)
    test = np.array(test)
    a_tr, a_va = bench.tv(dev, rng)
    anchor_m = bench.manifest(a_tr, a_va, seed=1)
    log = []
    audit.append(log, dict(kind="clearance", version_id=sha(anchor_m), manifest=anchor_m,
                           parent=None, note="cleared anchor"))
    churn_bound = 0.10  # negative flips among positives
    c_tr, c_va = bench.tv(sorted(list(dev) + list(new)), rng)
    updates = [
        ("retrain with new data", bench.manifest(c_tr, c_va, seed=11)),
        ("retrain, two input columns swapped", bench.manifest(
            c_tr, c_va, seed=12, infer_pipe=dict(CLEAN, swap=["T3", "TT4"]))),
        ("retrain, threshold target 0.80", bench.manifest(c_tr, c_va, seed=13, sens_target=0.8)),
        ("retrain, unseeded build", bench.manifest(c_tr, c_va, seed=None)),
    ]
    parent = sha(anchor_m)
    t0 = time.time()
    for note, m in updates:
        res = gate_run(X, y, groups, test, anchor_m, m, churn_bound, H)
        released = all(res[c] for c in gate.SUITES["Full gate"])
        audit.append(log, dict(kind="gate", version_id=sha(m), manifest=m, parent=parent,
                               anchor_id=sha(anchor_m), test_idx=test.tolist(),
                               test_set_hash=sha(sorted(H[test].tolist())),
                               churn_bound=churn_bound, plan=PLAN, results=res,
                               alpha_spent=PLAN["alpha"], released=released, note=note))
        if released:
            parent = sha(m)
    build_time = time.time() - t0
    audit.save(log, os.path.join(OUT, "release_record.jsonl"))

    report = {"entries": [(e["kind"], e.get("note"), e.get("released"),
                           [k for k, v in (e.get("results") or {}).items() if not v])
                          for e in log]}
    t0 = time.time()
    report["verify_clean"] = verify(audit.load(os.path.join(OUT, "release_record.jsonl")),
                                    X, y, groups, H)
    report["verify_seconds"] = round(time.time() - t0, 1)
    report["gate_seconds"] = round(build_time, 1)

    t1 = copy.deepcopy(log)
    t1[2]["results"]["pipe_diff"] = True          # edit a refused result
    report["tamper_result_edit"] = verify(t1, X, y, groups, H)

    t2 = copy.deepcopy(log)
    t2[2]["results"]["pipe_diff"] = True          # edit and re-hash that entry
    t2[2]["entry_hash"] = sha({k: v for k, v in t2[2].items() if k != "entry_hash"})
    report["tamper_rehash_one_entry"] = verify(t2, X, y, groups, H)

    t3 = copy.deepcopy(log)                       # rewrite the whole chain from entry 2
    t3[2]["results"]["pipe_diff"] = True
    for i in range(2, len(t3)):
        t3[i]["prev_hash"] = t3[i - 1]["entry_hash"]
        t3[i]["entry_hash"] = sha({k: v for k, v in t3[i].items() if k != "entry_hash"})
    report["tamper_rewrite_chain"] = verify(t3, X, y, groups, H)
    report["head_hash"] = log[-1]["entry_hash"]
    report["head_hash_after_rewrite"] = t3[-1]["entry_hash"]

    t4 = copy.deepcopy(log)                       # swap in a different manifest
    t4[1]["manifest"] = dict(t4[1]["manifest"], seed=99)
    report["tamper_manifest"] = verify(t4, X, y, groups, H)

    with open(os.path.join(OUT, "audit_demo.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    print(json.dumps(report, indent=1))
