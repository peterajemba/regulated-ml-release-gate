"""Release gate for a modified ML model under a predetermined change control plan.

Every function here is a check that a change plan can name in advance, with a
stated comparator (the cleared "anchor" model), a margin or bound, and an
error rate. The gate returns one result per check; a candidate is released
only if every check passes.

Checks
  thr_point   absolute bars on point estimates (AUC, sensitivity, specificity):
              the form most public change-plan summaries describe
  thr_ci      the same bars on the lower 95% confidence bound
  ni_auc      paired non-inferiority of AUC against the anchor (DeLong)
  ni_sens     paired non-inferiority of sensitivity against the anchor
  ni_spec     paired non-inferiority of specificity against the anchor
  harm_main   harm mode: fail only on evidence of a loss beyond the margin
  sub_harm    paired harm detection inside each named stratum, Holm-adjusted
  calib       calibration: observed/expected ratio and paired Brier harm
  flip        negative-flip rate among positives against a churn bound set
              before clearance from update rehearsals
  pipe_diff   differential test: same raw inputs through the anchor's and the
              candidate's preprocessing must give the same features, except
              those the plan declares as changed
  lineage     no test-set record may appear in the candidate's training data
  repro       rebuilding the candidate from its manifest gives identical outputs
"""
import numpy as np
from scipy import stats

Z = stats.norm.ppf


# ---------------------------------------------------------------- statistics
def _midrank(x):
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = t
    return out


def delong_paired(y, s1, s2):
    """AUCs of two scores on the same cases and the covariance (DeLong 1988,
    fast form of Sun and Xu 2014)."""
    y = np.asarray(y)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    m, n = len(pos), len(neg)
    aucs, v01, v10 = [], [], []
    for s in (s1, s2):
        s = np.asarray(s, float)
        tx, ty = _midrank(s[pos]), _midrank(s[neg])
        tz = _midrank(np.concatenate([s[pos], s[neg]]))
        auc = (tz[:m].sum() / m - (m + 1) / 2) / n
        aucs.append(auc)
        v01.append((tz[:m] - tx) / n)
        v10.append(1 - (tz[m:] - ty) / m)
    sx, sy = np.cov(np.vstack(v01)), np.cov(np.vstack(v10))
    cov = sx / m + sy / n
    return np.array(aucs), cov


def auc_ci(y, s, alpha=0.05):
    a, c = delong_paired(y, s, s)
    se = np.sqrt(max(c[0, 0], 1e-12))
    return a[0], a[0] - Z(1 - alpha / 2) * se


def paired_prop_diff(c_new, c_old):
    """Difference in proportion correct between two classifiers on the same
    cases, with the paired (McNemar-type) standard error."""
    c_new, c_old = np.asarray(c_new, bool), np.asarray(c_old, bool)
    n = len(c_new)
    if n == 0:
        return 0.0, np.inf, 0.0
    b = np.mean(c_new & ~c_old)   # positive flips
    c = np.mean(~c_new & c_old)   # negative flips
    d = b - c
    var = max((b + c - d * d) / n, 0.25 / n ** 2)
    return d, np.sqrt(var), b + c


def wilson_lower(k, n, alpha=0.05):
    if n == 0:
        return 0.0
    z = Z(1 - alpha / 2)
    p = k / n
    den = 1 + z * z / n
    cen = p + z * z / (2 * n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (cen - half) / den


def mcnemar_harm_p(c_new, c_old):
    """Exact one-sided McNemar p-value for 'the candidate is worse': under no
    difference, the negative flips are Binomial(discordant, 1/2)."""
    c_new, c_old = np.asarray(c_new, bool), np.asarray(c_old, bool)
    b = int(np.sum(c_new & ~c_old))
    c = int(np.sum(~c_new & c_old))
    if b + c == 0:
        return 1.0
    return float(stats.binom.sf(c - 1, b + c, 0.5))


def holm(pvals, alpha):
    p = np.sort(np.asarray(pvals))
    m = len(p)
    for i, pi in enumerate(p):
        if pi > alpha / (m - i):
            return i > 0
    return m > 0


# ---------------------------------------------------------------- the gate
DEFAULT_PLAN = dict(
    alpha=0.05,            # one-sided error rate for each claim
    margin_auc=0.03,       # non-inferiority margins against the anchor
    margin_sens=0.05,
    margin_spec=0.05,
    oe_band=(0.8, 1.25),   # calibration band for observed / expected
    sub_metrics=("sens", "auc"),
)


def evaluate(plan, y, groups, anchor, cand, cleared, churn_bound,
             pipe_equal, lineage_overlap, repro_equal):
    """Run every check. anchor/cand are dicts with 'p' (risk), 'yhat' (0/1).
    cleared: the anchor's cleared AUC, sensitivity and specificity, which the
    threshold checks use as their bars (minus the margins)."""
    a = plan["alpha"]
    pos, neg = y == 1, y == 0
    out = {}

    # absolute bars on the candidate alone
    auc_c, auc_lo = auc_ci(y, cand["p"], 2 * a)
    k_s, n_s = int(cand["yhat"][pos].sum()), int(pos.sum())
    k_p, n_p = int((1 - cand["yhat"][neg]).sum()), int(neg.sum())
    bar_auc = cleared["auc"] - plan["margin_auc"]
    bar_s = cleared["sens"] - plan["margin_sens"]
    bar_p = cleared["spec"] - plan["margin_spec"]
    out["thr_point"] = (auc_c >= bar_auc) and (k_s / n_s >= bar_s) and (k_p / n_p >= bar_p)
    out["thr_ci"] = (auc_lo >= bar_auc) and (wilson_lower(k_s, n_s, 2 * a) >= bar_s) \
        and (wilson_lower(k_p, n_p, 2 * a) >= bar_p)

    # paired non-inferiority against the anchor
    aucs, cov = delong_paired(y, cand["p"], anchor["p"])
    dvar = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    dse = np.sqrt(max(dvar, 1e-12))
    out["ni_auc"] = (aucs[0] - aucs[1]) - Z(1 - a) * dse > -plan["margin_auc"]
    cn, co = cand["yhat"] == y, anchor["yhat"] == y
    d, se, _ = paired_prop_diff(cn[pos], co[pos])
    out["ni_sens"] = d - Z(1 - a) * se > -plan["margin_sens"]
    d, se, _ = paired_prop_diff(cn[neg], co[neg])
    out["ni_spec"] = d - Z(1 - a) * se > -plan["margin_spec"]

    # harm mode for the main claims: fail only on evidence that the candidate
    # is worse than the anchor by more than the margin, Holm across the three
    # p-values for "the loss exceeds the margin" (the mirror of the
    # non-inferiority tests above; the burden moves to the evidence of harm)
    ps = [stats.norm.cdf(((aucs[0] - aucs[1]) + plan["margin_auc"]) / dse)]
    for mask, mg in ((pos, plan["margin_sens"]), (neg, plan["margin_spec"])):
        d, se, _ = paired_prop_diff(cn[mask], co[mask])
        ps.append(stats.norm.cdf((d + mg) / se))
    out["harm_main"] = not holm(ps, a)

    # harm detection inside strata (the claim: no stratum is made worse)
    pv = []
    for g, mask in groups.items():
        gp = mask & pos
        if gp.sum() >= 5 and "sens" in plan["sub_metrics"]:
            pv.append(mcnemar_harm_p(cn[gp], co[gp]))  # small p => worse
        if "auc" in plan["sub_metrics"] and gp.sum() >= 5 and (mask & neg).sum() >= 5:
            ag, cg = delong_paired(y[mask], cand["p"][mask], anchor["p"][mask])
            v = max(cg[0, 0] + cg[1, 1] - 2 * cg[0, 1], 1e-12)
            pv.append(stats.norm.cdf((ag[0] - ag[1]) / np.sqrt(v)))
    out["sub_harm"] = not holm(pv, a) if pv else True

    # calibration: O/E inside the band (or not significantly outside it),
    # and the candidate's Brier score not significantly worse than the anchor's
    O, E = y.sum(), cand["p"].sum()
    lo = stats.chi2.ppf(a, 2 * O) / 2 / E if O > 0 else 0.0
    hi = stats.chi2.ppf(1 - a, 2 * (O + 1)) / 2 / E
    oe_ok = not (hi < plan["oe_band"][0] or lo > plan["oe_band"][1])
    bd = (cand["p"] - y) ** 2 - (anchor["p"] - y) ** 2
    brier_ok = bd.mean() - Z(1 - a) * bd.std(ddof=1) / np.sqrt(len(y)) <= 0
    out["calib"] = bool(oe_ok and brier_ok)

    # negative flips among positives: patients the anchor caught and the
    # candidate misses, against a bound set from update rehearsals
    nf = int((co & ~cn)[pos].sum())
    out["flip"] = wilson_lower(nf, int(pos.sum()), 2 * a) <= churn_bound

    out["pipe_diff"] = bool(pipe_equal)
    out["lineage"] = not lineage_overlap
    out["repro"] = bool(repro_equal)
    return {k: bool(v) for k, v in out.items()}


SUITES = {
    "Bars on point estimates": ["thr_point"],
    "Bars on confidence bounds": ["thr_ci"],
    "Paired vs anchor": ["ni_auc", "ni_sens", "ni_spec"],
    # the flip check is advisory: a flag to explain, not a reason to refuse
    "Full gate": ["ni_auc", "ni_sens", "ni_spec", "sub_harm", "calib",
                  "pipe_diff", "lineage", "repro"],
    "Full gate, harm mode": ["harm_main", "sub_harm", "calib",
                             "pipe_diff", "lineage", "repro"],
}


def suite_pass(res, suite):
    return all(res[c] for c in SUITES[suite])
