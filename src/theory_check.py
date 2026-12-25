"""Monte Carlo check of the two power approximations in the paper.

Positives only (sensitivity claims). The anchor is right on each positive
with probability s. A benign retrain disagrees with the anchor on a fraction
d0 of positives, half each way. A planted regression adds negative flips
inside one stratum holding a share pi of the positives, lowering the
stratum's sensitivity by Delta and the overall sensitivity by pi*Delta.

Checks compared
  bar     pass if the candidate's point sensitivity >= s - margin
  agg     exact one-sided McNemar harm test on all positives, level alpha
  sub     exact one-sided McNemar harm test in each of m strata, Holm at alpha
Approximate detection probabilities (Propositions 1 and 2 in the draft):
  agg : Phi( pi*Delta / sqrt((d0 + pi*Delta)/n) - z_alpha )
  sub : Phi( Delta / sqrt((d0 + Delta)/(pi*n)) - z_{alpha/m} )   (lower bound
        for Holm, which is at least as powerful as Bonferroni)
"""
import json
import os

import numpy as np
from scipy import stats

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
rng = np.random.default_rng(7)
Phi, z = stats.norm.cdf, stats.norm.ppf


def sim(n, s, d0, pi, Delta, m=4, alpha=0.05, margin=0.05, R=3000):
    det = {"bar": 0, "agg": 0, "sub": 0}
    ng = int(round(pi * n))
    for _ in range(R):
        a = rng.random(n) < s
        c = a.copy()
        # benign disagreement, symmetric
        flip = rng.random(n) < d0 / 2 / max(s, 1e-9)
        c[a & flip] = False
        up = rng.random(n) < d0 / 2 / max(1 - s, 1e-9)
        c[~a & up] = True
        # planted loss inside the first ng cases (the stratum)
        extra = rng.random(n) < Delta / s
        sel = np.zeros(n, bool); sel[:ng] = True
        c[sel & a & extra] = False
        # bar on point estimate
        det["bar"] += c.mean() < s - margin
        # paired harm tests
        def p_harm(cc, aa):
            b, cn = int(np.sum(cc & ~aa)), int(np.sum(~cc & aa))
            return 1.0 if b + cn == 0 else stats.binom.sf(cn - 1, b + cn, 0.5)
        det["agg"] += p_harm(c, a) < alpha
        # strata: the planted one plus m-1 others of equal size from the rest
        rest = np.arange(ng, n)
        chunks = np.array_split(rest, m - 1)
        ps = [p_harm(c[:ng], a[:ng])] + [p_harm(c[k], a[k]) for k in chunks]
        ps = np.sort(ps)
        rej = False
        for i, p in enumerate(ps):
            if p <= alpha / (m - i):
                rej = True
            else:
                break
        det["sub"] += rej
    return {k: v / R for k, v in det.items()}


def approx(n, s, d0, pi, Delta, m=4, alpha=0.05, margin=0.05):
    agg = Phi(pi * Delta / np.sqrt((d0 + pi * Delta) / n) - z(1 - alpha)) if Delta > 0 else alpha
    sub = Phi(Delta / np.sqrt((d0 + Delta) / (pi * n)) - z(1 - alpha / m)) if Delta > 0 else alpha / m
    bar = Phi((s - margin - (s - pi * Delta)) / np.sqrt(s * (1 - s) / n))
    return {"bar": float(bar), "agg": float(agg), "sub": float(sub)}


if __name__ == "__main__":
    rows = []
    s, d0 = 0.9, 0.04
    for n in (70, 300):
        for pi in (0.15, 0.3, 0.6):
            for Delta in (0.0, 0.05, 0.1, 0.2, 0.3):
                e = sim(n, s, d0, pi, Delta)
                a = approx(n, s, d0, pi, Delta)
                rows.append(dict(n=n, pi=pi, Delta=Delta, sim=e, approx=a))
                print(n, pi, Delta, e, {k: round(v, 3) for k, v in a.items()}, flush=True)
    # positives needed for 80% detection
    need = []
    for pi in (0.1, 0.2, 0.3, 0.5, 1.0):
        for Delta in (0.1, 0.2):
            za, zb = z(0.95), z(0.8)
            n_agg = (za + zb) ** 2 * (d0 + pi * Delta) / (pi * Delta) ** 2
            n_sub = (z(1 - 0.05 / 4) + zb) ** 2 * (d0 + Delta) / (pi * Delta ** 2)
            need.append(dict(pi=pi, Delta=Delta, n_agg=n_agg, n_sub=n_sub,
                             ratio=n_agg / n_sub))
    with open(os.path.join(OUT, "theory_checks.json"), "w") as fh:
        json.dump(dict(power=rows, positives_needed=need), fh, indent=1)
    for r in need:
        print(r)
