"""Learn then Test (Angelopoulos et al., 2021): which EV thresholds certify a bound on the wrong-answer rate, with a confidence level.

Same use as in Nadir's fine-matching abstention work (abstention/ltt.py): reporting, not the decision. On a calibration set of photos, for
each threshold lambda (from careful = high EV to liberal = low EV) count n answered and k wrong (beyond 8 sigma). H0 is "the risk
P(wrong | answered) is above alpha"; its p-value is the exact binomial tail P(Bin(n, alpha) <= k). Fixed-sequence testing walks from the
careful end and certifies thresholds while p <= delta, stopping at the first that fails. So the lowest certified lambda is the most liberal
threshold whose wrong-answer rate is at most alpha with probability at least 1 - delta, if the calibration and test photos are exchangeable.
That assumption is the catch: it says nothing about another altitude range, another map or another region, so the report also applies each
certified lambda to the held-out runs and shows what happened there.

A threshold with no answers has p = 1 (nothing to certify), and with no wrong answers it takes n >= log(delta) / log(1 - alpha) answers
(45 at alpha 0.05, delta 0.1) for p to reach delta. Nadir's version starts the sequence at the most careful threshold, so if that one answers
nothing it stops there and certifies nothing; here the sequence starts at the first threshold with n >= that bound, a choice that uses
only counts of answered photos, not which are wrong. Pure python, no scipy.
"""
import math


def binom_cdf(k, n, p):
    """P(Bin(n, p) <= k)."""
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    if k < 0:
        return 0.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    lp, lq = math.log(p), math.log1p(-p)
    terms = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq for i in range(k + 1)]
    m = max(terms)
    return min(1.0, math.exp(m) * sum(math.exp(t - m) for t in terms))


def cp_upper(k, n, delta):
    """One-sided Clopper-Pearson upper bound on the risk at level 1 - delta: the p at which P(Bin(n, p) <= k) falls to delta."""
    if n == 0 or k >= n:
        return 1.0
    lo, hi = k / n, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if binom_cdf(k, n, mid) > delta else (lo, mid)
    return hi


def certify(lams, n_ans, k_wrong, alpha, delta):
    """lams sorted from careful to liberal, with the answered / wrong counts at each. -> (certified lambdas, table rows)."""
    out, table, going = [], [], True
    for lam, n, k in zip(lams, n_ans, k_wrong):
        p = 1.0 if n == 0 else binom_cdf(k, n, alpha)
        ok = going and p <= delta
        going = ok
        if ok:
            out.append(lam)
        table.append(dict(lam=float(lam), n=int(n), k=int(k), risk=(k / n if n else float("nan")), p=p, certified=ok, cp_upper=cp_upper(k, n, delta)))
    return out, table


def ltt_from_frames(frames, alphas=(0.05, 0.10, 0.15), delta=0.10):
    """frames: [(best EV, wrong if answered)] of the calibration photos. A photo is answered at lambda if its best EV is above lambda.
    -> {alpha: dict(lam: lowest certified lambda or None, n, k, cp_upper)}."""
    ev = sorted({e for e, _ in frames}, reverse=True)
    n_ans = [sum(e > lam for e, _ in frames) for lam in ev]
    k_wrong = [sum(e > lam and w for e, w in frames) for lam in ev]
    res = {}
    for a in alphas:
        # the sequence starts at the first threshold that answers enough photos for a certificate to be possible at all (n >= n_min with
        # no wrong answer). That choice reads only how many photos are answered, never which are wrong, so it does not spend the guarantee.
        n_min = math.ceil(math.log(delta) / math.log(1.0 - a))
        keep = [i for i, n in enumerate(n_ans) if n >= n_min]
        cert, table = certify([ev[i] for i in keep], [n_ans[i] for i in keep], [k_wrong[i] for i in keep], a, delta)
        if cert:
            row = next(r for r in table if r["lam"] == cert[-1])
            res[a] = dict(lam=cert[-1], n=row["n"], k=row["k"], cp_upper=row["cp_upper"])
        else:
            res[a] = dict(lam=None, n=0, k=0, cp_upper=None)
    return res
