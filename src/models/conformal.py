"""Split-conformal prediction sets and selective classification (clinical triage).

Two different statistical objects live in this module and must not be confused:

1. CONFORMAL PREDICTION SETS (``calibrate`` / ``predict_sets`` and the Mondrian
   variants).  Given softmax probabilities on a held-out *calibration* set, a score
   threshold qhat is chosen so that, for exchangeable test cases,

       P( true label in C(X) ) >= 1 - alpha          (marginal coverage).

   This is a statement about SET COVERAGE.  It is *not* a bound on the error rate
   among the cases whose set happens to be a singleton.

2. SELECTIVE RISK CONTROL (``sgr_threshold``).  Given a scalar confidence score,
   a confidence threshold is chosen on calibration data so that, with probability
   >= 1 - delta over the calibration draw,

       P( top-1 wrong | case is auto-classified ) <= r_star   (selective risk).

   This is the quantity a "auto-classify vs defer" triage rule actually needs.
   Implementation: Selection with Guaranteed Risk (Geifman & El-Yaniv, NeurIPS 2017).

Numerical note (revision): cumulative APS scores are computed in float64 on
row-renormalised probabilities and the cumulative mass of the complete label set is
set to exactly 1.  In the first release the cumulative sums were taken in float32, so
the mass of the full set came out as 0.9999999, 1.0 or 1.0000001 depending on rounding;
whenever qhat fell at ~1 (as it does at the 90% target for these models) set
membership of the last-ranked class was decided by that rounding noise.
"""
import numpy as np
from scipy.stats import beta as _beta


# --------------------------------------------------------------------------- #
#  APS scores (numerically exact)                                              #
# --------------------------------------------------------------------------- #
def _prep(probs):
    """float64 probabilities, rows renormalised to sum to 1."""
    p = np.asarray(probs, dtype=np.float64)
    p = np.clip(p, 0.0, None)
    return p / p.sum(axis=1, keepdims=True)


def _sorted_cum(probs):
    """Descending-probability order and cumulative mass; the mass of the complete
    label set is exactly 1 and no partial sum can exceed 1."""
    p = _prep(probs)
    order = np.argsort(-p, axis=1, kind="stable")
    cum = np.cumsum(np.take_along_axis(p, order, axis=1), axis=1)
    cum = np.minimum(cum, 1.0)
    cum[:, -1] = 1.0
    return order, cum


def _aps_class_scores(probs):
    """APS score of EVERY class: scores[i, j] = cumulative mass up to and including
    class j in descending-probability order (the level at which j enters the set)."""
    order, cum = _sorted_cum(probs)
    scores = np.empty_like(cum)
    np.put_along_axis(scores, order, cum, axis=1)
    return scores


def _aps_scores(probs, labels):
    """APS calibration score of the true class of each calibration point."""
    labels = np.asarray(labels)
    return _aps_class_scores(probs)[np.arange(len(labels)), labels]


def _conformal_quantile(scores, alpha, full=1.0):
    """ceil((n+1)(1-alpha))-th smallest score.  If that order statistic does not
    exist (n too small for the requested level) return `full`, i.e. the trivial set."""
    scores = np.sort(np.asarray(scores, dtype=np.float64))
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha) - 1e-12))
    if n == 0 or k > n:
        return float(full)
    return float(scores[max(k, 1) - 1])


# --------------------------------------------------------------------------- #
#  Marginal split conformal                                                    #
# --------------------------------------------------------------------------- #
def calibrate(probs_cal, y_cal, alpha=0.10, method="aps"):
    """Return the conformal threshold qhat."""
    y_cal = np.asarray(y_cal)
    if method == "lac":
        p = _prep(probs_cal)
        scores = 1.0 - p[np.arange(len(y_cal)), y_cal]
    elif method == "aps":
        scores = _aps_scores(probs_cal, y_cal)
    else:
        raise ValueError(method)
    return _conformal_quantile(scores, alpha, full=1.0)


def predict_sets(probs_test, qhat, method="aps"):
    """Boolean inclusion matrix (n_test, n_class).  The top-1 class is always
    included (this can only enlarge a set, so coverage is preserved)."""
    p = _prep(probs_test)
    if method == "lac":
        sets = (1.0 - p) <= qhat
    else:
        sets = _aps_class_scores(p) <= qhat
    sets[np.arange(len(p)), p.argmax(axis=1)] = True
    return sets


def evaluate(sets, probs_test, y_test):
    """Coverage, mean set size and singleton ('auto-classify') statistics."""
    y_test = np.asarray(y_test)
    n = len(y_test)
    covered = sets[np.arange(n), y_test]
    set_size = sets.sum(axis=1)
    singleton = set_size == 1
    top1 = np.asarray(probs_test).argmax(axis=1)
    n_single = int(singleton.sum())
    n_single_ok = int((top1[singleton] == y_test[singleton]).sum())
    return {
        "n": int(n),
        "coverage": float(covered.mean()),
        "n_covered": int(covered.sum()),
        "mean_set_size": float(set_size.mean()),
        "auto_classify_rate": float(singleton.mean()),
        "n_auto": n_single,
        "n_auto_correct": n_single_ok,
        "auto_classify_accuracy": float(n_single_ok / n_single) if n_single else float("nan"),
        "defer_rate": float((~singleton).mean()),
    }


# --------------------------------------------------------------------------- #
#  Class-conditional (Mondrian) conformal                                      #
# --------------------------------------------------------------------------- #
def calibrate_mondrian(probs_cal, y_cal, alpha=0.10, n_class=4):
    """One threshold per TRUE class, so that P(Y in C(X) | Y = k) >= 1 - alpha.

    A class whose calibration sample is too small for the requested level gets the
    trivial threshold 1 (the class is then always included), which keeps the
    guarantee instead of silently borrowing the marginal threshold."""
    y_cal = np.asarray(y_cal)
    true_scores = _aps_scores(probs_cal, y_cal)
    return np.array([_conformal_quantile(true_scores[y_cal == k], alpha, full=1.0)
                     for k in range(n_class)])


def predict_sets_mondrian(probs_test, qhats):
    """Class j is included iff its APS score <= qhat_j; top-1 always included."""
    p = _prep(probs_test)
    sets = _aps_class_scores(p) <= np.asarray(qhats, dtype=np.float64)[None, :]
    sets[np.arange(len(p)), p.argmax(axis=1)] = True
    return sets


def per_class_coverage(sets, y_test, n_class=4, counts=False):
    """Coverage within each true class -> array (n_class,).  With counts=True also
    returns (n_covered, n) per class."""
    y_test = np.asarray(y_test)
    cov = np.full(n_class, np.nan)
    k_cov = np.zeros(n_class, dtype=int)
    n_k = np.zeros(n_class, dtype=int)
    for k in range(n_class):
        m = y_test == k
        n_k[k] = int(m.sum())
        if n_k[k]:
            k_cov[k] = int(sets[np.where(m)[0], k].sum())
            cov[k] = k_cov[k] / n_k[k]
    return (cov, k_cov, n_k) if counts else cov


def accuracy_coverage_curve(probs_cal, y_cal, probs_test, y_test,
                            alphas=None, method="aps"):
    """Sweep alpha -> one row of conformal statistics per alpha.

    NOTE: the singleton accuracies in these rows are *descriptive*.  Picking the
    alpha whose test-set singleton accuracy exceeds some target is a post hoc,
    label-informed choice and carries no guarantee (see ``sgr_threshold``)."""
    if alphas is None:
        alphas = np.linspace(0.01, 0.30, 15)
    rows = []
    for a in alphas:
        qhat = calibrate(probs_cal, y_cal, alpha=a, method=method)
        sets = predict_sets(probs_test, qhat, method=method)
        m = evaluate(sets, probs_test, y_test)
        m["alpha"] = float(a)
        m["qhat"] = qhat
        rows.append(m)
    return rows


# --------------------------------------------------------------------------- #
#  Selective risk control (SGR, Geifman & El-Yaniv 2017)                       #
# --------------------------------------------------------------------------- #
def binom_upper(k_err, n, delta):
    """Exact (Clopper-Pearson) one-sided upper confidence bound on a binomial
    proportion: the largest risk b compatible with observing <= k_err errors in n
    trials at level delta.  Equals the 'binomial tail inversion' B*(r_hat, delta, n)."""
    if n == 0:
        return 1.0
    if k_err >= n:
        return 1.0
    return float(_beta.ppf(1.0 - delta, k_err + 1, n - k_err))


def sgr_threshold(conf_cal, correct_cal, r_star, delta=0.10):
    """Selection with Guaranteed Risk.

    conf_cal    confidence score of each calibration case (higher = more confident)
    correct_cal 1 if the top-1 prediction is correct, else 0
    r_star      target selective error rate
    delta       confidence parameter

    A binary search over the m sorted calibration confidences visits
    k = ceil(log2 m) candidate thresholds; each gets an exact binomial upper bound
    at level delta/k, so all k bounds hold simultaneously with probability
    >= 1 - delta.  We return the most inclusive visited threshold whose bound is
    <= r_star.  If none qualifies, theta = +inf (nothing is auto-classified).

    Returns dict(theta, bound, n_sel, n_err, coverage, path).
    """
    conf = np.asarray(conf_cal, dtype=np.float64)
    correct = np.asarray(correct_cal).astype(bool)
    m = len(conf)
    order = np.argsort(conf, kind="stable")           # ascending confidence
    conf_s, corr_s = conf[order], correct[order]
    k = int(np.ceil(np.log2(m)))
    z_min, z_max = 0, m - 1
    path, best = [], None
    for _ in range(k):
        z = int(np.ceil((z_min + z_max) / 2.0))
        theta = conf_s[z]
        sel = conf >= theta
        n_sel = int(sel.sum())
        n_err = int((~correct[sel]).sum())
        bound = binom_upper(n_err, n_sel, delta / k)
        ok = bound <= r_star
        path.append({"theta": float(theta), "n_sel": n_sel, "n_err": n_err,
                     "bound": bound, "ok": bool(ok)})
        if ok:
            if best is None or n_sel > best["n_sel"]:
                best = path[-1]
            z_max = z                                  # try a lower threshold
        else:
            z_min = z                                  # need to be stricter
    if best is None:
        return {"theta": float("inf"), "bound": float("nan"), "n_sel": 0, "n_err": 0,
                "coverage": 0.0, "certified": False, "k_tests": k, "path": path}
    return {"theta": best["theta"], "bound": best["bound"], "n_sel": best["n_sel"],
            "n_err": best["n_err"], "coverage": best["n_sel"] / m, "certified": True,
            "k_tests": k, "path": path}


def selective_eval(conf, correct, theta):
    """Apply a confidence threshold to new cases -> counts and rates."""
    conf = np.asarray(conf, dtype=np.float64)
    correct = np.asarray(correct).astype(bool)
    sel = conf >= theta
    n_sel = int(sel.sum())
    n_ok = int(correct[sel].sum())
    return {"n": int(len(conf)), "n_auto": n_sel, "n_auto_correct": n_ok,
            "auto_rate": n_sel / len(conf) if len(conf) else float("nan"),
            "auto_accuracy": n_ok / n_sel if n_sel else float("nan")}
