"""Pins the "Within the ADHD group, and what the identity hides" section
(computed 2026-12-18) to results/within_group_check.json, and recomputes
what can be recomputed from results/cohort_fits.json and
results/boundary_check.json.  numpy + pytest only."""
import json
import pathlib

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results"
WG = json.loads((RES / "within_group_check.json").read_text())
ROWS = json.loads((RES / "cohort_fits.json").read_text())
BC = json.loads((RES / "boundary_check.json").read_text())
README = (ROOT / "README.md").read_text()
FLAT = " ".join(README.split())

col = lambda k: np.array([float(r[k]) for r in ROWS])
Y = col("adhd").astype(int)
MED = np.array([bool(r["medicated"]) for r in ROWS])
ACC, V, A, W, CV = (col(k) for k in ("accuracy", "v", "a", "w", "cv_rt"))


def neg(s):
    return s.replace("-", "\u2212")


def corr(x, z):
    return float(np.corrcoef(x, z)[0, 1])


def resid(x, c):
    return x - np.polyval(np.polyfit(c, x, 1), c)


def pcorr(x, z, c):
    return corr(resid(x, c), resid(z, c))


def cohens_d(x, g):
    x1, x0 = x[g == 1], x[g == 0]
    sp = np.sqrt(((x1.size - 1) * x1.var(ddof=1) + (x0.size - 1) * x0.var(ddof=1)) / (x1.size + x0.size - 2))
    return float((x1.mean() - x0.mean()) / sp)


def rci(d):
    return neg("%+.2f [%+.2f, %+.2f]" % (d["r"], *d["boot_ci95"]))


GROUPS = (("ADHD, all 35", "adhd"), ("ADHD, the 31 medicated", "adhd_medicated"),
          ("ADHD without the child at drift 0.13", "adhd_without_lowest_drift"), ("controls, 44", "control"))


def group_rows():
    out = []
    for lab, g in GROUPS:
        b = WG["within_group"][g]
        out.append("| %s | %d | %s | %s | %s | %s |" % (
            lab, b["n"], rci(b["corr_a_accuracy"]), rci(b["corr_a_cv_rt"]),
            rci(b["partial_a_cv_rt_given_accuracy"]), rci(b["partial_a_accuracy_given_cv_rt"])))
    return out


DIFFS = (("*a* ~ accuracy", "corr_a_accuracy"), ("*a* ~ variability", "corr_a_cv_rt"),
         ("partial, variability given accuracy", "partial_a_cv_rt_given_accuracy"),
         ("partial, accuracy given variability", "partial_a_accuracy_given_cv_rt"))


def diff_rows():
    d = WG["within_group"]["group_difference_adhd_minus_control"]
    return ["| %s | %s | %.2f |" % (lab, neg("%+.2f" % d[k]["observed"]), d[k]["p_permutation_two_sided"])
            for lab, k in DIFFS]


PARTIALS = (("reaction-time variability", "cv_rt"), ("mean reaction time", "mean_rt"),
            ("KS misfit of the child's fit", "ks_misfit"), ("usable trials", "n_trials"), ("non-decision time", "t0"))


def partial_rows():
    p = WG["identity_residual"]["partials_given_accuracy"]
    return ["| %s | %s |" % (lab, rci(p[k])) for lab, k in PARTIALS]


TABLE = ("accuracy alone", "accuracy + a", "accuracy + v", "accuracy + t0", "w alone", "v alone", "a alone",
         "a + RT variability", "RT variability alone", "t0 alone")
LABEL = {"accuracy alone": "accuracy alone", "accuracy + a": "accuracy + boundary *a*",
         "accuracy + v": "accuracy + drift *v*", "accuracy + t0": "accuracy + non-decision *t₀*",
         "w alone": "*w* = *v*·*a* alone", "v alone": "drift *v* alone", "a alone": "boundary *a* alone",
         "a + RT variability": "boundary *a* + RT variability", "RT variability alone": "RT variability alone",
         "t0 alone": "non-decision *t₀* alone"}


def table_rows():
    s = WG["plus_one_table_intervals"]["sets"]
    out = []
    for k in TABLE:
        r = s[k]
        if k == "accuracy alone":
            out.append("| %s | %.3f | %.2f – %.2f | — | — | — |" % (LABEL[k], r["loo_auc"], *r["ci95"]))
        else:
            out.append("| %s | %.3f | %.2f – %.2f | %s | %s | %.0f %% |" % (
                LABEL[k], r["loo_auc"], *r["ci95"], neg("%+.3f" % r["accuracy_minus_this"]),
                neg("%+.3f – %+.3f" % tuple(r["diff_ci95"])), 100 * r["share_this_beats_accuracy"]))
    return out


def test_within_group_correlations_recomputed():
    wg = WG["within_group"]
    low = int(np.flatnonzero((Y == 1) & (V == V[Y == 1].min()))[0])
    assert ROWS[low]["subject"] == wg["lowest_drift_child"]["subject"] == "sub-01"
    assert round(wg["lowest_drift_child"]["v"], 2) == 0.13
    sel = {"adhd": Y == 1, "control": Y == 0, "adhd_medicated": (Y == 1) & MED,
           "adhd_without_lowest_drift": (Y == 1) & (np.arange(Y.size) != low)}
    for g, m in sel.items():
        b = wg[g]
        assert b["n"] == int(m.sum())
        assert abs(b["corr_a_accuracy"]["r"] - corr(A[m], ACC[m])) < 1e-9
        assert abs(b["corr_a_cv_rt"]["r"] - corr(A[m], CV[m])) < 1e-9
        assert abs(b["partial_a_cv_rt_given_accuracy"]["r"] - pcorr(A[m], CV[m], ACC[m])) < 1e-9
        assert abs(b["partial_a_accuracy_given_cv_rt"]["r"] - pcorr(A[m], ACC[m], CV[m])) < 1e-9
        assert abs(b["sd_accuracy"] - ACC[m].std(ddof=1)) < 1e-9
        for k in ("corr_a_accuracy", "corr_a_cv_rt", "partial_a_cv_rt_given_accuracy", "partial_a_accuracy_given_cv_rt"):
            lo, hi = b[k]["boot_ci95"]
            assert lo <= b[k]["r"] <= hi
        n = b["n"]
        for k, z in (("corr_a_accuracy", ACC), ("corr_a_cv_rt", CV)):
            loo = [corr(np.delete(A[m], i), np.delete(z[m], i)) for i in range(n)]
            assert abs(b[k]["loo_range"][0] - min(loo)) < 1e-9 and abs(b[k]["loo_range"][1] - max(loo)) < 1e-9
    assert sel["adhd"].sum() == 35 and sel["control"].sum() == 44 and sel["adhd_medicated"].sum() == 31
    # the page's 10-30 numbers are the same correlations
    assert abs(wg["adhd"]["corr_a_accuracy"]["r"] - BC["boundary"]["within_group"]["adhd"]["corr_a_accuracy"]) < 1e-12
    assert abs(wg["control"]["corr_a_cv_rt"]["r"] - BC["boundary"]["within_group"]["control"]["corr_a_cv_rt"]) < 1e-12
    # the group differences are differences of those correlations
    d = wg["group_difference_adhd_minus_control"]
    assert abs(d["corr_a_accuracy"]["observed"] - (wg["adhd"]["corr_a_accuracy"]["r"] - wg["control"]["corr_a_accuracy"]["r"])) < 1e-9
    assert abs(d["partial_a_cv_rt_given_accuracy"]["observed"]
               - (wg["adhd"]["partial_a_cv_rt_given_accuracy"]["r"] - wg["control"]["partial_a_cv_rt_given_accuracy"]["r"])) < 1e-9
    assert all(v["p_permutation_two_sided"] > 0.05 for v in d.values())


def test_readings_within_adhd():
    wg = WG["within_group"]
    # raw order reverses on all 35 and ties without one child
    assert wg["adhd"]["corr_a_accuracy"]["r"] < abs(wg["adhd"]["corr_a_cv_rt"]["r"])
    assert round(wg["adhd_without_lowest_drift"]["corr_a_accuracy"]["r"], 2) == 0.66
    assert round(abs(wg["adhd_without_lowest_drift"]["corr_a_cv_rt"]["r"]), 2) == 0.63
    # the partial with variability is clear of zero in every ADHD subset and not in the controls
    for g in ("adhd", "adhd_medicated", "adhd_without_lowest_drift"):
        assert wg[g]["partial_a_cv_rt_given_accuracy"]["boot_ci95"][1] < 0
    lo, hi = wg["control"]["partial_a_cv_rt_given_accuracy"]["boot_ci95"]
    assert lo < 0 < hi and round(wg["control"]["partial_a_cv_rt_given_accuracy"]["r"], 2) == -0.04
    # the partial with accuracy does not clear zero on all 35 but does without the one child
    assert wg["adhd"]["partial_a_accuracy_given_cv_rt"]["boot_ci95"][0] < 0
    assert wg["adhd_without_lowest_drift"]["partial_a_accuracy_given_cv_rt"]["boot_ci95"][0] > 0
    # accuracy is not more compressed in the ADHD group
    assert wg["adhd"]["sd_accuracy"] > wg["control"]["sd_accuracy"]


def test_identity_stretch_recomputed():
    idn = WG["identity_residual"]
    sig = lambda x: 1 / (1 + np.exp(-x))
    dev = sig(W) - ACC
    la = np.log(ACC / (1 - ACC))
    s, c = np.polyfit(la, W, 1)
    assert abs(idn["slope_w_on_logit_accuracy"]["slope"] - s) < 1e-9
    assert abs(idn["slope_w_on_logit_accuracy"]["intercept"] - c) < 1e-9
    assert round(s, 2) == 1.94 and round(c, 2) == -1.22
    lo, hi = idn["slope_w_on_logit_accuracy"]["boot_ci95_slope"]
    assert lo <= s <= hi and lo > 1.5
    s2, c2 = np.polyfit(ACC, sig(W), 1)
    assert abs(idn["slope_sigmoid_w_on_accuracy"]["slope"] - s2) < 1e-9
    assert round(s2, 2) == 1.55 and round(c2 / (1 - s2), 2) == 0.82      # crossing point
    assert abs(idn["sd"] - dev.std(ddof=1)) < 1e-12 and round(idn["sd"], 3) == 0.064
    assert round(abs(idn["mean"]), 4) == 0.0002
    t1, t2 = np.percentile(ACC, 33), np.percentile(ACC, 67)
    terc = [dev[ACC < t1].mean(), dev[(ACC >= t1) & (ACC < t2)].mean(), dev[ACC >= t2].mean()]
    assert [round(t, 3) for t in terc] == [-0.081, 0.028, 0.053]
    med = np.median(ACC)
    assert (dev[ACC > med] > 0).all() and (ACC > med).sum() == 39
    assert int((dev[ACC <= med] > 0).sum()) == 9 and (ACC <= med).sum() == 40
    assert int((dev > 0.05).sum()) == 22 and int((dev < -0.05).sum()) == 21
    assert abs(idn["cohens_d_adhd_vs_control"] - cohens_d(dev, Y)) < 1e-9 and round(idn["cohens_d_adhd_vs_control"], 2) == -0.58
    assert abs(idn["group_means"]["adhd"] - dev[Y == 1].mean()) < 1e-12
    assert [round(idn["group_means"][g], 3) for g in ("adhd", "control")] == [-0.020, 0.016]
    assert abs(idn["cohens_d_given_accuracy"] - cohens_d(resid(dev, ACC), Y)) < 1e-9
    assert round(idn["cohens_d_given_accuracy"], 2) == 0.19
    for k, z in (("cv_rt", CV), ("ks_misfit", None)):
        if z is not None:
            assert abs(idn["partials_given_accuracy"][k]["r"] - pcorr(dev, z, ACC)) < 1e-9
    assert idn["partials_given_accuracy"]["cv_rt"]["boot_ci95"][1] < 0
    assert idn["partials_given_accuracy"]["ks_misfit"]["boot_ci95"][0] < 0 < idn["partials_given_accuracy"]["ks_misfit"]["boot_ci95"][1]
    assert idn["loo_auc_accuracy_plus_dev"] < BC["boundary"]["loo_auc_accuracy_plus_one"]["accuracy alone"]["loo_auc"]
    assert round(idn["loo_auc_dev_alone"], 2) == 0.62 and round(idn["loo_auc_accuracy_plus_dev"], 3) == 0.719
    # the 10-30 identity numbers are the same deviation
    assert abs(BC["identity"]["sigmoid_w_minus_accuracy"]["sd"] - idn["sd"]) < 1e-12


def test_plus_one_table_intervals():
    s = WG["plus_one_table_intervals"]["sets"]
    old = BC["boundary"]["loo_auc_accuracy_plus_one"]
    assert set(s) == set(old) and WG["plus_one_table_intervals"]["n_boot"] == 5000
    ref = s["accuracy alone"]["loo_auc"]
    for k, r in s.items():
        assert abs(r["loo_auc"] - old[k]["loo_auc"]) < 1e-9          # same pipeline, same numbers
        assert r["ci95"][0] <= r["loo_auc"] <= r["ci95"][1]
        assert abs(r["accuracy_minus_this"] - (ref - r["loo_auc"])) < 1e-12
        assert r["diff_ci95"][0] <= r["accuracy_minus_this"] <= r["diff_ci95"][1]
        assert r["ci95"][1] - r["ci95"][0] > 0.19                       # two tenths wide, all of them
    # the differences are not
    assert s["accuracy + a"]["diff_ci95"][1] - s["accuracy + a"]["diff_ci95"][0] < 0.07
    assert round(s["accuracy + a"]["share_this_beats_accuracy"], 2) == 0.47
    assert s["accuracy + v"]["diff_ci95"][0] >= 0 and s["accuracy + v"]["share_this_beats_accuracy"] < 0.01
    assert s["v alone"]["diff_ci95"][0] > 0 and s["t0 alone"]["diff_ci95"][0] > 0
    for k in ("a alone", "w alone", "RT variability alone", "a + RT variability", "accuracy + t0"):
        assert s[k]["diff_ci95"][0] < 0 < s[k]["diff_ci95"][1]
    # same bootstrap convention as confounds_check: the accuracy-alone interval agrees to the third decimal
    cc = json.loads((RES / "confounds_check.json").read_text())["loo_auc"]["sets"]["accuracy alone"]["ci95"]
    assert abs(cc[0] - s["accuracy alone"]["ci95"][0]) < 0.005 and abs(cc[1] - s["accuracy alone"]["ci95"][1]) < 0.005


def test_readme_tables():
    for row in group_rows() + diff_rows() + partial_rows() + table_rows():
        assert " ".join(row.split()) in FLAT, row


if __name__ == "__main__":
    for r in group_rows() + [""] + diff_rows() + [""] + partial_rows() + [""] + table_rows():
        print(r)
    s = WG["plus_one_table_intervals"]["sets"]
    print("share accuracy+v beats accuracy: %.4f" % s["accuracy + v"]["share_this_beats_accuracy"])
    idn = WG["identity_residual"]
    print("slope CI", idn["slope_w_on_logit_accuracy"]["boot_ci95_slope"], "d|acc,cv", idn["cohens_d_given_accuracy_and_cv_rt"])
    print("p_mw group", idn["p_mannwhitney_group"])
    for lab, c in idn["correlates"].items():
        print("   dev ~ %-9s r %+.2f [%+.2f, %+.2f]" % (lab, c["r"], *c["boot_ci95"]))


def test_readme_prose():
    wg = WG["within_group"]
    idn = WG["identity_residual"]
    s = WG["plus_one_table_intervals"]["sets"]
    d = wg["group_difference_adhd_minus_control"]
    a35 = wg["adhd"]
    anchors = [
        "On all 35 the raw order does reverse (%s against %s)" % (
            "%.2f" % a35["corr_a_accuracy"]["r"], neg("%.2f" % a35["corr_a_cv_rt"]["r"])),
        "the accuracy correlation runs %.2f to %.2f" % tuple(a35["corr_a_accuracy"]["loo_range"]),
        "the child with drift 0.13 (sub-01: accuracy %.2f" % wg["lowest_drift_child"]["accuracy"],
        "level, **%.2f against %s**" % (wg["adhd_without_lowest_drift"]["corr_a_accuracy"]["r"],
                                        neg("%.2f" % wg["adhd_without_lowest_drift"]["corr_a_cv_rt"]["r"])),
        "The 31 medicated read %.2f against %s" % (wg["adhd_medicated"]["corr_a_accuracy"]["r"],
                                                   neg("%.2f" % wg["adhd_medicated"]["corr_a_cv_rt"]["r"])),
        "tracks variability at **%s** on all 35, %s on the medicated and %s without the one child" % (
            rci(a35["partial_a_cv_rt_given_accuracy"]), neg("%.2f" % wg["adhd_medicated"]["partial_a_cv_rt_given_accuracy"]["r"]),
            rci(wg["adhd_without_lowest_drift"]["partial_a_cv_rt_given_accuracy"])),
        "where the controls read **%s**" % rci(wg["control"]["partial_a_cv_rt_given_accuracy"]),
        "(partial with accuracy %s)" % rci(wg["control"]["partial_a_accuracy_given_cv_rt"]),
        "the data answer at *p* = %.2f" % d["partial_a_cv_rt_given_accuracy"]["p_permutation_two_sided"],
        "(sd %.3f against %.3f)" % (a35["sd_accuracy"], wg["control"]["sd_accuracy"]),
        "**w = %.2f · logit(accuracy) %s %.2f**" % (idn["slope_w_on_logit_accuracy"]["slope"], "\u2212",
                                                   abs(idn["slope_w_on_logit_accuracy"]["intercept"])),
        "(slope bootstrap %.2f to %.2f)" % tuple(idn["slope_w_on_logit_accuracy"]["boot_ci95_slope"]),
        "has slope %.2f, crossing the identity at accuracy 0.82" % idn["slope_sigmoid_w_on_accuracy"]["slope"],
        "(39 of 39 above the median)", "only 9 of the 40 at or below the median",
        "mean deviation is \u22120.081 / +0.028 / +0.053", "22 children are more than 0.05 above, 21 more than 0.05 below",
        "correlates %s with variability and %s with the trial count" % (
            neg("%+.2f" % idn["correlates"]["cv_rt"]["r"]), neg("%+.2f" % idn["correlates"]["n_trials"]["r"])),
        "(it correlates %s with accuracy itself)" % neg("%+.2f" % idn["correlates"]["accuracy"]["r"]),
        "(%s, interval touching zero)" % neg("%+.2f" % idn["partials_given_accuracy"]["ks_misfit"]["r"]),
        "(%s against %s, *d* = %s, *p* = %.3f)" % (neg("%.3f" % idn["group_means"]["adhd"]), neg("%+.3f" % idn["group_means"]["control"]),
                                                   neg("%.2f" % idn["cohens_d_adhd_vs_control"]), idn["p_mannwhitney_group"]),
        "holding accuracy *d* = %s" % neg("%+.2f" % idn["cohens_d_given_accuracy"]),
        "scores LOO AUC %.2f, and accuracy + deviation %.3f, below accuracy alone (%.3f)" % (
            idn["loo_auc_dev_alone"], idn["loo_auc_accuracy_plus_dev"], s["accuracy alone"]["loo_auc"]),
        "the boundary helps in %.0f %% of resamples" % (100 * s["accuracy + a"]["share_this_beats_accuracy"]),
        "ahead or level in 4 %03d of 5 000 resamples" % (round(5000 * (1 - s["accuracy + v"]["share_this_beats_accuracy"])) - 4000),
        "behind accuracy in %.0f %% of resamples" % (100 * (1 - s["v alone"]["share_this_beats_accuracy"])),
        "(%s to %s)" % (neg("%+.3f" % s["v alone"]["diff_ci95"][0]), neg("%+.3f" % s["v alone"]["diff_ci95"][1])),
        "(behind by %.2f [%.2f, %.2f])" % (s["t0 alone"]["accuracy_minus_this"], *s["t0 alone"]["diff_ci95"]),
        "*w* runs at %.2f times logit(accuracy)" % idn["slope_w_on_logit_accuracy"]["slope"],
        "without the child at drift 0.13 it is 0.66 against \u22120.63",
    ]
    for a in anchors:
        assert " ".join(a.split()) in FLAT, a
    assert abs(s["accuracy + a"]["diff_ci95"][0] + 0.032) < 5e-4 and abs(s["accuracy + a"]["diff_ci95"][1] - 0.032) < 5e-4
    assert round(5000 * s["accuracy + v"]["share_this_beats_accuracy"]) == 10
