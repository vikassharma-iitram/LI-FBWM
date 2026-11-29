"""
consistency.py  -  consistency check of a fuzzy pairwise comparison system (FPCS).

Input-based consistency ratio CR^I of Guo and Qi (2021), as defined in the paper:

    CR_j^I = | R(a_bj * a_jw) - R(a_bw) | / | R(a_bw * a_bw) - R(a_bw) |,     CR^I = max_j CR_j^I,

where R is the GMIR, * is the multiplication of positive TFNs, (l1, m1, u1) * (l2, m2, u2)
= (l1 l2, m1 m2, u1 u2), and CR^I = 0 if a_bw = (1, 1, 1).

The FPCS is acceptable if CR^I does not exceed the threshold given in the paper
(Liang et al. 2020; Guo and Qi 2021). The table is given for the linguistic scale of the paper,
for R(a_bw) = 3, ..., 9 and n = 3, ..., 9. An FPCS with a_bw = 1 or 2 is regarded as acceptable.
In all other cases (own TFNs, n > 9) the program reports CR^I but cannot decide.

The check depends only on the input, so it is the same for LI-FBWM and for alpha-FBWM based on SOCP (without a partition).
Further consistency ratios can be added to this file as new functions.

MIT License. Copyright (c) 2026 Vikas V. Sharma and Mohit Kumar.
"""

# Thresholds (as given in the paper, from Liang et al. 2020). Rows: R(a_bw) = 3, ..., 9; columns: n = 3, ..., 9.
THRESHOLDS = {3: [0.1667, 0.1667, 0.1667, 0.1667, 0.1667, 0.1667, 0.1667],
              4: [0.1121, 0.1529, 0.1898, 0.2206, 0.2527, 0.2577, 0.2683],
              5: [0.1354, 0.1994, 0.2306, 0.2546, 0.2716, 0.2844, 0.2960],
              6: [0.1330, 0.1990, 0.2643, 0.3044, 0.3144, 0.3221, 0.3262],
              7: [0.1294, 0.2457, 0.2819, 0.3029, 0.3144, 0.3251, 0.3403],
              8: [0.1309, 0.2521, 0.2958, 0.3154, 0.3408, 0.3620, 0.3657],
              9: [0.1359, 0.2681, 0.3062, 0.3337, 0.3517, 0.3620, 0.3662]}


def gmir(t):
    """R(l, m, u) = (l + 4m + u) / 6."""
    return (t[0] + 4.0 * t[1] + t[2]) / 6.0


def tfn_product(a, b):
    """Product of two positive TFNs."""
    return (a[0] * b[0], a[1] * b[1], a[2] * b[2])


def input_based_cr(AB, AW, best, worst):
    """Returns (CR^I, list of the local ratios CR_j^I)."""
    a_bw = AB[worst]
    n = len(AB)
    if tuple(a_bw) == (1, 1, 1):
        return 0.0, [0.0] * n
    den = abs(gmir(tfn_product(a_bw, a_bw)) - gmir(a_bw))
    local = [abs(gmir(tfn_product(AB[j], AW[j])) - gmir(a_bw)) / den for j in range(n)]
    return max(local), local


def check_consistency(AB, AW, best, worst, paper_scale=True):
    """
    Consistency check of the FPCS.
    paper_scale : True if all comparison values are taken from the linguistic scale of the paper.
    Returns a dictionary with CR^I, the local ratios, the threshold (or None) and a verdict:
    "ACCEPTABLE", "NOT ACCEPTABLE" or "NO THRESHOLD AVAILABLE".
    """
    n = len(AB)
    cr, local = input_based_cr(AB, AW, best, worst)
    r_bw = gmir(AB[worst])
    threshold, verdict, note = None, None, ""
    if paper_scale and r_bw < 3:
        verdict = "ACCEPTABLE"
        note = "a_bw is 1 or 2: regarded as acceptable (no threshold is needed)"
    elif paper_scale and 3 <= n <= 9 and abs(r_bw - round(r_bw)) < 1e-12 and 3 <= round(r_bw) <= 9:
        threshold = THRESHOLDS[int(round(r_bw))][n - 3]
        verdict = "ACCEPTABLE" if cr <= threshold else "NOT ACCEPTABLE"
        note = f"threshold for n = {n} and R(a_bw) = {int(round(r_bw))}"
    else:
        verdict = "NO THRESHOLD AVAILABLE"
        note = ("thresholds are tabulated only for the scale of the paper and n = 3, ..., 9; "
                "CR^I is reported, but no decision can be made")
    return {"CR^I": cr, "local CR": local, "threshold": threshold, "verdict": verdict, "note": note}
