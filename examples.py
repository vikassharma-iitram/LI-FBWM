"""
examples.py  -  Examples 1 and 2 of the paper, solved by both methods and compared with the values
reported in the paper. Run:   python examples.py

Examples 1 and 2 are the benchmark examples of
    Ratandhara and Kumar (2024), An alpha-cut intervals based Fuzzy Best-Worst Method for
    Multi-Criteria Decision-Making, Applied Soft Computing 159, 111625, doi:10.1016/j.asoc.2024.111625.
They are also used in our paper.

At the end, the program prints ALL VALUES AGREE WITH THE PAPER, or lists the values that differ.
Agreement is checked to the number of decimals printed in the paper.

MIT License. Copyright (c) 2026 Vikas V. Sharma and Mohit Kumar.
"""
import numpy as np
from fuzzy_bwm import SCALE, AL, solve

EXAMPLES = {
    "Example 1": {"AB": [2, 1, 4, 2, 8], "AW": [3, 8, 5, 4, 1]},
    "Example 2": {"AB": [3, 1, 3, 2, 6], "AW": [2, 6, 6, 3, 1]},
}
# Values reported in the paper (best criterion c2, worst criterion c5)
PAPER = {
    "Example 1": {
        "CR^I": 0.2189, "verdict": "ACCEPTABLE",
        "weights": [(0.1666, 0.2088, 0.2316), (0.3171, 0.4144, 0.4144), (0.0987, 0.1234, 0.1340),
                    (0.1446, 0.2478, 0.2682), (0.0366, 0.0411, 0.0460)],
        "crisp": [0.2056, 0.3982, 0.1211, 0.2340, 0.0412], "eta*": 0.085437,
        "epsilon*": 1.3944487,
        "interval": [(0.1271, 0.2069), (0.3949, 0.4778), (0.1516, 0.1834), (0.1338, 0.2428), (0.0420, 0.0509)],
    },
    "Example 2": {
        "CR^I": 0.4066, "verdict": "NOT ACCEPTABLE",
        "weights": [(0.1315, 0.1626, 0.2145), (0.3453, 0.3828, 0.4283), (0.1277, 0.1639, 0.2097),
                    (0.1616, 0.2445, 0.2917), (0.0456, 0.0456, 0.0472)],
        "crisp": [0.1660, 0.3841, 0.1655, 0.2385, 0.0458], "eta*": 0.109469,
        "epsilon*": 1.5358984,
        "interval": [(0.0838, 0.1946), (0.3379, 0.4476), (0.2119, 0.2920), (0.1120, 0.2430), (0.0463, 0.0614)],
    },
}


def agree(x, y, decimals):
    """True if x, rounded to the decimals of the paper, equals y (allowing one unit in the last place)."""
    return abs(round(float(x), decimals) - y) <= 1.01 * 10.0 ** (-decimals)


problems = []
for name, ex in EXAMPLES.items():
    problems.append((name, {"method": "Both", "names": [f"c{i + 1}" for i in range(5)], "best": 1, "worst": 4,
                            "AB": [tuple(float(x) for x in SCALE[v]) for v in ex["AB"]],
                            "AW": [tuple(float(x) for x in SCALE[v]) for v in ex["AW"]],
                            "paper scale": True}))

differences = []
for name, prob in problems:
    print("\n" + "#" * 70 + f"\n {name}\n" + "#" * 70)
    res = solve(prob)
    P = PAPER[name]
    checks = [("CR^I", res["consistency"]["CR^I"], P["CR^I"], 4),
              ("eta*", res["LI-FBWM"]["eta*"], P["eta*"], 6),
              ("epsilon*", res[AL]["epsilon*"], P["epsilon*"], 7)]
    for j in range(5):
        for k, part in enumerate("lmu"):
            checks.append((f"LI-FBWM weight c{j + 1} {part}", res["LI-FBWM"]["weights"][j][k], P["weights"][j][k], 4))
        checks.append((f"LI-FBWM crisp c{j + 1}", res["LI-FBWM"]["crisp"][j], P["crisp"][j], 4))
        checks.append((f"alpha-FBWM based on SOCP, GLB c{j + 1}", res[AL]["interval"][j, 0], P["interval"][j][0], 4))
        checks.append((f"alpha-FBWM based on SOCP, LUB c{j + 1}", res[AL]["interval"][j, 1], P["interval"][j][1], 4))
    if res["consistency"]["verdict"] != P["verdict"]:
        differences.append(f"{name}: consistency verdict {res['consistency']['verdict']} (paper: {P['verdict']})")
    for label, x, y, d in checks:
        if not agree(x, y, d):
            differences.append(f"{name}: {label} = {x:.{d + 2}f} (paper: {y})")

print("\n" + "=" * 70)
if differences:
    print(" VALUES THAT DIFFER FROM THE PAPER:")
    for s in differences:
        print("  ", s)
else:
    print(" ALL VALUES AGREE WITH THE PAPER")
print("=" * 70)
