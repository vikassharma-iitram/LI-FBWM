"""
fuzzy_bwm.py  -  main program: LI-FBWM and alpha-FBWM based on SOCP (without a partition).

    V. V. Sharma and M. Kumar, "An alpha-Cut Based Fuzzy Extension of the Linear Best-Worst Method
    with Unique Fuzzy Weights".

Three ways to run it (in a terminal / command prompt, inside this folder):

    python fuzzy_bwm.py                  questions in the terminal, step by step
    python fuzzy_bwm.py my_input.xlsx    reads the problem from a filled Excel template
    python fuzzy_bwm.py --template       creates the empty template  input_template.xlsx

The program
    1. asks which method to use: LI-FBWM, alpha-FBWM based on SOCP (without a partition), or both;
    2. reads the criteria, the best and the worst criterion and the two comparison vectors
       (values 1, ..., 9 of the linguistic scale of the paper, or own TFNs written as  l, m, u);
    3. checks the consistency of the judgments (input-based consistency ratio CR^I) and says whether
       it is inside or outside the threshold (the weights are computed in both cases);
    4. computes the weights and prints, for each criterion, the fuzzy weight, the crisp weight and the
       rank, together with the optimal value (eta* or epsilon*);
    5. saves everything in an Excel file  results_<date>_<time>.xlsx.

MIT License. Copyright (c) 2026 Vikas V. Sharma and Mohit Kumar.
"""
import sys
import datetime
import numpy as np

from consistency import check_consistency

SCALE = {1: (1, 1, 1), 2: (1, 2, 3), 3: (2, 3, 4), 4: (3, 4, 5), 5: (4, 5, 6),
         6: (5, 6, 7), 7: (6, 7, 8), 8: (7, 8, 9), 9: (9, 9, 9)}
TERMS = {1: "Equal preference", 2: "Intermediate (between 1 and 3)", 3: "Weak preference",
         4: "Intermediate (between 3 and 5)", 5: "Essential preference",
         6: "Intermediate (between 5 and 7)", 7: "Very strong preference",
         8: "Intermediate (between 7 and 9)", 9: "Absolute preference"}
AL = "alpha-FBWM based on SOCP (without a partition)"
METHODS = {"1": "LI-FBWM", "2": AL, "3": "Both"}
TIE = 1e-6                      # crisp weights closer than this are ranked as equal


# =================================================================== reading one comparison value
def parse_value(text):
    """
    A comparison value: an integer 1, ..., 9 (linguistic scale of the paper) or an own TFN "l, m, u"
    (brackets allowed). Returns (TFN, True if it is from the scale of the paper).
    """
    s = str(text).strip().replace("(", "").replace(")", "").replace(";", ",")
    if "," not in s:
        v = float(s)
        if v != int(v) or int(v) not in SCALE:
            raise ValueError(f"'{text}': use an integer from 1 to 9, or a TFN written as l, m, u")
        return tuple(float(x) for x in SCALE[int(v)]), True
    parts = [float(x) for x in s.split(",") if x.strip() != ""]
    if len(parts) != 3:
        raise ValueError(f"'{text}': a TFN needs three numbers l, m, u")
    l, m, u = parts
    if not (0 < l <= m <= u):
        raise ValueError(f"'{text}': a TFN (l, m, u) needs 0 < l <= m <= u")
    t = (l, m, u)
    return t, t in [tuple(float(x) for x in v) for v in SCALE.values()]


def show_scale():
    print("\n  Linguistic scale of the paper:")
    for k, t in SCALE.items():
        print(f"    {k} = {TERMS[k]:<32s} {t}")
    print("  You may also type an own TFN as  l, m, u   (for example  1.5, 2, 2.5)\n")


def find_criterion(text, names):
    """Index of a criterion given by its name or by its number 1, ..., n."""
    t = str(text).strip()
    if t in names:
        return names.index(t)
    if t.isdigit() and 1 <= int(t) <= len(names):
        return int(t) - 1
    raise ValueError(f"'{text}' is not one of the criteria {names}")


# =================================================================== input from the terminal
def ask(prompt, check):
    """Asks again until check(answer) works."""
    while True:
        a = input(prompt)
        try:
            return check(a)
        except (ValueError, KeyError) as e:
            print("   ->", e)


INFO = """
======================================================================
 Fuzzy Best-Worst Method (BWM) solver
======================================================================
 What is BWM?
   The decision-maker chooses the best and the worst criterion and compares
   the best criterion with all others, and all others with the worst one.
   The weights of the criteria are computed from these comparisons.

 Why fuzzy?
   Judgments such as "weakly more important" are not exact numbers. Each
   comparison is therefore a triangular fuzzy number (TFN) (l, m, u):
   m is the most likely value, l and u are the smallest and largest values.
   For a level alpha in [0, 1], the alpha-cut of a TFN is the interval of
   values whose membership degree is at least alpha.

 Methods in this program
   1. LI-FBWM (Sharma and Kumar)
      A fuzzy extension of the linear BWM. The alpha-cut intervals are
      compared exactly for every alpha in [0, 1]. The model is solved
      exactly as a second-order cone program (SOCP). It gives unique
      triangular fuzzy weights whose crisp values sum to 1.

   2. alpha-FBWM based on SOCP (without a partition)
      alpha-FBWM is the model of Ratandhara and Kumar (2024). It was
      originally solved only at finitely many values of alpha (a partition
      of [0, 1]). Here the same model is solved for every alpha in [0, 1]
      by second-order cone programs (Sharma and Kumar), so no partition is
      needed. Its optimal fuzzy weights are not unique; the program gives
      the interval of each weight and its average.

   3. Both, side by side.
======================================================================"""

EXAMPLE = """
======================================================================
 Example: how to enter the data (Example 1 of Ratandhara and Kumar, 2024)
======================================================================
 Five criteria c1, ..., c5. The best criterion is c2, the worst is c5.

 The program asks                                  You type
 ---------------------------------------------------------------
 Number of criteria n:                             5
 Names of the criteria (Enter for c1, ..., c5):    (press Enter)
 Best criterion (name or number):                  c2
 Worst criterion (name or number):                 c5

 Best-to-Others (c2 compared with each criterion):
   c2 compared with c1:                            2
   c2 compared with c3:                            4
   c2 compared with c4:                            2
   c2 compared with c5:                            8
 Others-to-Worst (each criterion compared with c5):
   c1 compared with c5:                            3
   c3 compared with c5:                            5
   c4 compared with c5:                            4
 ---------------------------------------------------------------
 c2 compared with c2 and c5 compared with c5 are always 1 and are not
 asked; c2 compared with c5 (= 8) is asked only once.

 Each answer is a value 1, ..., 9 of the linguistic scale
 (for example 2 = intermediate, 4 = intermediate, 8 = intermediate,
 3 = weak preference, 5 = essential preference), or an own TFN typed
 as  l, m, u  (for example  1.5, 2, 2.5).
======================================================================"""

EXAMPLE_1 = {"names": ["c1", "c2", "c3", "c4", "c5"], "best": 1, "worst": 4,
             "AB": [2, 1, 4, 2, 8], "AW": [3, 8, 5, 4, 1]}


def menu():
    print()
    print(" Main menu")
    print("   1. LI-FBWM")
    print("   2. " + AL)
    print("   3. Both (side-by-side comparison)")
    print("   i. Information about the methods")
    print("   e. Example: how to enter the data")
    print("   q. Quit")


def choose_method():
    return ask(" Your choice (1, 2 or 3): ", lambda a: METHODS[a.strip()])


def terminal_input():
    print(INFO)
    input(" Press Enter to continue ...")
    while True:
        menu()
        c = input(" Your choice: ").strip().lower()
        if c in METHODS:
            method = METHODS[c]
            break
        if c == "i":
            print(INFO)
        elif c == "e":
            print(EXAMPLE)
            if input(" Do you want to solve this example now? (y/n): ").strip().lower() == "y":
                print(" Which method?  1. LI-FBWM   2. " + AL + "   3. Both")
                ex = EXAMPLE_1
                return {"method": choose_method(), "names": list(ex["names"]),
                        "best": ex["best"], "worst": ex["worst"],
                        "AB": [tuple(float(x) for x in SCALE[v]) for v in ex["AB"]],
                        "AW": [tuple(float(x) for x in SCALE[v]) for v in ex["AW"]],
                        "paper scale": True}
        elif c == "q":
            sys.exit(0)
        else:
            print("   -> please type 1, 2, 3, i, e or q")

    def n_check(a):
        n = int(a)
        if n < 2:
            raise ValueError("at least 2 criteria are needed")
        return n
    n = ask("\n Number of criteria n: ", n_check)

    def names_check(a):
        if a.strip() == "":
            return [f"c{i + 1}" for i in range(n)]
        nm = [x.strip() for x in a.split(",")]
        if len(nm) != n or len(set(nm)) != n or "" in nm:
            raise ValueError(f"give {n} different names separated by commas, or press Enter")
        return nm
    names = ask(f" Names of the criteria separated by commas (press Enter for c1, ..., c{n}): ", names_check)
    print("   Criteria:", ", ".join(f"{i + 1} = {x}" for i, x in enumerate(names)))
    best = ask(" Best criterion (name or number): ", lambda a: find_criterion(a, names))

    def worst_check(a):
        k = find_criterion(a, names)
        if k == best:
            raise ValueError("the worst criterion must differ from the best criterion")
        return k
    worst = ask(" Worst criterion (name or number): ", worst_check)

    show_scale()
    AB, AW = [None] * n, [None] * n
    paper = True
    AB[best] = AW[worst] = (1.0, 1.0, 1.0)
    print(f" Best-to-Others: how much more important is {names[best]} than each criterion?")
    for j in range(n):
        if j != best:
            AB[j], p = ask(f"   {names[best]} compared with {names[j]}: ", parse_value)
            paper = paper and p
    AW[best] = AB[worst]                       # the same comparison a_bw appears in both vectors
    print(f"\n Others-to-Worst: how much more important is each criterion than {names[worst]}?")
    print(f"   ({names[best]} compared with {names[worst]} was given above: {AB[worst]})")
    for j in range(n):
        if j not in (best, worst):
            AW[j], p = ask(f"   {names[j]} compared with {names[worst]}: ", parse_value)
            paper = paper and p
    return {"method": method, "names": names, "best": best, "worst": worst,
            "AB": AB, "AW": AW, "paper scale": paper}


# =================================================================== input from Excel
TEMPLATE_HELP = [
    "How to fill in this sheet:",
    "1. Method: choose LI-FBWM, alpha-FBWM based on SOCP (without a partition), or Both.",
    "2. Write the names of the criteria in column A from row 9 on (one per row, no empty row in between).",
    "3. Best criterion and worst criterion: write their names exactly as in column A.",
    "4. Column B (Best-to-Others): the best criterion compared with the criterion of that row.",
    "   Column C (Others-to-Worst): the criterion of that row compared with the worst criterion.",
    "   Use 1 to 9 (scale on the sheet 'Scale') or an own TFN written as  l, m, u.",
    "   The best criterion has 1 in column B, the worst criterion has 1 in column C.",
    "5. Save the file and run:   python fuzzy_bwm.py <file name>.xlsx",
    "The example already filled in is Example 1 of Ratandhara and Kumar (2024), also used in the paper.",
]


def write_template(path="input_template.xlsx"):
    from openpyxl import Workbook
    from openpyxl.styles import Font
    from openpyxl.worksheet.datavalidation import DataValidation
    wb = Workbook()
    ws = wb.active
    ws.title = "Input"
    ws["A1"] = "Fuzzy BWM input"; ws["A1"].font = Font(bold=True, size=13)
    ws["A3"] = "Method"; ws["B3"] = "Both"
    ws["A4"] = "Best criterion"; ws["B4"] = "c2"
    ws["A5"] = "Worst criterion"; ws["B5"] = "c5"
    dv = DataValidation(type="list", formula1='"LI-FBWM,alpha-FBWM based on SOCP (without a partition),Both"', allow_blank=False)
    ws.add_data_validation(dv); dv.add("B3")
    for c, h in zip("ABC", ["Criterion", "Best-to-Others", "Others-to-Worst"]):
        ws[f"{c}8"] = h; ws[f"{c}8"].font = Font(bold=True)
    example = [("c1", 2, 3), ("c2", 1, 8), ("c3", 4, 5), ("c4", 2, 4), ("c5", 8, 1)]
    for i, row in enumerate(example):
        for c, v in zip("ABC", row):
            ws[f"{c}{9 + i}"] = v
    for i, line in enumerate(TEMPLATE_HELP):
        ws[f"E{3 + i}"] = line
    ws.column_dimensions["A"].width = 18
    ws.column_dimensions["B"].width = 16
    ws.column_dimensions["C"].width = 16
    sc = wb.create_sheet("Scale")
    sc.append(["Value", "Linguistic term", "TFN (l, m, u)"])
    for k, t in SCALE.items():
        sc.append([k, TERMS[k], f"{t[0]}, {t[1]}, {t[2]}"])
    sc.column_dimensions["B"].width = 34
    sc.column_dimensions["C"].width = 14
    ex = wb.create_sheet("Example")
    ex["A1"] = "Example 1 (Ratandhara and Kumar, 2024): how the sheet 'Input' is filled in"; ex["A1"].font = Font(bold=True)
    lines = [("Method", "Both", "LI-FBWM, " + AL + ", or Both"),
             ("Best criterion", "c2", "the most important criterion"),
             ("Worst criterion", "c5", "the least important criterion"),
             ("", "", ""),
             ("Criterion", "Best-to-Others", "Others-to-Worst"),
             ("c1", "2", "3     (c2 vs c1 = 2;  c1 vs c5 = 3)"),
             ("c2", "1", "8     (c2 vs c2 = 1;  c2 vs c5 = 8)"),
             ("c3", "4", "5     (c2 vs c3 = 4;  c3 vs c5 = 5)"),
             ("c4", "2", "4     (c2 vs c4 = 2;  c4 vs c5 = 4)"),
             ("c5", "8", "1     (c2 vs c5 = 8;  c5 vs c5 = 1)"),
             ("", "", ""),
             ("Note", "", "c2 vs c5 appears in both columns and must be the same (here 8)."),
             ("Note", "", "Instead of 1-9 an own TFN can be written as  l, m, u  (e.g. 1.5, 2, 2.5).")]
    for i, (a, b, c) in enumerate(lines):
        ex[f"A{3 + i}"], ex[f"B{3 + i}"], ex[f"C{3 + i}"] = a, b, c
    for c in "ABC":
        ex[f"{c}7"].font = Font(bold=True)
    ex.column_dimensions["A"].width = 18
    ex.column_dimensions["B"].width = 18
    ex.column_dimensions["C"].width = 60
    wb.save(path)
    print(f"Template saved: {path}")


def excel_input(path):
    from openpyxl import load_workbook
    ws = load_workbook(path, data_only=True)["Input"]
    method = str(ws["B3"].value).strip()
    key = {"li-fbwm": "LI-FBWM", AL.lower(): AL, "both": "Both"}.get(" ".join(method.lower().split()))
    if key is None:
        raise ValueError(f"Method in cell B3 must be LI-FBWM, {AL} or Both, not '{method}'")
    names, rows = [], []
    r = 9
    while ws[f"A{r}"].value not in (None, ""):
        names.append(str(ws[f"A{r}"].value).strip())
        rows.append((ws[f"B{r}"].value, ws[f"C{r}"].value))
        r += 1
    n = len(names)
    if n < 2 or len(set(names)) != n:
        raise ValueError("column A must contain at least 2 different criterion names")
    best = find_criterion(ws["B4"].value, names)
    worst = find_criterion(ws["B5"].value, names)
    if best == worst:
        raise ValueError("the best and the worst criterion must be different")
    AB, AW, paper = [], [], True
    for j, (vb, vw) in enumerate(rows):
        if vb in (None, "") or vw in (None, ""):
            if not (j == best and vw in (None, "")):
                raise ValueError(f"row of {names[j]}: a comparison value is missing")
        tb, pb = parse_value(vb)
        AB.append(tb); paper = paper and pb
        if j == best and vw in (None, ""):
            AW.append(None)
        else:
            tw, pw = parse_value(vw)
            AW.append(tw); paper = paper and pw
    if AB[best] != (1.0, 1.0, 1.0) or AW[worst] != (1.0, 1.0, 1.0):
        raise ValueError("the best criterion needs 1 in column B and the worst criterion 1 in column C")
    if AW[best] is None:
        AW[best] = AB[worst]
    elif AW[best] != AB[worst]:
        raise ValueError(f"the comparison of {names[best]} with {names[worst]} is "
                         f"{AB[worst]} in column B but {AW[best]} in column C; it must be the same")
    return {"method": key, "names": names, "best": best, "worst": worst,
            "AB": AB, "AW": AW, "paper scale": paper}


# =================================================================== results
def ranks(values):
    """Rank 1 for the largest value; values closer than TIE share a rank."""
    order = sorted(range(len(values)), key=lambda i: -values[i])
    rk = [0] * len(values)
    for pos, i in enumerate(order):
        if pos > 0 and abs(values[i] - values[order[pos - 1]]) < TIE:
            rk[i] = rk[order[pos - 1]]
        else:
            rk[i] = pos + 1
    return rk


def ranking_text(values, names):
    order = sorted(range(len(values)), key=lambda i: -values[i])
    s = names[order[0]]
    for a, b in zip(order, order[1:]):
        s += (" = " if abs(values[a] - values[b]) < TIE else " > ") + names[b]
    return s


def tfn_text(t, d=4):
    return "(" + ", ".join(f"{x:.{d}f}" for x in t) + ")"


def solve(problem):
    """Runs the consistency check and the chosen method(s); prints and returns the results."""
    names, b, w = problem["names"], problem["best"], problem["worst"]
    AB, AW = problem["AB"], problem["AW"]
    n = len(names)
    res = {"problem": problem}

    print("\n" + "-" * 70)
    print(" Input")
    print("-" * 70)
    print(f" Best criterion: {names[b]}    Worst criterion: {names[w]}")
    for j in range(n):
        print(f"   {names[j]:<12s} Best-to-Others {tfn_text(AB[j], 2):<22s} Others-to-Worst {tfn_text(AW[j], 2)}")

    cons = check_consistency(AB, AW, b, w, problem["paper scale"])
    res["consistency"] = cons
    print("\n" + "-" * 70)
    print(" Consistency check (input-based consistency ratio CR^I)")
    print("-" * 70)
    thr = "-" if cons["threshold"] is None else f"{cons['threshold']:.4f}"
    print(f" CR^I = {cons['CR^I']:.4f}    threshold = {thr}    ->  {cons['verdict']}")
    print(f" ({cons['note']})")
    if cons["verdict"] == "NOT ACCEPTABLE":
        k = int(np.argmax(cons["local CR"]))
        print(f" The largest local ratio belongs to {names[k]} (CR_j^I = {cons['local CR'][k]:.4f});")
        print(" the judgments of this criterion should be checked. The weights are computed anyway.")

    if problem["method"] in ("LI-FBWM", "Both"):
        from lifbwm import solve_lifbwm
        print("\n Solving LI-FBWM ...")
        r = solve_lifbwm(AB, AW, b, w)
        r["rank"] = ranks(list(r["crisp"]))
        res["LI-FBWM"] = r
    if problem["method"] in (AL, "Both"):
        from alpha_fbwm import solve_alpha_fbwm
        print(" Solving " + AL + " ...")
        r = solve_alpha_fbwm(AB, AW, b, w)
        r["rank"] = ranks(list(r["crisp"]))
        res[AL] = r

    if "LI-FBWM" in res:
        r = res["LI-FBWM"]
        print("\n" + "-" * 70)
        print(" LI-FBWM")
        print("-" * 70)
        print(f" {'Criterion':<12s} {'Fuzzy weight (l, m, u)':<30s} {'Crisp weight (GMIR)':>20s} {'Rank':>6s}")
        for j in range(n):
            print(f" {names[j]:<12s} {tfn_text(r['weights'][j]):<30s} {r['crisp'][j]:>20.4f} {r['rank'][j]:>6d}")
        print(f" Sum of the crisp weights = {r['crisp'].sum():.6f}")
        print(f" Optimal value eta* = {r['eta*']:.6f}")
        print(f" Ranking: {ranking_text(list(r['crisp']), names)}")
        print(f" Check: largest violation of the constraints (all alpha in [0, 1]) = {r['violation']:.1e}")
        print(" (The fuzzy weights are the canonical optimal weight set, which is unique.)")
    if AL in res:
        r = res[AL]
        print("\n" + "-" * 70)
        print(" " + AL)
        print(" (model of Ratandhara and Kumar, 2024; solved for every alpha in [0, 1])")
        print("-" * 70)
        print(f" {'Criterion':<12s} {'Interval-weight [GLB, LUB]':<30s} {'Crisp weight (average)':>22s} {'Rank':>6s}")
        for j in range(n):
            iv = f"[{r['interval'][j, 0]:.4f}, {r['interval'][j, 1]:.4f}]"
            print(f" {names[j]:<12s} {iv:<30s} {r['crisp'][j]:>22.4f} {r['rank'][j]:>6d}")
        print(f" Sum of the crisp weights = {r['crisp'].sum():.6f}  (need not be 1)")
        print(f" Optimal value epsilon* = {r['epsilon*']:.7f}")
        print(f" Ranking: {ranking_text(list(r['crisp']), names)}")
        if r["condition holds"]:
            print(f" epsilon* < a_bw^m = {AB[w][1]:g}: by the condition of the paper, the optimal value is attained.")
        else:
            print(f" WARNING: epsilon* >= a_bw^m = {AB[w][1]:g}; the condition of the paper does not hold,")
            print(" so these results should be interpreted with care.")
    if "LI-FBWM" in res and AL in res:
        print("\n" + "-" * 70)
        print(" Comparison of the rankings")
        print("-" * 70)
        print(f" LI-FBWM                  : {ranking_text(list(res['LI-FBWM']['crisp']), names)}")
        print(f" alpha-FBWM based on SOCP : {ranking_text(list(res[AL]['crisp']), names)}")
    return res


def save_excel(res, path=None):
    from openpyxl import Workbook
    from openpyxl.styles import Font
    if path is None:
        path = "results_" + datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + ".xlsx"
    p = res["problem"]; names = p["names"]; n = len(names)
    wb = Workbook(); ws = wb.active; ws.title = "Results"
    bold = Font(bold=True)
    def row(*v, b=False):
        ws.append(list(v))
        if b:
            for c in ws[ws.max_row]:
                c.font = bold
    row("Fuzzy BWM results", b=True)
    row("Method", p["method"])
    row("Best criterion", names[p["best"]]); row("Worst criterion", names[p["worst"]])
    row()
    row("Criterion", "Best-to-Others", "Others-to-Worst", b=True)
    for j in range(n):
        row(names[j], tfn_text(p["AB"][j], 2), tfn_text(p["AW"][j], 2))
    c = res["consistency"]
    row(); row("Consistency check", b=True)
    row("CR^I", round(c["CR^I"], 6)); row("Threshold", "-" if c["threshold"] is None else c["threshold"])
    row("Verdict", c["verdict"]); row("Note", c["note"])
    row("Criterion", "local CR_j^I", b=True)
    for j in range(n):
        row(names[j], round(c["local CR"][j], 6))
    if "LI-FBWM" in res:
        r = res["LI-FBWM"]
        row(); row("LI-FBWM", b=True)
        row("Criterion", "l", "m", "u", "Crisp weight (GMIR)", "Rank", b=True)
        for j in range(n):
            row(names[j], *[float(x) for x in r["weights"][j]], float(r["crisp"][j]), r["rank"][j])
        row("eta*", r["eta*"]); row("Ranking", ranking_text(list(r["crisp"]), names))
        row("Largest violation of the constraints", r["violation"])
    if AL in res:
        r = res[AL]
        row(); row(AL, b=True)
        row("Criterion", "GLB", "LUB", "Crisp weight (average)", "Rank", b=True)
        for j in range(n):
            row(names[j], float(r["interval"][j, 0]), float(r["interval"][j, 1]), float(r["crisp"][j]), r["rank"][j])
        row("epsilon*", r["epsilon*"]); row("Ranking", ranking_text(list(r["crisp"]), names))
        row("Sum of the crisp weights", float(r["crisp"].sum()))
        row("Condition epsilon* < a_bw^m (optimal value attained)", "holds" if r["condition holds"] else "does NOT hold")
    for col, wd in zip("ABCDEF", (34, 18, 18, 18, 22, 8)):
        ws.column_dimensions[col].width = wd
    wb.save(path)
    print(f"\n Results saved: {path}")
    return path


def main(argv):
    if len(argv) > 1 and argv[1] == "--template":
        write_template()
        return
    problem = excel_input(argv[1]) if len(argv) > 1 else terminal_input()
    res = solve(problem)
    save_excel(res)


if __name__ == "__main__":
    main(sys.argv)
