# LI-FBWM

Python implementation of the two methods proposed in

> V. V. Sharma and M. Kumar, *An α-Cut Based Fuzzy Extension of the Linear Best-Worst Method with Unique Fuzzy Weights*, 2026. arXiv: XXXX.XXXXX *(to be filled in)*

* **LI-FBWM**: Linearized Interval-based Fuzzy Best-Worst Method. It compares the α-cut intervals of the weights and of the comparison values by exact interval arithmetic for **all** α in [0, 1] and returns **unique** triangular fuzzy weights. The model is solved exactly as a second-order cone program (SOCP) whose constraints hold for all α in [0, 1].
* **α-FBWM based on SOCP (without a partition)**: the α-cut based fuzzy BWM (α-FBWM) of Ratandhara and Kumar (2024), which they solved on a finite partition of [0, 1], here solved for all α in [0, 1] by bisection on second-order cone feasibility problems.

## Installation

Python 3.9 or newer is needed. In a terminal (Windows: Command Prompt), inside this folder:

```
pip install -r requirements.txt
```

## Usage

There are three ways to run the program:

| Command | What it does |
|---|---|
| `python fuzzy_bwm.py` | shows a short introduction to the methods, then asks all questions in the terminal, step by step; the menu also offers `i` (information about the methods) and `e` (an example of how to enter the data, which can be solved at once) |
| `python fuzzy_bwm.py --template` | creates `input_template.xlsx` (filled with Example 1 of Ratandhara and Kumar (2024), also used in the paper; the sheet *Example* explains every entry) |
| `python fuzzy_bwm.py my_input.xlsx` | reads the problem from a filled template |

The program

1. asks for the method: **LI-FBWM**, **α-FBWM based on SOCP (without a partition)**, or **both** (side-by-side comparison);
2. reads the criteria, the best and the worst criterion, and the Best-to-Others and Others-to-Worst comparisons;
3. checks the consistency of the judgments and says whether the input-based consistency ratio is inside or outside the threshold (the weights are computed in both cases);
4. prints the weights, the ranking and the optimal value;
5. saves all results in an Excel file `results_<date>_<time>.xlsx`.

### Comparison values

Each comparison is either a value of the linguistic scale of the paper (Mohtashami, 2021; Ratandhara and Kumar, 2024),

| Value | Linguistic term | TFN |
|---|---|---|
| 1 | Equal preference | (1, 1, 1) |
| 2 | Intermediate | (1, 2, 3) |
| 3 | Weak preference | (2, 3, 4) |
| 4 | Intermediate | (3, 4, 5) |
| 5 | Essential preference | (4, 5, 6) |
| 6 | Intermediate | (5, 6, 7) |
| 7 | Very strong preference | (6, 7, 8) |
| 8 | Intermediate | (7, 8, 9) |
| 9 | Absolute preference | (9, 9, 9) |

or an own triangular fuzzy number written as `l, m, u` with 0 < l ≤ m ≤ u.

### Output

**Consistency check.** The input-based consistency ratio CR<sup>I</sup> of Guo and Qi (2021) and the threshold of Liang et al. (2020) (as given in the paper), with the verdict *acceptable* or *not acceptable*. Thresholds exist only for the scale above and 3 ≤ n ≤ 9; otherwise CR<sup>I</sup> is reported without a verdict. The check depends only on the input and is the same for both methods.

**LI-FBWM.** For every criterion: the fuzzy weight (l, m, u), the crisp weight (its graded mean integration representation R = (l + 4m + u)/6) and the rank; the optimal value η\*; and the largest violation of the constraints by the returned weights, evaluated exactly for all α in [0, 1], as a quality check. The crisp weights sum to 1.

The weights are obtained in two stages: Stage I computes η\*, and Stage II selects, among all optimal weight sets, the canonical optimal weight set (the one with the smallest GMIR-weighted norm), which is unique. **Only the canonical weights of Stage II are reported; the program does not test whether the optimal weight set of Stage I is unique.**

**α-FBWM based on SOCP (without a partition).** For every criterion: the interval-weight [GLB, LUB] of the GMIR value over all optimal solutions (the optimal fuzzy weights of α-FBWM are not unique), the crisp weight (the average of GLB and LUB, as in Ratandhara and Kumar, 2024) and the rank; the optimal value ε\*; and whether ε\* < a<sub>BW</sub><sup>m</sup>, the condition under which the optimal value is attained (proved in the paper). The crisp weights of α-FBWM need not sum to 1.

## Checking the installation

```
python examples.py
```

solves Examples 1 and 2 (the benchmark examples of Ratandhara and Kumar, 2024, also used in the paper) by both methods and compares every value with the paper. It ends with `ALL VALUES AGREE WITH THE PAPER`.

## Files

| File | Content |
|---|---|
| `fuzzy_bwm.py` | main program (input, consistency check, output, Excel) |
| `lifbwm.py` | LI-FBWM solver (`solve_lifbwm`) |
| `alpha_fbwm.py` | α-FBWM based on SOCP (without a partition) (`solve_alpha_fbwm`) |
| `consistency.py` | input-based consistency ratio and thresholds |
| `examples.py` | Examples 1 and 2 (Ratandhara and Kumar, 2024) |

The solvers can also be called directly from Python:

```python
from lifbwm import solve_lifbwm
AB = [(1, 2, 3), (1, 1, 1), (3, 4, 5), (1, 2, 3), (7, 8, 9)]   # Best-to-Others
AW = [(2, 3, 4), (7, 8, 9), (4, 5, 6), (3, 4, 5), (1, 1, 1)]   # Others-to-Worst
r = solve_lifbwm(AB, AW, best=1, worst=4)                      # criteria numbered from 0
print(r["weights"], r["crisp"], r["eta*"])
```

## Software used

The second-order cone programs are solved by [Clarabel](https://clarabel.org); the solutions are refined by SLSQP, and an auxiliary linear program that only provides an initial guess for this refinement is solved by HiGHS, both through SciPy.

## References

* S. Guo, Z. Qi (2021). A fuzzy best-worst multi-criteria group decision-making method. *IEEE Access* 9, 118941–118952. doi:10.1109/ACCESS.2021.3106296 (input-based consistency ratio).
* F. Liang, M. Brunelli, J. Rezaei (2020). Consistency issues in the best worst method: Measurements and thresholds. *Omega* 96, 102175.
* A. Mohtashami (2021). A novel modified fuzzy best-worst multi-criteria decision-making method. *Expert Systems with Applications* 181, 115196 (linguistic scale).
* H. M. Ratandhara, M. Kumar (2024). An α-cut intervals based Fuzzy Best-Worst Method for Multi-Criteria Decision-Making. *Applied Soft Computing* 159, 111625. doi:10.1016/j.asoc.2024.111625 (the α-FBWM model and Examples 1 and 2).

## Changes

* **1.0.1**: comments and documentation only (no change in the computations): references to equation, table and theorem numbers of the paper replaced by names, the auxiliary linear program that gives an initial guess for Stage I of LI-FBWM described as such, and the sources of Examples 1 and 2, of the linguistic scale and of the thresholds added.
* **1.0.0**: first release.

## How to cite

Please cite the paper above and this software (see `CITATION.cff`; DOI: [10.5281/zenodo.24566009](https://doi.org/10.5281/zenodo.24566009)).

## License

MIT License, see `LICENSE`.
