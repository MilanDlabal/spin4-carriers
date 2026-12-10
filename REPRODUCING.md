# Reproducing the calculations

The five verification scripts in `checks/` accompany *When does nonsinglet decay fail? Fixed points of a Spin(4) return map* by Milan Dlabal. They construct their inputs from simplex coordinates and finite matrices. The reference run used Python 3.12.16 and NumPy 2.3.5. The metric control uses only the Python standard library. The other four scripts also use NumPy.

## Run the five checks

Download or clone the repository and open a terminal in the folder containing `checks/`. Keep the scripts together in that directory. The fifth verifier imports the return map from `coprojection.py`.

On macOS or Linux with Python 3.12 installed, create and activate a virtual environment:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
```

On Windows with Python 3.12 installed, use PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

From the activated environment, run:

```sh
python -m pip install numpy==2.3.5
python checks/cp19_metric_control.py
python checks/table1_proofs.py
python checks/multispin_holonomy.py
python checks/coprojection.py
python checks/ray_and_tangent_checks.py
```

Compare the results with [the reference output](reference-output.txt). Each script exits with status zero on success. The metric control ends with the small-radius comparison for shape weight 9/16. The other four end with `All checks passed.` Use Python with assertions enabled (the default). Floating-point results may differ in the last displayed digits.

## What each script checks

| Script | Where to compare in the paper | Selected results |
| --- | --- | --- |
| `cp19_metric_control.py` | Section 2, dependence on the shape metric | Changing the shape weight from 1 to 9/16 changes the small-radius slope from 54/55 to 16/15. |
| `table1_proofs.py` | Theorem 2.1, Table 1 and Section 3 | Checks the integer shape spectra, tests the ascent inequality on 48 inputs, and reproduces the relative factor 9/10 and limiting transverse factor 27/25. Section 3 gives the proof for every orbit. |
| `multispin_holonomy.py` | Propositions 4.1, 4.2 and 5.1 | The largest normal multiplier at the attracting family is 9/10. The mixed fixed point has an expanding multiplier near 1.63722813. The two closed-word witnesses give opposite signs by exact integer arithmetic. |
| `coprojection.py` | Section 6, Propositions 6.1–6.4 | Checks the two-mode bound 12/25, the independent-registration bound 1/8, the fixed-axis ceiling 7/9, and the expanding joint direction at the antipodal fixed point. |
| `ray_and_tangent_checks.py` | Example 3.1 and Proposition 6.3 | Computes the right-hand correction 1/21 at zero current and checks the distinct limiting directions. The transverse derivative is 1/3 for the isolated third carrier and 5/3 for the joint amplitude. |

## Redraw Figure 1

The plotting script is [checks/plot_transient_growth.py](checks/plot_transient_growth.py). Using the same virtual environment as above, run these commands from the repository root:

```sh
python -m pip install matplotlib==3.10.8
python checks/plot_transient_growth.py
```

The script generates `checks/Fig1.pdf` and `checks/Fig1.eps`. For the plotted initial condition, the nonsinglet amplitude peaks at iteration 13 at approximately 0.02014.
