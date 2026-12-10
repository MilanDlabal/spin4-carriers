# Reproducing the calculations

These four scripts accompany *The common return map on five Spin(4) carriers* by Milan Dlabal. Each script constructs its own inputs. The first uses the Python standard library. The remaining three also use NumPy.

Download and unpack the source archive for this release. Open a terminal in the folder containing `checks/`. The reference run used **Python 3.12.16, NumPy 2.3.5**. To reproduce it with Python 3.12 on macOS or Linux, run

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.3.5
python checks/cp19_metric_control.py
python checks/table1_proofs.py
python checks/multispin_holonomy.py
python checks/coprojection.py
```

On Windows with Python 3.12 installed, create the environment with `py -3.12 -m venv .venv` and activate it in PowerShell with `.\.venv\Scripts\Activate.ps1`. Then run the same installation and verification commands beginning with `python`.

| Script | Where to compare with the paper | What to look for |
| --- | --- | --- |
| `cp19_metric_control.py` | Dependence on the shape metric | Changing the shape weight from 1 to 9/16 changes the small-radius slope from 54/55 to 16/15. |
| `table1_proofs.py` | Proofs of Table 1 | On the mixed triple sample the relative factor is 0.9 and the transverse factor is approximately 1.08. |
| `multispin_holonomy.py` | Multi-spin triples and closed-loop holonomy | The weakest normal multiplier at the attracting determinant family is 9/10. The two matched loop witnesses have opposite central signs. |
| `coprojection.py` | Co-projection of two and three completed carriers | At the antipodal fixed point the radial multiplier is zero and the transverse multiplier approaches 5/3. |

[Reference console output](reference-output.txt) gives the full run. Each script exits with status zero on success. Run Python with assertions enabled (the default). Floating-point output can differ in the last displayed digits.
