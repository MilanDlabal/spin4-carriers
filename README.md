# spin4-carriers

Companion Python verification scripts for the manuscript *The common return map on five Spin(4) carriers* by Milan Dlabal ([ORCID 0009-0003-2780-069X](https://orcid.org/0009-0003-2780-069X)).

Each script is standalone, generates its own inputs from the regular four-simplex coordinates and finite matrices specified in the manuscript, and requires no external data files.

## Scripts

All scripts are located in the `checks/` directory:

| Script | Manuscript sections | What is verified | Dependencies |
| :--- | :--- | :--- | :--- |
| `checks/cp19_metric_control.py` | Sections 2–3 | Small-amplitude gain comparison for shape weights $b = 1$ ($54/55$) and $b = 9/16$ ($16/15$). | Python standard library |
| `checks/table1_proofs.py` | Sections 2–3 (Table 1) | Construction of tetrahedral shape operators, exact characteristic polynomials via integer arithmetic, marked-spinor and bilinear multipliers, $27/25$ transient nonsinglet growth, and the monotonicity inequality on sample inputs. | Python 3, NumPy |
| `checks/multispin_holonomy.py` | Sections 4–5 | Nonlinear return at the polarized roots and the mixed saddle on $V^{\otimes 3} \otimes S^{\otimes 3}$, finite-difference check of all 128 real directions in the determinant block at an entangled root, and integer-arithmetic evaluation of closed-word $\mathrm{Spin}(4)$ products. | Python 3, NumPy |
| `checks/coprojection.py` | Section 6 (Table 2) | Outer flips, constituent permutations, spin–flavour modes, three-carrier exchange spectra, shared vs. independent relabeling averages, fixed-flavour currents, and the nonlinear derivative ($5/3$) at the antipodal saddle. | Python 3, NumPy |
To reproduce the calculations in the paper, see [Reproducing the calculations](REPRODUCING.md).
