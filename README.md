# Surrogate modeling of aeroelastic response in a hypersonic intake

Code and data for the surrogate modeling and aeroelastic results in

> S. Thapa, N. Karki, S. Bhattrai, D. Sarojini and N. Poudel,
> *Surrogate Modeling of Aeroelastic Response in a Hypersonic Intake*, AIAA SciTech Forum 2027.

A gradient-enhanced Kriging (GEK) surrogate of the total pressure recovery (TPR) of a Mach 5.85
mixed-compression intake is trained on ten steady inviscid CFD solutions at different
ramp deflections, with gradients from warm-started finite differences. The surrogate is validated
against a coupled fluid–structure interaction (FSI) simulation, quasi-steadily and through a
one-mode aeroelastic reduced-order model (ROM).

## Quick start

Python 3.10 or later.

```bash
git clone <this repository>
cd hypersonic-intake-gek-surrogate
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab notebooks/                                  # or run everything: ./reproduce.sh
```

The notebooks are committed with their outputs, so the results can also be read on GitHub
without running anything.

## What each notebook reproduces

| Notebook | Paper | Content |
|---|---|---|
| `01_training_data.ipynb` | Sec. IV.A–B | The ten steady CFD points and their warm-start gradients |
| `02_kriging_loocv.ipynb` | Table 3; Figs. 7, 8 | OK, UK, GEK and GEK + trend under leave-one-out cross-validation |
| `03_subset_study.ipynb` | Table 4 | Sampled deflections needed for equal accuracy, with and without gradients |
| `04_quasi_steady_fsi.ipynb` | Table 5; Figs. 9, 10 | Surrogate driven by the FSI deflection history, hysteresis, cosine fit (Eq. 8) |
| `05_predictive_rom.ipynb` | Figs. 4, 11, 12; Sec. V.D | Generalized force, one-mode ROM, predicted motion and TPR |

Figures are written to `figures/` as PDF and PNG.

## Main results

| Quantity | Value |
|---|---|
| LOOCV R², OK / UK / GEK / GEK + trend | 0.925 / 0.989 / 0.994 / 0.996 |
| Sampled deflections GEK + trend needs to match UK with nine | 5 |
| Quasi-steady GEK vs FSI, loading half-cycle / full first cycle | R² 0.991 / 0.980 |
| Predictive ROM vs FSI: mean and peak deflection | 4.46 vs 4.59 mm, 8.89 vs 9.11 mm |
| Predictive ROM vs FSI: frequency (cosine fit) | 53.0 vs 55.9 Hz |
| Predictive ROM vs FSI: TPR over the first cycle | R² 0.972, RMSE 0.0049 |

## Repository layout

```
gekrom.py            all shared code: data loading, models, metrics, structure, loads, plot style
notebooks/           the five notebooks above
data/
  doe_tpr.csv        ten baseline TPRs at 0-9.07 mm and the +/-0.1 mm warm starts
  fsi/               leading-edge history and TPR from the coupled FSI simulation
  ramp_loads/        ramp-surface p, rho and a from the steady solutions (.npz), listed in cases.csv
figures/             output of the notebooks
reproduce.sh         runs every notebook in place
```

### Data files

* **`doe_tpr.csv`**: `defl_m` is the leading-edge deflection reached in each steady case (m);
  `tpr` its TPR; `defl_plus_m`, `tpr_plus`, `defl_minus_m`, `tpr_minus` the two warm starts.
  TPR is the mass-flow-weighted isentropic total pressure at the isolator exit divided by the
  freestream value, integrated over owner-cell values (Sec. III.E).
* **`fsi/leading_edge.csv`**: time (ms) and leading-edge coordinates (mm) from the FSI.
  **`fsi/tpr_response.csv`**: the FSI TPR, integrated in ParaView. `gekrom.load_fsi()` shifts it by
  −3.88×10⁻⁴ onto the owner-cell basis of the steady runs; nothing else is scaled.
* **`ramp_loads/*.npz`**: for each ramp face, the centre `C`, area vector `A`, pressure `p`,
  density `rho` and speed of sound `a`. `cases.csv` gives each file's deflection and role.

## Models

| Key | Model | Implementation |
|---|---|---|
| OK | Ordinary Kriging | SMT `KRG`, COBYLA |
| UK | Universal Kriging, linear trend | SMT `KRG(poly="linear")`, COBYLA |
| GEK | Gradient-enhanced Kriging | SMT `GEKPLS`, theta0 = 0.01, one extra point |
| GEK + trend | Full gradient co-Kriging, linear trend | NumPy (`gekrom.GEKTrend`, `gekrom.GEKPartial`), length scale by maximum likelihood |



## Reproducibility notes

* `requirements.txt` pins the versions used for the paper.
* SMT's COBYLA hyperparameter search can differ in the last digit between platforms. On Linux the
  GEK maximum LOOCV error comes out as 0.0051 against 0.0050 in the paper; every other value in
  Tables 3–5 matches to the printed precision.

## Licence

MIT (`LICENSE`).
