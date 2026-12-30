# AMS: Selecting Coordinate Systems for Interpretable Polynomial Surrogates

Code and results for Fulton, Sharma, and Tomic, *Selecting Coordinate Systems for Interpretable Polynomial Surrogates*, Machine Learning with Applications (MLWA-D-26-01388, under revision).

Adaptive Method Selection (AMS) chooses the response scale before interpreting a polynomial model. It fits the same sparse polynomial to the response and to its logarithm, using the same predictors, candidate terms, and folds, and selects between the two by cross-validated AICc computed on the original scale. The selected model gives signed term coefficients, from which marginal effects or semi-elasticities follow by differentiation.

| Component | Name | Response scale |
|-----------|------|----------------|
| **APS** | Adaptive polynomial surrogate (additive) | $y$ |
| **MAPS** | Multiplicative adaptive polynomial surrogate | $\ln[(y+s)/c]$ |
| **AMS** | Adaptive Method Selection | Chooses APS or MAPS |

---

## Repository Contents

```
APS_MPS_AMS_REVISION_MATCHED_final.ipynb   Research notebook, posted with the outputs of the run that produced the paper
revision_matched/                          Result files (CSV) behind every table in the revised manuscript
requirements.txt                           Python environment snapshot
```

The notebook has two parts. Cells from "Libraries" through "Data Set Ablations" contain the original analysis; they define the data generators and the out-of-class functions that the revision reuses, and their result tables are superseded. Cells from "REVISION ANALYSES" onward (V0 to V11) produce every result in the revised manuscript.

| Cell | Analysis |
|------|----------|
| V0, V0b | Setup, selection engine, generator helpers, UCI download cache |
| V1 | Verification of the engine against the original MAPS implementation |
| V2 | 288 synthetic experiments: geometry selection, criteria, shift, smearing, polynomial baselines, effect recovery |
| V3 | Black-box baselines (RF, MLP, GB, EBM) on identical data and splits |
| V4 | Robustness: correlation, noise, outliers, sample size, extrapolation, hard cases for greedy selection |
| V5 | Dimensional stress test and term budgets |
| V6 | Seven benchmark datasets over 10 splits, budgets, surrogate fidelity |
| V7 | Selection stability (500 bootstrap repetitions of the full procedure) |
| V8 | Time and memory |
| V9 | Mincer wage application |
| V10 | Functions outside the polynomial class |
| V11 | Interaction recovery |

---

## Method

Predictors are standardized. Within each scale, forward selection adds the candidate term (powers up to degree $d_{\max}$ and products of two predictors) that most increases three-fold cross-validated $R^2$, until the improvement falls below a tolerance or the model reaches the term budget. Each fit uses a small stabilizing ridge penalty. AMS then compares APS and MAPS by AICc computed from original-scale residuals on held-out folds and selects MAPS if it improves on APS by more than $\Delta$.

Settings used in the paper: $d_{\max}=3$, term budget $\min(8,\lfloor n/20\rfloor)$, tolerance $10^{-4}$, ridge penalty $0.01$, three inner and three outer folds, $\Delta=2$.

---

## Results in Brief

- Correct geometry in 95.3% of 192 additive and multiplicative synthetic experiments.
- Mean cosine similarity between true and fitted effects of 0.990 at the predictor means and 0.93 to 0.98 across the input domain.
- Within 0.02 $R^2$ of the best of four black-box baselines in 46.9% of synthetic experiments.
- Within 0.025 $R^2$ of the best baseline on three of six benchmark datasets and 0.20 to 0.27 below it on three.
- Failure cases: extreme outliers on the original scale, 100 observations, and new patients in the Parkinson's data.

See the manuscript for the full results and limitations.

---

## Running the Notebook

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
jupyter lab
```

The notebook requires an NVIDIA GPU with CuPy (`pip install cupy-cuda12x`). Set `BASE_DIR` in V0 to the folder containing the original results CSVs. Set `QUICK = True` for a short trial run, which writes to a separate folder. Long cells checkpoint to CSV and skip completed work.

The paper's results were produced with Python 3.12.3 and NumPy 2.2.6 on WSL2/Ubuntu (Intel i9-14900KF, 8 threads; NVIDIA RTX 5080). Seeds are fixed; GPU arithmetic can differ in the last decimal places, so results reproduce to about three decimal places.

---

## Citation

```bibtex
@article{Fulton_AMS,
  title   = {Selecting Coordinate Systems for Interpretable Polynomial Surrogates},
  author  = {Fulton, Lawrence V. and Sharma, Arvind and Tomic, Aleksandar},
  journal = {Machine Learning with Applications},
  note    = {Under revision},
  year    = {2027}
}
```

For questions, open a GitHub issue.
