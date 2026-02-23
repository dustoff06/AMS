# APS / MAPS / AMS
### Adaptive Polynomial Surrogates · Adaptive Method Selection

> **Interpretable machine learning that chooses its own coordinate system.**  
> AMS automatically selects between additive and multiplicative polynomial surrogates, then evaluates coefficient recovery against ground truth from the generator.

---

## What This Is

| Component | Full Name | Role |
|-----------|-----------|------|
| **APS** | Additive Polynomial Surrogate | Models `dy/dx` at x̄ in original space |
| **MAPS** | Multiplicative Adaptive Polynomial Surrogate | Models `d log(y)/dx` at x̄ in log space |
| **AMS** | Adaptive Method Selector | Chooses between APS and MAPS based on CV-AICc |

The pipeline generates synthetic data from known DGP parameters, fits both surrogate families, selects the better one, and evaluates *truth-aligned marginal recovery* — not just predictive R².

GPU-aware throughout (CuPy / RAPIDS), CPU-safe fallback (NumPy / scikit-learn).

---

## Repository Contents

```
APS_MPS_AMS_FINAL_CLEAN_Feb_23_26_Working.ipynb   Main research notebook
apx.tex                                            Paper appendix
requirements.txt                                   Python environment snapshot
```

---

## Installation

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -U pip
pip install -r requirements.txt
```

### GPU Acceleration (optional)

Install CUDA-compatible versions of any subset:

```bash
pip install cupy-cuda12x          # CuPy — primary GPU backend
pip install torch --index-url https://download.pytorch.org/whl/cu121
# RAPIDS: see https://rapids.ai/start.html
```

The notebook detects available libraries at runtime and falls back to CPU automatically.

---

## Running the Notebook

```bash
jupyter lab
```

Open the main notebook and run cells top to bottom. The full workflow is:

1. Utility functions and GPU bridging helpers
2. APS implementation
3. MAPS implementation
4. AMS selector logic (CV-AICc decision rule)
5. Evaluation metrics (R², AII, cosine similarity, thresholded sign accuracy)
6. Baseline models (Random Forest, Neural Network)
7. Benchmark experiments (288 configurations)
8. Stress tests (dimensional scaling, noise sensitivity)
9. Aggregation and LaTeX table output

---

## Method Overview

### APS — Additive Surrogate

Fits a polynomial in original space. The interpretability target is the true local marginal:

```
dy/dx  evaluated at x̄
```

Suitable when the DGP is additive.

### MAPS — Multiplicative Surrogate

Fits a polynomial in log space. The interpretability target is:

```
d log(y)/dx  evaluated at x̄
```

Suitable for multiplicative or mixed DGPs (Cobb-Douglas, power-law interactions).

### AMS — Adaptive Method Selector

Evaluates both candidates via 3-fold cross-validation using AICc scored on the **original y scale** (so APS and MAPS are directly comparable). Selects MAPS only when its AICc is meaningfully lower (ΔAICc ≥ 2).

---

## Truth Alignment

The synthetic generator stores exact DGP parameters in:

```python
feature_info["true_params"]
```

The helper function computes true local marginal effects at the sample mean:

```python
true_local_marginals_from_feature_info(
    feature_info,
    X_train,
    return_space="auto"   # "original" for APS, "log" for MAPS
)
```

This enables honest coefficient-recovery evaluation — the model's estimated marginals are compared against analytically derived ground truth, not a proxy.

---

## Key Metrics

| Metric | What It Measures |
|--------|-----------------|
| R² | Predictive accuracy vs. RF and NN baselines |
| Gap | AMS R² minus best black-box R² |
| Cosine similarity | Direction agreement between β̂ and β★ |
| Sign\* | Thresholded sign accuracy (ignores near-zero true effects) |
| Spearman | Rank agreement on absolute effect magnitudes |
| **AII** | `√(max(0,cos) × mean(Sign*, Spearman))` — composite interpretability index |

---

## Reproducing Results

Running all experiment blocks reproduces the 288-configuration benchmark used in the paper. Key results:

- **93.75%** champion success rate across configurations
- **96.5%** method selection accuracy
- Mean R² of **0.891** for AMS vs. **0.777** for black-box baselines

The dimensional stress test (cell 56) extends this to p ∈ {5, 10, 20, 40, 80} with k=4 active predictors.

---

## Planned API

A natural extension of this work is a served AMS model. Suggested endpoints:

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/fit` | Train APS/MAPS candidates, store AMS model |
| `POST` | `/predict` | Return predictions for new inputs |
| `POST` | `/marginals` | Return local marginal effects at a reference point |
| `GET` | `/health` | Service status |

Model export/import and deterministic seeding are straightforward additions.

---

## Citation

```bibtex
@article{Fulton_2026_AMS,
  title   = {Adaptive Method Selection with Additive and Multiplicative Polynomial Surrogates},
  author  = {Fulton, Lawrence and collaborators},
  year    = {2026},
  note    = {Manuscript in preparation}
}
```

---

## Hardware Notes

- Runs on CPU without modification
- GPU acceleration engages automatically when CuPy/RAPIDS/PyTorch-CUDA are installed
- Large experiments (288 configurations) benefit significantly from GPU memory; an RTX 5080 or equivalent is recommended

---

*For questions, issues, or collaboration inquiries, open a GitHub issue.*
