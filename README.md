# SHILA Explainer

**SHILA**: Hard-Label Ensemble Conflict Attribution — a probability-free,
model-agnostic explainer for heterogeneous ensembles of black-box binary
classifiers.

## Installation

```bash
pip install git+https://github.com/YOUR_USERNAME/shila-explainer.git
```

## Quick start

```python
from shila_explainer import SHILAExplainer

explainer = SHILAExplainer(
    models={"LogReg": m1.predict, "RF": m2.predict, "SVM": m3.predict},
    background_data=X_train,
    feature_names=[f"F{i}" for i in range(X_train.shape[1])],
    sampling_strategy="interventional",
    n_bg_samples=32,
    tau_conf=0.15,
    random_state=42,
)

results = explainer.explain_dataset(X_test, method="auto")
explainer.plot_dashboard(results, save_path="shila_dashboard.png")
```

## Features

- Stage 1: probability-free XOR conflict detection (Eqs. 1–5)
- Stage 2: dual-channel Banzhaf-XOR attribution (Eqs. 6–18)
- Exact enumeration + Monte-Carlo estimation (auto-switch)
- Interventional and conditional Gaussian background sampling
- Perturbation-based faithfulness validation (Eqs. 27–28)
- Built-in 6-panel diagnostic dashboard

## License

MIT