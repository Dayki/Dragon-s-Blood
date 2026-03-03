# Dragon's Blood – Cosmological Model Framework

A simplified, modular framework for **nonlinear density clustering** in a
flat ΛCDM universe.  The library streamlines the governing equations,
implements cross-scale gravitational mode coupling, and optimises baryonic
feedback dynamics for testing emergent physical structures such as **S₈**.

---

## Features

| Module | Responsibility |
|---|---|
| `cosmology.parameters` | Flat-ΛCDM parameter container (Planck 2018 defaults) |
| `cosmology.density` | Linear growth factor · BBKS transfer function · Halofit-style nonlinear power spectrum |
| `cosmology.coupling` | Cross-scale mode coupling (F₂ kernel · squeezed bispectrum · mode-coupling matrix) |
| `cosmology.feedback` | Baryonic feedback suppression / boost of the matter power spectrum |
| `cosmology.observables` | σ₈ · S₈ · weak-lensing convergence power spectrum C_ℓ |
| `cosmology.agent` | Autonomous parameter iteration / refinement (Nelder-Mead optimiser) |

---

## Quick Start

```python
from cosmology import (
    CosmologicalParameters,
    DensityField,
    FeedbackDynamics,
    Observables,
    ParameterAgent,
)

# 1. Set cosmological parameters (Planck 2018 defaults)
params = CosmologicalParameters()

# 2. Build the density field
df = DensityField(params)

# 3. Add baryonic feedback
fb = FeedbackDynamics(params, df, A_baryon=3.13)

# 4. Compute observables
obs = Observables(params, df, feedback=fb)
print(obs.summary())
# {'S8_nonlinear': 0.826, 'S8_feedback': 0.793, ...}

# 5. Run the autonomous agent to match a target S₈
agent = ParameterAgent(
    params=params,
    targets={"S8_fb": 0.76},
    free_params=["sigma_8", "A_baryon"],
)
agent.run(max_iter=200)
print(agent.summary())
```

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Running Tests

```bash
pip install pytest
pytest tests/
```