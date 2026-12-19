# Generative GeoAI Digital Twin for Evaluating Nature-Based Flood Adaptation under Uncertainty

## Research Overview

This repository builds a compact, fully reproducible digital twin of a 3.84 km x 3.84 km
coastal-riverine basin (128 x 128 cells at 30 m). A physics-based 2D diffusive-wave
solver acts as the teacher. A conditional diffusion model learns to generate ensembles
of peak flood depth for any storm and Nature-based Solution (NbS) strategy. The twin is
then used to:

- quantify uncertainty (CRPS, Brier score, prediction-interval coverage, reliability),
- test counterfactual fidelity (does the twin reproduce the simulator's NbS effect?),
- rank NbS strategies by expected loss, tail risk (CVaR 95) and benefit-cost ratio,
- explain predictions with Integrated Gradients,
- support decisions through an interactive Streamlit app.

The NbS strategies are `baseline`, `mangrove_buffer`, `wetland_detention` and
`hybrid_nbs`, costing 0, 12, 18 and 26 M USD.

## 7-Block Architecture Mapping

| Block | Purpose | Main files | Outputs |
|---|---|---|---|
| B1 | Terrain, derived features and exposure | `src/data/download_data.py`, `src/data/exposure.py` | `data/raw/base_terrain.npz`, `data/processed/exposure.npz` |
| B2 | NbS parameterization and hydrodynamic teacher | `src/data/nbs_params.py`, `src/data/hydro_simulator.py`, `src/data/build_dataset.py` | `dataset.npz`, `metadata.csv`, `splits.json` |
| B3 | Conditioning pipeline, metrics, U-Net baseline | `src/data/dataset.py`, `src/evaluation/metrics.py`, `src/models/unet_baseline.py`, `src/training/train_unet.py` | `norm_stats.json`, `unet_baseline.pt`, `unet_test_metrics.json` |
| B4 | Physics-guided conditional diffusion twin and ablation | `src/training/physics_loss.py`, `src/models/diffusion_twin.py`, `src/training/train_diffusion.py` | `diffusion_phys.pt`, `diffusion_std.pt`, `diffusion_*_test_metrics.json` |
| B5 | Uncertainty and counterfactual validation | `src/evaluation/uq_metrics.py`, `src/evaluation/counterfactual_eval.py`, `src/evaluation/run_uq_counterfactual.py` | `test_ensembles.npz`, `uq_metrics.json`, `counterfactual_metrics.json` |
| B6 | Damage modelling and CVaR 95 Pareto ranking | `src/evaluation/risk_optimizer.py`, `src/evaluation/run_risk_optimizer.py` | `nbs_ranking.csv`, `loss_distributions.npz` |
| B7 | XAI, paper artifacts, DSS, pipeline runner | `src/evaluation/xai_attribution.py`, `src/evaluation/generate_paper_artifacts.py`, `app/dss_app.py`, `run_pipeline.py` | `xai_*`, `benchmark_table.*`, 5 figures |

All settings live in `config.yaml`. Paths in that file are relative to its folder.

## Fixed 9-Channel Tensor Contract

Every sample is an input `X` of shape `(9, 128, 128)` and a target `Y` of shape
`(1, 128, 128)`, both float32.

| Channel | Name | Unit |
|---|---|---|
| 0 | `dem` (bare-earth elevation) | m |
| 1 | `slope` | m/m |
| 2 | `hand` (height above nearest drainage) | m |
| 3 | `mannings_n` | - |
| 4 | `infiltration_storage` | mm |
| 5 | `nbs_mask` (0 unchanged, 1 intervention) | - |
| 6 | `peak_rain_mm_hr` (broadcast) | mm/hr |
| 7 | `duration_hr` (broadcast) | hr |
| 8 | `storm_surge_m` (broadcast) | m |
| Y | `max_flood_depth_m` | m |

Inputs are standardized with training-split statistics only. The `nbs_mask` channel is
kept raw. Targets are scaled by `y_scale = max(p99.5(Y_train), 1)`.

## Installation

The project needs Python 3.11. A CUDA GPU is recommended; it was developed on an RTX 3060
Laptop GPU with 6 GB of memory.

```bash
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Install the CUDA build of PyTorch first. Installing the requirements afterwards then
keeps the GPU build. `diffusers` is pinned below 0.36 because newer releases need
torch 2.6 or later.

To check that the GPU is visible:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

On Windows, Task Manager can hide CUDA load. Use `nvidia-smi -l 1` to watch GPU use
while training.

## Smoke-Test Verification Command

The smoke test runs the whole pipeline at reduced size (12 storms, 2 epochs, 4-member
ensembles) in under 5 minutes:

```bash
python run_pipeline.py --mode smoke --device auto
python -m pytest tests -v
```

The smoke run overwrites `data/` and `outputs/`. To keep full results, pass a copy of
`config.yaml` with different `paths` through `--config`.

## Full Paper Reproduction Commands

To run everything in one go (about 35 minutes on an RTX 3060 Laptop GPU):

```bash
python run_pipeline.py --mode full --device auto
```

Or run stage by stage. Run only one GPU job at a time: two concurrent jobs overflow
6 GB of VRAM and slow down sharply.

```bash
python -m src.data.download_data                      # B1 terrain (add --try-hf-dem to try a real DEM)
python -m src.data.exposure                           # B1 exposure
python -m src.data.build_dataset --device auto        # B2: 125 storms x 4 NbS = 500 scenarios
python -m src.training.train_unet --device auto       # B3: 40 epochs
python -m src.training.train_diffusion --device auto                    # B4 physics-guided
python -m src.training.train_diffusion --no-physics-loss --device auto  # B4 standard ablation
python -m src.evaluation.run_uq_counterfactual --device auto            # B5 (add --use-cache to reuse ensembles)
python -m src.evaluation.run_risk_optimizer                             # B6
python -m src.evaluation.xai_attribution --device auto                  # B7 XAI
python -m src.evaluation.generate_paper_artifacts                       # B7 table and figures
```

Reference results from one full run (72 test scenarios from 18 unseen storms):

| Model | RMSE (m) | CSI 0.1 m | Volume bias | PICP 90 | 20 runs per scenario |
|---|---|---|---|---|---|
| Hydrodynamic simulator | reference | reference | reference | - | 10.6 s |
| Deterministic U-Net | 0.057 | 0.903 | +0.7% | - | 0.06 s |
| Standard diffusion | 0.178 | 0.796 | -12.3% | 0.36 | 3.1 s |
| Physics-guided diffusion | 0.220 | 0.848 | -13.0% | 0.71 | 2.6 s |

Run-to-run variation of the diffusion models is substantial. Identical code with the
same seed gave a physics-guided RMSE of 0.16 m in one run and 0.22 m in another, because
some CUDA kernels accumulate in a non-deterministic order.

Implementation notes:

- The diffusion network output is preconditioned as
  `eps_hat = sqrt(1 - alpha_bar) * y_t + sqrt(alpha_bar) * F`. The loss stays
  `MSE(eps_hat, eps)`. This keeps the one-step depth estimate stable at high noise.
- DDIM uses leading timestep spacing.

## Generated Artifacts and Figures Index

| Path | Content |
|---|---|
| `outputs/models/norm_stats.json` | training-split normalization statistics |
| `outputs/models/unet_baseline.pt` | deterministic U-Net checkpoint |
| `outputs/models/diffusion_phys.pt`, `diffusion_std.pt` | diffusion twin checkpoints |
| `outputs/metrics/*_test_metrics.json` | per-model test metrics and training history |
| `outputs/metrics/test_ensembles.npz` | cached 20-member test ensembles for both diffusion models |
| `outputs/metrics/uq_metrics.json` | CRPS, Brier, PICP, MPIW and reliability curves |
| `outputs/metrics/counterfactual_metrics.json` | NbS delta fidelity per strategy and overall |
| `outputs/metrics/nbs_ranking.csv` | expected loss, CVaR 95, BCR and Pareto flag per strategy |
| `outputs/metrics/loss_distributions.npz` | per-strategy loss realizations (twin and simulator) |
| `outputs/metrics/xai_channel_importance.csv`, `xai_maps.npz` | Integrated Gradients importance and maps |
| `outputs/metrics/benchmark_table.csv`, `benchmark_table.tex` | unified benchmark (LaTeX booktabs) |
| `outputs/figures/fig1_counterfactual_comparison.png` | strategy depth maps and true vs predicted depth reduction |
| `outputs/figures/fig2_uncertainty_exceedance.png` | mean, spread, exceedance probability and reliability |
| `outputs/figures/fig3_cvar_pareto_ranking.png` | cost vs CVaR 95 Pareto frontier and BCR |
| `outputs/figures/fig4_xai_attribution.png` | channel importance and spatial attribution |
| `outputs/figures/fig5_speedup_benchmark.png` | log-scale runtime for 20 realizations |

## Streamlit DSS Launch Command

```bash
streamlit run app/dss_app.py
```

The app loads trained artifacts only; it never trains. Choose a held-out test storm, a
rainfall multiplier (0.7 to 1.5), a surge offset (-0.5 to +1.0 m), an NbS strategy and
the ensemble size, then press Run scenario. It shows peak depth, flooded area, expected
loss, CVaR 95 and avoided loss, along with maps of mean depth, savings against the
baseline and P(h > 0.3 m), and the strategy ranking table. Tests call the same engine
headlessly through `run_dss_inference`.

## Tests

```bash
python -m pytest tests -v
```

`tests/test_module1.py` to `tests/test_module7.py` cover one block each. Tests that
train models write to temporary folders and never touch `data/` or `outputs/`.
