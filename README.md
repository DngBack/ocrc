# OSCRC

**O**nline **S**elective **C**onformal **R**isk **C**ontrol for streaming classification: abstain online, calibrate prediction sets on **exchangeability-aware** subsets of past accepted points, and optionally monitor drift (martingale + safe mode).

## Requirements

- Python 3.10+ recommended  
- See [`requirements.txt`](requirements.txt) (PyTorch, torchvision, numpy, pandas, PyYAML, matplotlib, scikit-learn, pytest, tqdm).

## Environment

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Do **not** run the venv `activate` script with `python`; it is a shell script (`source .venv/bin/activate`).

## Reproducibility

### Single seed (train → stream → tables & figures)

```bash
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

# Example: synthetic benchmark (edit configs/synthetic.yaml for seed, drift_mode, etc.)
python scripts/train_base.py --config configs/synthetic.yaml
python scripts/run_stream.py --config configs/synthetic.yaml --method all

python scripts/export_paper_tables.py --input_dir outputs --out_dir paper_assets/tables --alpha 0.1
python scripts/export_paper_figures.py --input_dir outputs --out_dir paper_assets/figures --alpha 0.1
```

- **Checkpoints & logs** go under `outputs/<experiment_name>/` (see `experiment_name` and `paths.output_root` in each YAML).
- Each method writes `outputs/<experiment_name>/<method>/stream_log.csv` plus `config_snapshot.yaml`.
- **Tables:** `paper_assets/tables/main_results.csv`, `subset_calibration_stats.csv`, and `regime_summaries/`.
- **Figures:** PNGs under `paper_assets/figures/` (rolling risk with regime shading, acceptance MA, subset/ESS, risk–acceptance frontier, alarms).

Other bundled configs: [`configs/cifar10c.yaml`](configs/cifar10c.yaml), [`configs/electricity.yaml`](configs/electricity.yaml), [`configs/synthetic_covariate.yaml`](configs/synthetic_covariate.yaml), [`configs/synthetic_selection_stress.yaml`](configs/synthetic_selection_stress.yaml). Train with the same config before `run_stream`.

### Multiple seeds + bootstrap uncertainty

```bash
python scripts/run_multi_seed.py --config configs/synthetic.yaml --seeds 0,1,2,3,4
python scripts/aggregate_seed_results.py --input_dir outputs --out_dir outputs/_aggregated --alpha 0.1
```

Then re-run export over the full `outputs/` tree if you want tables/figures that include all seed runs:

```bash
python scripts/export_paper_tables.py --input_dir outputs --out_dir paper_assets/tables --alpha 0.1
python scripts/export_paper_figures.py --input_dir outputs --out_dir paper_assets/figures --alpha 0.1
```

`aggregate_seed_results.py` writes **`aggregated_by_seed.csv`** (mean, std, and **95% bootstrap CI** for key metrics per base experiment and method) and **`per_seed_metrics.csv`**.

### Reproducibility checklist (paper / supplement)

| Item | How |
|------|-----|
| Random seed | `seed` in each YAML; `oscrc/utils/repro.set_seed` in train/stream scripts |
| Config snapshot | Copied next to each `stream_log.csv` as `config_snapshot.yaml` |
| Git / versions | Record `git rev-parse HEAD`, `python --version`, `pip freeze` (or lockfile) in the appendix |
| CIFAR / Electricity notes | CIFAR stream is a **scheduled corruption proxy** on CIFAR-10 (see `oscrc/data/cifar10c_stream.py`). Electricity uses OpenML id 151 with a **synthetic fallback** if download fails (`oscrc/data/electricity_stream.py`). |

### Tests

```bash
source .venv/bin/activate
pytest
```

## Documentation

- **[Experimental section draft](docs/EXPERIMENTAL_SECTION_DRAFT.md)** — methods, metrics, benchmarks, threats to validity, and one-liner reproduce commands aligned with the code.

## Layout (high level)

| Path | Role |
|------|------|
| `oscrc/data/` | Stream builders (synthetic, CIFAR-style, electricity) |
| `oscrc/models/` | Tabular MLP, CIFAR ResNet, predictor wrapper |
| `oscrc/selectors/` | Score-based accept / abstain + η scheduler |
| `oscrc/prediction_sets/` | Class-threshold sets + loss |
| `oscrc/calibration/` | Online CRC, subset policies |
| `oscrc/monitoring/` | Martingale, drift alarm, safe mode |
| `oscrc/metrics/` | Selective metrics, AUGRC, recovery |
| `oscrc/engine/` | CSV logging, stream runner |
| `oscrc/analysis/` | Tables, figures, bootstrap CI, regime summaries |
| `scripts/` | `train_base`, `run_stream`, multi-seed, aggregate, export |

## License

See [LICENSE](LICENSE).
