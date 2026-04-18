# Experimental Section (Draft)

**Working title:** Online Selective Conformal Risk Control for Streaming Systems (OSCRC / OSCAR-CRC)

This document is a *submission-ready draft* of the **Experiments** narrative: it aligns claims in the main pitch with **what the repository implements today** and what remains optional extensions. Paths refer to the `ocrc` codebase at repository root.

---

## 1. Goals and evaluation questions

We study **streaming selective set prediction**: at each time \(t\), the system may **abstain** or **accept**; only on accepted times does it output a **prediction set** \(C_{\lambda_t}(x_t)\) with bounded **selective risk** on accepted points. The experiments are designed to answer:

1. **Regime A (selection breaks naive calibration):** Under an **exchangeable** stream with an **adaptive selector**, does **naive full-history** calibration violate the target risk, while **exchangeability-aware subset policies** (strict / window / weighted) restore stable selective risk?
2. **Regime B (drift):** Under **covariate / concept / recurring** shifts in synthetic data and under **distribution shift** in image and tabular streams, do **windowed** and **weighted** subsets trade off **validity vs. efficiency**? Does **monitoring + safe mode** improve **post-shift recovery**?
3. **Regime C (abrupt change):** Do **martingale-based alarms** align with **regime boundaries** (synthetic `regime_id`), and does **safe mode** reduce **worst-window** selective risk or **time-to-recovery** after a shift?

---

## 2. Task, loss, and operating objective

**Task.** Multi-class **classification with prediction sets** (main) using the **class-threshold** family \(C_\lambda(x)=\{c: p_c(x)\ge \lambda\}\) on softmax outputs (implementation: `oscrc/prediction_sets/class_threshold_set.py`).

**Primary loss (accepted points).** Binary **miss** \(\ell_t = \mathbf{1}\{y_t \notin C_{\lambda_t}(x_t)\}\), reported as **selective risk** \(\hat r_{\mathrm{sel}} = \sum_t a_t \ell_t / \max(1,\sum_t a_t)\) and **generalized risk** \(\frac{1}{T}\sum_t a_t \ell_t\) (implementation: `oscrc/metrics/selective_metrics.py`).

**Selection.** Accept iff selector score \(s_t \ge \eta_t\); \(\eta_t\) is updated online (`oscrc/selectors/threshold_scheduler.py`). Score types: `max_softmax`, `negative_entropy`, `margin`, `atypicality` (config `stream.score_type`).

**Risk calibration.** Target level \(\alpha\) for empirical risk on the **calibration subset** \(I_t\); \(\lambda_t\) is the **largest** \(\lambda\) on a discrete grid with empirical (optionally weighted) risk \(\le \alpha\) (implementation: `oscrc/calibration/online_crc.py`).

---

## 3. Methods and baselines

All methods share the **same frozen backbone** after offline training; only **selection**, **subset policy**, **\(\lambda_t\) rule**, and **monitor** differ.

| Method | Description (implementation) |
|--------|--------------------------------|
| **Naive** | Full accepted history for calibration (`online_crc` + `subset` = all indices). |
| **Rolling-window** | Last \(W\) accepted points (`oscrc/calibration/subset_policy_window.py`). |
| **Strict** | Score-bin + safe-mode matching; fallback to window if too small (`subset_policy_strict.py`). |
| **Weighted** | All history with recency × score-similarity weights (`subset_policy_weighted.py`). |
| **Weighted + monitor** | Weighted subset + conformal **p-value** → **power martingale** + **drift alarm** + **safe mode** (`oscrc/monitoring/*`, `stream_runner.py`). |
| **Oracle regime** (diagnostic / appendix) | Calibration restricted to **same `regime_id`** as current step when possible (`subset_policy_oracle.py`). |
| **ACI-style** | Adaptive effective \(\alpha\) from rolling selective loss on a window (`aci_style` + `stream.aci_gamma`, `aci_window`). |
| **No-selection** | Always accept; CRC uses **window** subset for stability (`no_selection` in `scripts/run_stream.py`). |

**Script.** `python scripts/run_stream.py --config <yaml> --method all` runs the full panel (`scripts/run_stream.py`, constant `ALL_METHODS`).

**Positioning vs. external baselines.** CAP, full online selective conformal reproductions, and LORD-CI are **cited and discussed** in Related Work; **full reimplementation** is out of scope for the code bundle unless added later—the implemented panel is **internal baselines** that isolate **subset policy** and **monitoring**.

---

## 4. Datasets and streams

### 4.1 Synthetic (primary controlled benchmark)

**Purpose.** Controlled **regime_id**, **shift type**, and **selector stress** (`oscrc/data/synthetic_stream.py`).

**Modes (`data.drift_mode`).** `full`, `covariate`, `concept`, `recurring`, `selection_stress` (see `configs/synthetic.yaml`, `configs/synthetic_covariate.yaml`, `configs/synthetic_selection_stress.yaml`).

**Splits.** Offline train / calib / stream; warm-start buffer seeds all calib points with `regime_id=0` for oracle-compatible matching.

### 4.2 CIFAR-10–style corruption stream (image shift)

**Purpose.** High-dimensional inputs with **block-wise** increasing corruption severity (proxy for common-corruption streams).

**Implementation.** `oscrc/data/cifar10c_stream.py` + `configs/cifar10c.yaml`; backbone `oscrc/models/image_resnet.py`. **Note for paper:** current loader is a **scheduled corruption proxy** on CIFAR-10 (not the official Hendrycks `.npy` archive). The draft should state this explicitly or upgrade the loader in a revision.

### 4.3 Electricity (tabular temporal stream)

**Purpose.** Real **ordered** stream, weak supervision of temporal dependence.

**Implementation.** `oscrc/data/electricity_stream.py` (OpenML id 151 with **fallback** synthetic tabular if download fails) + `configs/electricity.yaml`; backbone `TabularMLP`.

---

## 5. Training protocol

- **Synthetic / Electricity:** `python scripts/train_base.py --config configs/synthetic.yaml` (or `electricity.yaml`).
- **CIFAR:** `python scripts/train_base.py --config configs/cifar10c.yaml`.

Checkpoints and `meta.json` live under `outputs/<experiment_name>/` (see `scripts/train_base.py`). **No online weight updates** during streaming.

---

## 6. Streaming protocol

1. **Warm-start:** push calibration \((x,y)\) through the model; by default **force-accept** calib rows into the calibration history (`StreamRunner.warm_start`).
2. **Online loop:** for each stream step: predict → select → (if accept) build \(I_t\) → choose \(\lambda_t\) → set → loss → update \(\eta_t\), martingale, alarm, safe mode → append accepted point to history with **`regime_id`**.
3. **Logging:** per-step CSV schema in `oscrc/engine/logger.py` (`LOG_COLUMNS`), including subset diagnostics (`subset_size`, `ess`, recency/similarity summaries, `alpha_effective` for ACI-style).

---

## 7. Metrics

Reported **per run** via `summarize_stream` and aggregated **across seeds** with **bootstrap 95% CI** (`scripts/aggregate_seed_results.py`).

| Metric | Definition / use |
|--------|------------------|
| Selective risk | On accepted points, \(\sum a_t \ell_t / \sum a_t\). |
| Acceptance rate | \(\frac{1}{T}\sum a_t\). |
| Generalized risk | \(\frac{1}{T}\sum a_t \ell_t\). |
| Avg. set size | Mean \(\lvert C_{\lambda_t}\rvert\) on accepts. |
| Window violation rate | Fraction of rolling windows with selective risk \(> \alpha + \varepsilon\) (configurable in code). |
| **AUGRC** | Multi-threshold summary over selector scores (`oscrc/metrics/augrc.py`). |
| **Recovery** | Post–regime-change delay until rolling selective risk stabilizes below \(\alpha+\varepsilon\) (`oscrc/metrics/recovery.py`). |
| Alarm rate | From logged `alarm` flags. |

**Calibration subset diagnostics (subset contribution).** Per-method aggregates: average subset size, ESS, fallback rate, average recency/similarity, weight concentration — exported in `subset_calibration_stats.csv` via `oscrc/analysis/make_tables.py`.

**Regime-wise tables.** `regime_summaries/regime_<method>.csv` (selective risk, acceptance, set size, alarms per `regime_id`).

---

## 8. Statistical reporting (uncertainty)

- **Multi-seed:** `python scripts/run_multi_seed.py --config <yaml> --seeds 0,1,2,3,4` writes `outputs/<experiment_name>_seed{k>/...`.
- **Aggregation:** `python scripts/aggregate_seed_results.py --input_dir outputs --out_dir outputs/_aggregated` produces `aggregated_by_seed.csv` (mean, std, bootstrap CI per `(base_experiment, method)`).

**Paper text suggestion:** “We report **mean ± std** over seeds and **95% bootstrap confidence intervals** for the mean (2000 resamples), unless noted.”

---

## 9. Figures and tables (mapping to repo outputs)

**Tables (from logs, no manual copy).**

- **Main results:** `export_paper_tables.py` → `main_results.csv`.
- **Subset statistics:** `subset_calibration_stats.csv`.
- **Regime breakdown:** `regime_summaries/*.csv`.

**Figures (`export_paper_figures.py` / `make_figures.py`).**

- Rolling **selective risk** with **regime shading** (`rolling_risk_regime_*.png`).
- **Acceptance** moving average with regime shading (`acceptance_ma_regime_*.png`).
- **Subset size / ESS** over time (`subset_ess_*.png`).
- **Risk–acceptance frontier** (post-hoc threshold sweep on logged scores) (`frontier_*.png`).
- **Alarm timeline** where applicable (`alarm_timeline_*.png`).

---

## 10. Ablations (paper checklist)

1. **Subset policy:** strict vs. window vs. weighted (same \(\alpha\), same selector).
2. **Monitor:** weighted vs. weighted+monitor on drift-heavy streams.
3. **Selector score:** `max_softmax` vs. `entropy` vs. `margin` vs. `atypicality` (YAML only).
4. **Synthetic drift mode:** covariate-only vs. concept vs. recurring vs. stress.
5. **Sensitivity:** \(W\), weighted decay, alarm threshold, safe-mode caps (config sweeps + `aggregate_seed_results`).

---

## 11. Computational cost

Log wall-clock per run externally (e.g. `/usr/bin/time -v`) or extend the logger with optional timing—**not yet** a first-class CSV column. For the draft: report **approximate** train time (GPU/CPU), stream throughput, and **mean subset size / ESS** as efficiency proxies (already in logs).

---

## 12. Reproducibility

- **Seeds:** YAML `seed` + `oscrc/utils/repro.py` (`set_seed` in `train_base` / `run_stream`).
- **Configs:** versioned snapshots copied next to each `stream_log.csv` (`config_snapshot.yaml`).
- **Versioning:** record `git commit`, Python/torch versions, and dataset checksums in an appendix table (manual one-time capture).

---

## 13. Threats to validity (for Discussion)

1. **CIFAR-10-C proxy** vs. official corruption files — may affect comparability to prior robustness papers; mitigate by stating clearly and/or upgrading loader.
2. **Electricity fallback** if OpenML fails — benchmark then becomes synthetic; mitigate by pinning downloads and logging `meta.json` data source.
3. **Discrete \(\lambda\) grid** — introduces discretization slack vs. continuous CRC statements.
4. **Martingale / p-value construction** is a **simplified** monitoring signal vs. full conformal test literature — position as **practical alarm** with formal proposition deferred or appendix-only.

---

## 14. Command checklist (reproducible one-liners)

```bash
# env
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

# single-seed pipeline (example: synthetic)
python scripts/train_base.py --config configs/synthetic.yaml
python scripts/run_stream.py --config configs/synthetic.yaml --method all
python scripts/export_paper_tables.py --input_dir outputs --out_dir paper_assets/tables --alpha 0.1
python scripts/export_paper_figures.py --input_dir outputs --out_dir paper_assets/figures --alpha 0.1

# multi-seed + CI aggregation
python scripts/run_multi_seed.py --config configs/synthetic.yaml --seeds 0,1,2,3,4
python scripts/aggregate_seed_results.py --input_dir outputs --out_dir outputs/_aggregated --alpha 0.1
```

Repeat with `configs/cifar10c.yaml` and `configs/electricity.yaml` (and optional `synthetic_selection_stress.yaml`) for the full experimental section.

---

## 15. Paragraph-ready “Experimental setup” (paste into paper)

*We evaluate online selective risk control on three streaming benchmarks: (i) a synthetic nonstationary logistic stream with explicit regime labels for shift and recovery analysis; (ii) a CIFAR-10–based corruption schedule simulating gradual distributional shift at test time; and (iii) the Electricity tabular stream in temporal order. In all settings, we train the classifier offline and freeze its weights during evaluation. At each time step, a score-based selector decides abstention; upon acceptance, we form prediction sets via softmax class-thresholding and calibrate the threshold using only a subset of past accepted labeled points. We compare naive full-history calibration to rolling, strict exchangeability-style matching, and weighted recency–similarity subsets, and we augment the weighted policy with a conformal p-value martingale drift alarm and safe-mode recalibration. We report selective risk, acceptance, generalized risk, average set size, window violation rates, AUGRC, and post-shift recovery delays, summarizing randomness over multiple random seeds with bootstrap confidence intervals for the mean.*

---

*End of draft. Revise numbers (\(\alpha\), grids, \(W\)) to match final `configs/*.yaml` before submission.*
