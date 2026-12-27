# Indonesian Sentiment Classification: LSTM vs. IndoBERT

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.11](https://img.shields.io/badge/PyTorch-2.11%20CUDA%2012.8-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/indobenchmark/indobert-base-p1)

A systematic empirical study and compute-performance benchmark comparing a from-scratch **LSTM** against a fine-tuned **IndoBERT** (`indobenchmark/indobert-base-p1`) for Indonesian binary sentiment classification under strict consumer-GPU constraints (4 GB VRAM).

Beyond headline accuracy, this project evaluates **hyperparameter sensitivity** (55 total runs across 3 seeds), **low-resource generalization** (2,000 samples), **negation-handling robustness**, **paired statistical significance**, and **end-to-end GPU/CPU inference latency**.

---

## Key Findings

| Model / Setup | Test Macro F1 (3-Seed) | Test Accuracy (3-Seed) | Avg. Train Time | GPU E2E (`bs=64`) | CPU E2E (`bs=1`) |
|---|---:|---:|---:|---:|---:|
| Majority Class Baseline | 39.30% | 64.74% | 0.00 s | — | — |
| TF-IDF (1–2 gram) + Logistic Regression | 90.31% | 91.22% | 0.99 s | — | — |
| **LSTM `L-best`** (`lr=1e-2`, 7.9k train) | 90.99% ± 0.62% | 91.92% ± 0.54% | 53.82 s | **0.0668 ms/sample** | **1.2173 ms/sample** |
| **IndoBERT `B-best`** (`wd=0.0`, 7.9k train) | **95.00% ± 0.22%** | **95.45% ± 0.19%** | 650.11 s | 2.1811 ms/sample | 43.0735 ms/sample |
| LSTM Low-Resource (`O1`, 2k train) | 86.98% ± 0.26% | 88.26% ± 0.16% | 14.38 s | — | — |
| **IndoBERT Low-Resource** (`O1`, 2k train) | **94.33% ± 0.33%** | **94.85% ± 0.22%** | 203.64 s | — | — |

- **Statistically Significant Accuracy Gain:** On the held-out `test.csv` (3-seed ensemble), IndoBERT outperforms LSTM by **+3.55 Macro F1 points** (`95.40%` vs. `91.85%`), with a 95% Paired Bootstrap CI of `[+2.41%, +4.67%]` and McNemar's test $p = 1.13 \times 10^{-8}$ ($n_{10}=108$ vs. $n_{01}=38$).
- **Low-Resource Resilience:** Reducing training data by ~75% (from 7,926 to 2,000 stratified samples) drops LSTM by **−4.01 F1**, while IndoBERT drops only **−0.67 F1**, widening the gap to **+7.35 F1**.
- **Negation Subgroup (`N = 965` vs. `N = 1,301` non-negation):** Both models degrade on negated sentences, with IndoBERT maintaining a clear lead (`92.92%` vs. `90.71%` Macro F1 on negation; `97.39%` vs. `92.55%` on non-negation).
- **Compute vs. Accuracy Trade-off:** LSTM trains **12× faster** and runs **32.6× faster on GPU** (`bs=64`) and **35.4× faster on CPU** (`bs=1`), making it a strong candidate for strict latency or edge budgets where ~91% Macro F1 is acceptable.

---

## Interactive Benchmark & Inference UI

| Live Inference (Contrast & Negation Comparison) | Empirical Benchmark & Trade-off Dashboard |
| :---: | :---: |
| ![Live Inference UI](docs/indobert-vs-lstm-live-inference.jpg) | ![Benchmark Dashboard UI](docs/indobert-vs-lstm-benchmark-dashboard.jpg) |

---

## Visual Highlights

### Performance Trade-off & Low-Resource Regime
![Final Test Trade-off and Low-Resource Comparison](results/figures/06_final_test_tradeoff_and_o1.png)

### Confusion Matrices & Negation Subgroup Analysis
![Confusion Matrices and Negation Analysis](results/figures/07_confusion_matrices_and_negation.png)

### End-to-End Inference Latency (GPU & CPU)
![Inference Latency Benchmark](results/figures/08_inference_latency_gpu_cpu.png)

---

## Experimental Methodology

- **Strict Test Isolation:** All 13 LSTM configurations (39 runs) and 8 IndoBERT configurations (16 runs) were selected solely on `dev.csv` using **Macro F1** (chosen over Accuracy due to the ~65:35 class imbalance). `test.csv` was evaluated once at the final stage.
- **Consumer-GPU Engineering (4 GB VRAM):** IndoBERT fine-tuning uses `bfloat16` mixed precision, gradient accumulation (`physical_batch_size=8`, `grad_accum=2`), dynamic padding, and isolated subprocess execution per run to prevent CUDA memory fragmentation.
- **Reproducibility:** Deterministic seeding (`42`, `100`, `2026`), SHA-256 dataset integrity verification, and full hardware/package snapshots logged in [`results/environment.json`](results/environment.json).

---

## Dataset

- **Source:** [`sepidmnorozy/Indonesian_sentiment`](https://huggingface.co/datasets/sepidmnorozy/Indonesian_sentiment)
- **Splits:**
  - `train.csv`: **7,926** samples (5,129 Positive / 2,797 Negative — 64.71% Positive)
  - `dev.csv`: **1,132** samples (723 Positive / 409 Negative — 63.87% Positive)
  - `test.csv`: **2,266** samples (1,467 Positive / 799 Negative — 64.74% Positive)

> **Standalone Setup Note:** By default, [`src/utils.py`](src/utils.py) reads `train.csv`, `dev.csv`, and `test.csv` from `../Tugas2/datasets/sentiment_id/`. When running this repository standalone, download the dataset splits from Hugging Face and either place them at that path or update `TUGAS2_DATASETS_DIR` in `src/utils.py`.

---

## Repository Structure

```text
.
├── configs/
│   └── experiments.json           # Hyperparameter grids (13 LSTM + 8 IndoBERT configs)
├── src/
│   ├── utils.py                   # Deterministic seeding, SHA-256 hashing, JSON/CSV I/O
│   ├── data.py                    # Read-only CSV loader & stratified subsampling (O1)
│   ├── preprocess_lstm.py         # Regex tokenizer, train-only vocab, LSTM Dataset
│   ├── preprocess_indobert.py     # WordPiece tokenizer wrapper & dynamic padding collator
│   ├── models_lstm.py             # Packed-sequence LSTMClassifier with explicit dropout
│   ├── metrics.py                 # Macro/Weighted F1, Paired Bootstrap CI, McNemar test
│   ├── timing.py                  # CUDA-synchronized timer & NVML/RAM monitor
│   └── trainer.py                 # Unified training & validation loop
├── scripts/
│   ├── 00_check_env.py            # Hardware, CUDA/BF16, RAM, & dataset SHA-256 check
│   ├── 01_eda.py                  # Class distribution & truncation rate analysis
│   ├── 02_vram_probe.py           # Pre-flight VRAM & 1-epoch throughput probe
│   ├── 03_run_lstm.py             # 13 LSTM configs × 3 seeds runner
│   ├── 04_run_indobert.py         # Isolated subprocess IndoBERT runner & BS benchmark
│   ├── 05_final_test_eval.py      # Final test evaluation, O1 low-resource, O3 latency
│   ├── 06_plot_and_tables.py      # Generates all 8 figures & summary CSVs
│   ├── 07_build_pptx.py           # Programmatic slide deck builder
│   └── 08_demo_interaktif.py      # Interactive CLI sentiment inference demo
├── results/
│   ├── environment.json           # Verified hardware & dependency snapshot
│   ├── vram_probe.json            # VRAM probe & 1-epoch benchmark logs
│   ├── eda/                       # Dataset statistics & truncation tables
│   ├── runs/                      # Full per-run metrics & histories (55 runs)
│   ├── final_test/                # Final test report, predictions, O1 & O3 logs
│   ├── summary/                   # Aggregated comparison tables (CSV/JSON)
│   └── figures/                   # 8 publication-style plots (PNG)
├── reports/
│   ├── laporan_teknis.md          # Full technical report (Indonesian)
│   ├── materi_presentasi.md       # Presentation outline & speaker notes (Indonesian)
│   └── naskah_presentasi_tugas3.md# Presentation script (Indonesian)
├── requirements.txt
└── README.md
```

---

## Quickstart & Reproduction

### 1. Environment Setup
Verified on **Windows 11**, **Python 3.12.10**, **Intel Core i5-12450HX**, **NVIDIA GeForce RTX 2050 Laptop GPU (4 GB VRAM, CUDA 12.8, BF16)**.

```bash
pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

### 2. Run the Pipeline
Execute all scripts from the repository root:

```bash
# 1. Environment check, EDA, and VRAM probe
python scripts/00_check_env.py
python scripts/01_eda.py
python scripts/02_vram_probe.py

# 2. LSTM experiments (39 runs; use --exp-id L0 --seeds 42 for a quick smoke test)
python scripts/03_run_lstm.py --skip-existing

# 3. IndoBERT experiments (isolated subprocesses per run)
python scripts/04_run_indobert.py --bs-benchmark
python scripts/04_run_indobert.py --exp-id B0 --skip-existing
python scripts/04_run_indobert.py --auto-confirm --skip-existing

# 4. Final test evaluation, low-resource (O1), and inference latency benchmark (O3)
python scripts/05_final_test_eval.py

# 5. Regenerate all figures and summary tables
python scripts/06_plot_and_tables.py
```

---

## Detailed Reports

- **Technical Report (Indonesian):** [`reports/laporan_teknis.md`](reports/laporan_teknis.md) — covers architecture choices, hyperparameter ablation analysis, statistical tests, and error analysis.
- **Summary Tables:** [`results/summary/master_comparison.csv`](results/summary/master_comparison.csv), [`results/summary/low_resource_summary.csv`](results/summary/low_resource_summary.csv), and [`results/summary/inference_benchmark.csv`](results/summary/inference_benchmark.csv).

---

## Author

**Muhammad Maulana Adrian** — Computer Science Undergraduate focusing on AI, Machine Learning, and Data Analytics.
