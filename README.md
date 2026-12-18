# Tugas 3 Natural Language Processing
## Eksplorasi dan Perbandingan LSTM vs IndoBERT (Transformer) untuk Klasifikasi Teks Bahasa Indonesia

Repositori ini berisi implementasi modular, hasil eksperimen terstruktur, uji statistik berpasangan, benchmark komputasi, visualisasi, laporan teknis, dan materi presentasi untuk **Tugas 3 Mata Kuliah Natural Language Processing (Semester 5)**.

---

## 1. Tujuan Proyek
Memahami secara mendalam perbedaan mekanisme, perilaku konvergensi, sensitivitas hyperparameter, efektivitas pada kondisi data terbatas (*low-resource*), serta *trade-off* antara performa klasifikasi dan biaya komputasi dari dua paradigma *deep learning* teks:
1. **LSTM (*Long Short-Term Memory*):** Dilatih dari awal (*from scratch*) menggunakan tokenisasi kata berbasis regex.
2. **IndoBERT (`indobenchmark/indobert-base-p1`):** Model Transformer *encoder* hasil *pretraining* pada korpus Indo4B (~4 miliar kata) yang di-*fine-tune* menggunakan tokenisasi subword WordPiece.

---

## 2. Dataset dan Sumber Data
- **Dataset Utama:** [`sepidmnorozy/Indonesian_sentiment`](https://huggingface.co/datasets/sepidmnorozy/Indonesian_sentiment) (dibaca secara *read-only* dari `../Tugas2/datasets/sentiment_id/`).
  - `train.csv`: **7.926** sampel (5.129 Positif / 2.797 Negatif — 64,71% Positif)
  - `dev.csv`: **1.132** sampel (723 Positif / 409 Negatif — 63,87% Positif)
  - `test.csv`: **2.266** sampel (1.467 Positif / 799 Negatif — 64,74% Positif)
- **Keputusan Metodologis Terkait `IndoSum`:** Dataset `joshuasiagian/indosum` dari Tugas 2 (`dev.00.jsonl`, 750 artikel berita) hanya memuat kolom `paragraph` dan `summary` tanpa kolom `category` maupun label klasifikasi. Oleh karena itu, `IndoSum` tidak dipaksakan untuk tugas klasifikasi dan eksperimen difokuskan sepenuhnya pada `Indonesian_sentiment`.

---

## 3. Struktur Direktori Aktual
```text
Tugas3/
├── README.md                          # Dokumentasi proyek dan panduan replikasi
├── requirements.txt                   # Daftar dependensi Python terverifikasi
├── configs/
│   └── experiments.json               # Konfigurasi 13 eksperimen LSTM & 8 eksperimen IndoBERT
├── src/
│   ├── __init__.py
│   ├── utils.py                       # Seed deterministik, SHA-256 dataset, I/O JSON & CSV
│   ├── data.py                        # Pemuatan read-only dataset & stratified subsampling (O1)
│   ├── preprocess_lstm.py             # Tokenisasi regex, vocab train-only, dataset LSTM
│   ├── preprocess_indobert.py         # Wrapper WordPiece tokenizer & dynamic padding collator
│   ├── models_lstm.py                 # Arsitektur LSTMClassifier (packed sequence + explicit dropout)
│   ├── metrics.py                     # Accuracy, Macro/Weighted F1, Paired Bootstrap CI, McNemar
│   ├── timing.py                      # Timer sinkron-CUDA & pemantau NVML/RAM
│   └── trainer.py                     # Loop training & validasi terpadu (seleksi via dev.csv)
├── scripts/
│   ├── 00_check_env.py                # Pengecekan GPU, CUDA, BF16/FP16, RAM, & hash dataset
│   ├── 01_eda.py                      # Analisis distribusi kelas & truncation rate per tokenizer
│   ├── 02_vram_probe.py               # Simulasi VRAM (forward+backward+step) & benchmark 1 epoch
│   ├── 03_run_lstm.py                 # Runner 13 konfigurasi LSTM × 3 seed pada train/dev
│   ├── 04_run_indobert.py             # Runner IndoBERT per sub-proses terisolasi & BS benchmark
│   ├── 05_final_test_eval.py          # Evaluasi final test.csv, O1 low-resource, O3 inferensi
│   └── 06_plot_and_tables.py          # Generator 8 grafik PNG & tabel master_comparison.csv
├── results/
│   ├── environment.json               # Snapshot perangkat keras & versi paket
│   ├── vram_probe.json                # Hasil simulasi VRAM & 1 epoch benchmark P0
│   ├── eda/                           # eda_summary.json & truncation_rates.csv
│   ├── runs/                          # 55 folder run (39 LSTM + 16 IndoBERT) lengkap
│   ├── final_test/                    # final_test_report.json, test_predictions.csv, O1, O3
│   ├── summary/                       # Tabel CSV/JSON kompilasi seluruh eksperimen
│   └── figures/                       # 8 grafik visualisasi PNG (01_*.png s.d. 08_*.png)
└── reports/
    ├── materi_presentasi.md           # Konten slide PPT + catatan pembicara (speaker notes)
    └── laporan_teknis.md              # Laporan teknis akademik lengkap (P0–P5)
```

---

## 4. Lingkungan Komputasi & Instalasi Dependensi
Eksperimen dijalankan pada mesin dengan spesifikasi aktual (`results/environment.json`):
- **OS & Python:** Windows 11, Python `3.12.10`
- **CPU & RAM:** Intel Core i5-12450HX (benchmark CPU memakai `torch.get_num_threads() = 8`), RAM `11,78 GB`
- **GPU:** NVIDIA GeForce RTX 2050 Laptop GPU (`4,0 GB` VRAM, Compute Capability `8.6` Ampere, mendukung **`bfloat16`** & `fp16`, CUDA `12.8`, cuDNN `91900`)

**Instalasi Dependensi:**
```powershell
pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

---

## 5. Cara Menjalankan Skrip Secara Bertahap
Jalankan seluruh perintah dari direktori `Tugas/Tugas3/`:

1. **Verifikasi Environment, EDA, & VRAM Probe (Tahap P0–P1):**
   ```powershell
   python scripts/00_check_env.py
   python scripts/01_eda.py
   python scripts/02_vram_probe.py
   ```
2. **Eksperimen LSTM pada `train`/`dev` (Tahap P2 — 39 Run):**
   ```powershell
   # Smoke test 1 konfigurasi, 1 seed:
   python scripts/03_run_lstm.py --exp-id L0 --seeds 42
   # Antrean penuh (melewati run yang sudah selesai):
   python scripts/03_run_lstm.py --skip-existing
   ```
3. **Eksperimen IndoBERT pada `train`/`dev` (Tahap P3–P4 — Sub-proses Terisolasi):**
   ```powershell
   # Smoke test & micro-benchmark batch fisik (4, 8, 16):
   python scripts/04_run_indobert.py --smoke-test
   python scripts/04_run_indobert.py --bs-benchmark
   # Baseline B0 (3 seed):
   python scripts/04_run_indobert.py --exp-id B0 --skip-existing
   # Variasi + konfirmasi +2 seed otomatis jika mengalahkan B0__seed42 (95.8826%):
   python scripts/04_run_indobert.py --auto-confirm --skip-existing
   ```
4. **Evaluasi Final `test.csv`, Low-Resource `O1`, & Inference `O3` (Tahap P5):**
   ```powershell
   # Smoke test pemuatan checkpoint:
   python scripts/05_final_test_eval.py --smoke-test
   # Eksekusi penuh P5:
   python scripts/05_final_test_eval.py
   # Atau menjalankan ulang hanya benchmark inferensi O3:
   python scripts/05_final_test_eval.py --only-o3
   ```
5. **Pembuatan Grafik & Tabel Ringkasan:**
   ```powershell
   python scripts/06_plot_and_tables.py
   ```

---

## 6. Lokasi Hasil & Ringkasan Hasil Akhir
- **Ringkasan Tabel:** `results/summary/master_comparison.csv`, `lstm_val_summary.csv`, `indobert_val_summary.csv`, `indobert_bs_benchmark.csv`, `low_resource_summary.csv`, dan `inference_benchmark.csv`.
- **Laporan & Prediksi Test:** `results/final_test/final_test_report.json` dan `results/final_test/test_predictions.csv`.
- **Visualisasi:** `results/figures/01_dataset_and_truncation.png` s.d. `08_inference_latency_gpu_cpu.png`.

| Model / Konfigurasi | Test Macro F1 (3 Seed) | Test Accuracy (3 Seed) | Avg Train Time | GPU E2E (`bs=64`) | CPU E2E (`bs=1`) |
|---|---:|---:|---:|---:|---:|
| **Majority Class Baseline** | 39,30% | 64,74% | 0,00 s | — | — |
| **TF-IDF (1-2 gram) + LogReg** | 90,31% | 91,22% | 0,99 s | — | — |
| **LSTM `L-best` (`L-LR2`, 7.9k)** | 90,99% ± 0,62% | 91,92% ± 0,54% | 53,82 s | **0,0668 ms/samp** | **1,2173 ms/samp** |
| **IndoBERT `B-best` (`B-WD1`, 7.9k)** | **95,00% ± 0,22%** | **95,45% ± 0,19%** | 650,11 s | 2,1811 ms/samp | 43,0735 ms/samp |
| **LSTM Low-Resource (`O1`, 2k)** | 86,98% ± 0,26% | 88,26% ± 0,16% | 14,38 s | — | — |
| **IndoBERT Low-Resource (`O1`, 2k)** | **94,33% ± 0,33%** | **94,85% ± 0,22%** | 203,64 s | — | — |

- **Uji Statistik Berpasangan (`Ensemble 3-Seed` pada `test.csv`):** IndoBERT unggul **+3,55 poin Macro F1** (`95,40%` vs `91,85%`) dengan *95% Paired Bootstrap CI* `[+2,41%, +4,67%]` dan Uji McNemar $p = 1{,}13 \times 10^{-8}$ ($n_{10}=108$ vs $n_{01}=38$).
