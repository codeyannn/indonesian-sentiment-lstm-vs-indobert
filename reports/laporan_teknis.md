# Laporan Teknis Eksperimen Tugas 3 Natural Language Processing
## Eksplorasi Sistematis dan Perbandingan Arsitektur LSTM vs IndoBERT (Transformer) untuk Klasifikasi Sentimen Teks Bahasa Indonesia

**Penyusun:** Muhammad Maulana Adrian  
**Program Studi:** Ilmu Komputer — Semester 5  
**Lingkungan Komputasi:** NVIDIA GeForce RTX 2050 (4 GB VRAM, Ampere CC 8.6, BF16), Intel Core i5-12450HX, RAM 12 GB  

---

## 1. Pendahuluan
Klasifikasi teks merupakan salah satu tugas fundamental dalam *Natural Language Processing* (NLP) yang menuntut model untuk menangkap makna leksikal, urutan sintaksis, serta relasi kontekstual antarkata seperti negasi dan konjungsi kontras. Pada eksplorasi sebelumnya di Tugas 2, implementasi *Simple Recurrent Neural Network* (SimpleRNN) menunjukkan keterbatasan memori jangka pendek akibat degradasi gradien saat memproses sekuens panjang.

Penelitian eksperimental pada Tugas 3 ini dirancang bukan sekadar untuk membandingkan skor akhir antara dua arsitektur, melainkan untuk membedah secara sistematis **cara kerja internal, perilaku konvergensi, sensitivitas hyperparameter, ketahanan terhadap kelangkaan data (*low-resource*), dan efisiensi biaya komputasi** dari dua paradigma *deep learning*:
1. **LSTM (*Long Short-Term Memory*):** Representasi arsitektur rekuren bergerbang yang dilatih sepenuhnya dari awal (*trained from scratch*) menggunakan tokenisasi kata berbasis regex.
2. **IndoBERT (`indobenchmark/indobert-base-p1`):** Representasi arsitektur *Transformer Encoder* yang telah melalui tahap *pretraining* pada korpus bahasa Indonesia berskala besar (Indo4B) dan disesuaikan melalui *fine-tuning* dengan tokenisasi subword WordPiece.

---

## 2. Landasan Teori: LSTM dan Transformer (IndoBERT)

### 2.1 Long Short-Term Memory (LSTM)
LSTM (Hochreiter & Schmidhuber, 1997) mengatasi masalah *vanishing gradient* pada RNN standar dengan memisahkan jalur memori menjadi *cell state* ($C_t$) yang mengalirkan informasi secara aditif sepanjang waktu, dan *hidden state* ($h_t$) yang dikendalikan oleh tiga gerbang berbasis fungsi aktivasi sigmoid ($\sigma \in [0, 1]$):
- **Forget Gate ($f_t$):** Menentukan porsi informasi dari $C_{t-1}$ yang perlu dipertahankan atau dilupakan.
- **Input Gate ($i_t$) & Kandidat Memori ($\tilde{C}_t$):** Mengatur seberapa besar informasi baru dari masukan $x_t$ (bernilai $[-1, 1]$ via $\tanh$) yang ditambahkan ke *cell state*.
- **Output Gate ($o_t$):** Menyaring informasi dari $C_t$ untuk membentuk *hidden state* baru $h_t = o_t \odot \tanh(C_t)$.

Meskipun memiliki gerbang memori, LSTM tetap memproses token secara **sekuensial dari kiri ke kanan** ($O(T)$ langkah berurutan) dan pada skema pelatihan dari nol seluruh bobot matriks embedding serta gerbang harus dipelajari semata-mata dari data latih tugas target.

### 2.2 Transformer dan IndoBERT
Berbeda dengan LSTM, arsitektur *Transformer Encoder* (Vaswani dkk., 2017; Devlin dkk., 2019) meniadakan pengulangan sekuensial dan menggantinya dengan mekanisme **Multi-Head Bidirectional Self-Attention**:
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$
Setiap token berinteraksi secara langsung dengan seluruh token lain di sisi kiri maupun kanan dalam satu langkah paralel (dengan kompleksitas $O(L^2)$ terhadap panjang sekuens $L$). **IndoBERT** (`indobenchmark/indobert-base-p1`, Wilie dkk., 2020) mengadopsi arsitektur BERT-base (12 layer, 12 attention head, dimensi tersembunyi 768, total ~124,4 juta parameter) yang telah dilatih secara *unsupervised* menggunakan *Masked Language Modeling* (MLM) pada korpus **Indo4B** (~4 miliar kata bahasa Indonesia dari berita, media sosial, dan web). Pada tugas klasifikasi, representasi vektor token khusus `[CLS]` dihubungkan ke satu lapisan linear (*classification head*) berukuran $768 \times 2 + 2 = 1.538$ parameter baru.

---

## 3. Dataset dan Eksplorasi Data

### 3.1 Evaluasi Kelayakan Dataset Tugas 2
Sebelum merancang eksperimen, dilakukan audit *read-only* terhadap kedua dataset yang digunakan pada Tugas 2:
1. **`sepidmnorozy/Indonesian_sentiment` (VALID — Digunakan):** Berisi **11.324** ulasan restoran, kuliner, tempat wisata, dan film berbahasa Indonesia dengan label biner asli (`0 = Negatif`, `1 = Positif`). Tidak ditemukan nilai hilang (*missing value* = 0), duplikat persis (*exact duplicate* = 0), maupun tumpang tindih *exact* antar-split (`0`). Pemeriksaan lanjutan setelah penghapusan tanda baca dan penyeragaman spasi (*near-duplicate*) menemukan 1 pasang di dalam `train.csv` dan 1 pasang antara `train`–`dev`, sementara tumpang tindih dengan `test.csv` bernilai **0**.
2. **`joshuasiagian/indosum` (TIDAK VALID — Tidak Digunakan):** Berkas lokal `dev.00.jsonl` (750 baris) hanya menyimpan kunci `paragraph` dan `summary` tanpa kolom `category`, `source`, maupun label klasifikasi apa pun. Membuat label buatan secara heuristik (*rule-based* atau *clustering*) ditolak karena bersifat sirkular. Oleh karena itu, seluruh eksperimen klasifikasi difokuskan secara mendalam pada `Indonesian_sentiment`.

### 3.2 Distribusi Kelas dan Satuan Panjang Token
Dataset memiliki ketidakseimbangan kelas sekitar **65:35**:
- `train.csv`: **7.926** sampel (5.129 Positif [64,71%] / 2.797 Negatif [35,29%]).
- `dev.csv`: **1.132** sampel (723 Positif [63,87%] / 409 Negatif [36,13%]).
- `test.csv`: **2.266** sampel (1.467 Positif [64,74%] / 799 Negatif [35,26%]).

Karena model naif yang selalu menebak Positif sudah memperoleh Accuracy 64,74% (namun Macro F1 hanya 39,30%), maka **Macro F1** ditetapkan sebagai metrik utama. Untuk menghindari bias perbandingan panjang teks, dibedakan tiga satuan panjang pada `train.csv`:

| Satuan Panjang | Min | Mean | Median | P90 | P95 | Max | Trunc. `max_len=16` | Trunc. `max_len=32` | Trunc. `max_len=64` | Trunc. `max_len=128` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Kata Spasi (Whitespace)** | 1 | 34,83 | 31,0 | 68 | 72 | 110 | — | — | — | — |
| **Token Regex LSTM (`[^\W_]+`)** | 1 | 30,95 | 27,0 | 61 | 64 | 96 | 75,08% | 41,05% | **4,05%** | 0,00% |
| **Subword WordPiece IndoBERT** | 3 | 39,73 | 35,0 | 74 | 80 | 132 | 83,43% | 54,52% | **18,50%** | **0,01%** |

Data di atas menjelaskan keputusan batas panjang baseline: pada `max_len = 64`, LSTM hanya memotong **4,05%** sampel, sedangkan IndoBERT masih memotong **18,50%** sampel akibat pemecahan subword dan penambahan `[CLS]`/`[SEP]`. Dengan `max_len = 128`, IndoBERT hanya memotong 1 sampel (`0,01%`) di `train.csv` dan `0,00%` di `dev.csv`/`test.csv`. Visualisasi lengkap tersedia pada [01_dataset_and_truncation.png](../results/figures/01_dataset_and_truncation.png).

---

## 4. Metodologi Penelitian
1. **Isolasi Mutlak Test Set:** Seluruh pemilihan *checkpoint* terbaik per epoch dan pemilihan konfigurasi terbaik (`L-best` dan `B-best`) **100% hanya menggunakan `dev.csv`**. Berkas `test.csv` baru dievaluasi **satu kali** pada Tahap P5 setelah `L-best` dan `B-best` dikunci.
2. **Pemisahan Kosakata dan Pelestarian Negasi:** Kosakata LSTM (`min_freq = 2`, menghasilkan `7.127` token pada `train.csv`) dibangun murni dari data latih tanpa menghapus *stopwords* agar kata negasi (*"tidak"*, *"bukan"*, *"kurang"*, *"belum"*) tetap terjaga.
3. **Prinsip *One-Factor-at-a-Time* (OFAT) & Multi-Seed:** Setiap variasi hanya mengubah satu hyperparameter terhadap baseline (`L0` untuk LSTM, `B0` untuk IndoBERT). Seluruh konfigurasi LSTM dan baseline IndoBERT dijalankan pada 3 seed (`42, 100, 2026`). Variasi IndoBERT di-*screening* pada `seed = 42` dan otomatis dilanjutkan ke `+2 seed` (`100` & `2026`) apabila mengalahkan `B0__seed42` (`95,8826%`).
4. **Uji Statistik Berpasangan:**
   - **Paired Bootstrap ($B = 2.000$, `seed = 42`):** Menghitung 95% *Confidence Interval* dari selisih berpasangan $\Delta \text{Macro F1} = \text{F1}_{\text{IndoBERT}} - \text{F1}_{\text{LSTM}}$ pada sampel uji yang sama. Perbedaan dinyatakan bermakna apabila 95% CI tidak memuat angka `0`.
   - **Uji McNemar:** Digunakan sebagai analisis tambahan atas matriks ketidaksepakatan $2 \times 2$ ($n_{10}$ vs $n_{01}$) untuk membedah pola kesalahan kedua model.
5. **Pengukuran Waktu Tersinkronisasi GPU:** Menggunakan `time.perf_counter()` dengan `torch.cuda.synchronize()`, memisahkan waktu prapemrosesan, pelatihan murni per epoch (memisahkan Epoch 1 *CUDA warmup* dengan median Epoch 2..N), waktu validasi, waktu penyimpanan *checkpoint*, serta inferensi (*Prep-Only*, *Model-Only*, dan *End-to-End*).

---

## 5. Rancangan Eksperimen & Lingkungan Komputasi

### 5.1 Lingkungan & Validasi VRAM (Tahap P0)
Berdasarkan pemeriksaan `00_check_env.py` (`environment.json`), mesin menggunakan Python `3.12.10`, `torch 2.11.0+cu128`, `transformers 5.23.0`, dan GPU **RTX 2050 Laptop (Compute Capability 8.6 Ampere, 4.096 MiB VRAM)** yang mendukung native **`bfloat16`**. Pengujian simulasi VRAM (`02_vram_probe.py`) menunjukkan bahwa `physical_batch_size = 8` dengan `grad_accum = 2` (*effective batch = 16*) dan presisi `torch.bfloat16` mengonsumsi puncak alokasi PyTorch ~`2,48 GB` (`~3,72 GB` NVML fisik, menyisakan margin ~`374 MB` bebas) dengan durasi 1 epoch penuh `139,61 detik` tanpa OOM maupun gejala *CUDA sysmem fallback*. Seluruh run IndoBERT dieksekusi dalam sub-proses Python terpisah dengan jeda pendinginan termal `15 detik`.

### 5.2 Konfigurasi Baseline
- **LSTM Baseline (`L0`):** `max_len = 64`, `embed_dim = 100`, `hidden_dim = 128`, `1 layer unidirectional`, `dropout = 0.3` (menggunakan dua `nn.Dropout` eksplisit setelah embedding dan sebelum head karena `dropout=` internal `nn.LSTM` tidak aktif pada 1 layer), `Adam (lr = 1e-3)`, `batch_size = 32`, `epochs = 20`, `clip_grad_norm = 1.0`, `pack_padded_sequence` untuk `<pad>`.
- **IndoBERT Baseline (`B0`):** `indobenchmark/indobert-base-p1`, `max_len = 128`, `physical_batch_size = 8`, `grad_accum = 2` (*effective = 16*), `AdamW (lr = 2e-5, weight_decay = 0.01` dikecualikan untuk `bias` & `LayerNorm`), *linear warmup* 10%, `epochs = 5`, `clip_grad_norm = 1.0`, `bfloat16`.

---

## 6. Hasil dan Pembahasan Tahap P2: Eksplorasi LSTM (39 Run)

| ID | Perubahan vs `L0` | Val Macro F1 (Mean ± Std) | Val Accuracy (Mean ± Std) | Avg Best Epoch | Avg Conv. Ep (95%) | Avg Gen. Gap (Loss) | Avg Train Time | Total Params |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`L0`** | Baseline (`lr=1e-3, bs=32, do=0.3`) | 91,80% ± 0,33% | 92,49% ± 0,35% | 19,00 | 3,33 | 0,4180 | 86,94 s | 830.718 |
| **`L-LR1`** | `learning_rate = 1e-4` | 87,76% ± 0,18% | 88,81% ± 0,26% | 18,67 | 5,00 | **0,1383** | 60,36 s | 830.718 |
| **`L-LR2`** | **`learning_rate = 1e-2`** *(Terbaik)* | **92,33% ± 0,30%** | **93,02% ± 0,23%** | **7,67** | **1,00** | 0,2786 | 53,82 s | 830.718 |
| **`L-BS1`** | `batch_size = 16` (`9.920` step) | 92,10% ± 0,08% | 92,79% ± 0,10% | 18,33 | 3,00 | 0,4939 | 100,23 s | 830.718 |
| **`L-BS2`** | `batch_size = 128` (`1.240` step) | 90,55% ± 0,46% | 91,43% ± 0,47% | 16,33 | 4,33 | 0,2914 | **16,62 s** | 830.718 |
| **`L-DO1`** | `dropout = 0.0` | 90,80% ± 0,59% | 91,58% ± 0,49% | 14,00 | 2,00 | **0,4883** | 52,78 s | 830.718 |
| **`L-DO2`** | `dropout = 0.5` | 91,36% ± 0,43% | 92,17% ± 0,33% | 16,33 | 3,67 | **0,2269** | 52,96 s | 830.718 |
| **`L-HD1`** | `hidden_dim = 64` | 91,36% ± 0,57% | 92,14% ± 0,49% | 18,67 | 2,67 | 0,4336 | 50,75 s | 755.326 |
| **`L-HD2`** | `hidden_dim = 256` | 91,58% ± 0,17% | 92,29% ± 0,10% | 16,00 | 2,33 | 0,3746 | 54,84 s | 1.079.806 |
| **`L-SL1`** | `max_len = 16` (`75,08%` trunc) | 87,99% ± 0,29% | 89,10% ± 0,28% | 14,67 | 2,00 | 0,5518 | 117,96 s* | 830.718 |
| **`L-SL2`** | `max_len = 32` (`41,05%` trunc) | 90,30% ± 0,16% | 91,20% ± 0,05% | 17,67 | 2,33 | 0,4475 | 38,64 s | 830.718 |
| **`L-ED1`** | `embed_dim = 50` *(Sekunder)* | 91,89% ± 0,29% | 92,55% ± 0,27% | 15,00 | 4,67 | 0,2589 | 52,49 s | **448.768** |
| **`L-ED2`** | `embed_dim = 200` *(Sekunder)* | 91,84% ± 0,34% | 92,55% ± 0,33% | 10,00 | 2,33 | 0,3600 | 51,87 s | 1.594.618 |

*\*Catatan waktu `L-SL1`: satu epoch pada `seed=42` mengalami jeda penjadwalan OS (`268,6 s`), sedangkan median waktu per epoch normalnya `1,27–1,55 s/epoch`.*

**Pembahasan Makna Eksperimen LSTM ([02_lstm_learning_curves.png](../results/figures/02_lstm_learning_curves.png) & [03_lstm_hyperparameter_comparison.png](../results/figures/03_lstm_hyperparameter_comparison.png)):**
1. **Pengaruh Learning Rate:** `1e-4` (`L-LR1`) terlalu kecil untuk melatih bobot embedding acak dalam 20 epoch sehingga mengalami *underfitting* (`87,76%`). Sebaliknya, `1e-2` (`L-LR2`) tetap stabil berkat *gradient clipping* (`1.0`), langsung mencapai minimum `val_loss` pada epoch 2–3 (`0,211–0,235`), meraih puncak Macro F1 pada epoch 4–13 (`92,33%`), dan unggul di ketiga seed atas `L0`. Setelah epoch 10, `L-LR2` mulai *overfitting* (`val_loss` naik ke `0,51–0,67`), yang berhasil dicegah oleh penyimpanan checkpoint berbasis validasi.
2. **Pengaruh Batch Size & Jumlah Update:** `L-BS2` (`bs=128`) mempercepat training 5,2× (`16,62 s`), tetapi karena jumlah *optimizer update* menyusut dari `4.960` menjadi `1.240` kali dalam 20 epoch, performanya turun menjadi `90,55%`. Sebaliknya `L-BS1` (`bs=16`, `9.920` update) meraih `92,10% ± 0,08%` dengan waktu `100,23 s`.
3. **Peran Regularisasi & Kapasitas:** Tanpa dropout (`L-DO1`), *train loss* menyentuh `0,0008` dan *generalization gap* membengkak (`0,4883`), menurunkan Macro F1 ke `90,80%`. Memperbesar `hidden_dim` ke `256` (`1,08 jt` parameter) tidak membantu (`91,58%`), sedangkan menurunkan `embed_dim` ke `50` (`L-ED1`, hanya `448.768` parameter) justru efisien (`91,89%`, gap `0,2589`) karena mengurangi risiko menghafal kata langka.
4. **Dampak Truncation:** Memotong pada 16 token (`75,08%` sampel terpotong) menjatuhkan F1 sebesar `−3,81` poin (`87,99%`), membuktikan bahwa klausa penentu sentimen sering berada di paruh akhir ulasan.
5. **Penetapan `L-best`:** Sesuai aturan seleksi rata-rata Validation Macro F1 tertinggi, **`L-LR2`** ditetapkan sebagai **`L-best`** (dengan catatan bahwa peningkatannya atas `L0` bersifat moderat dan 95% paired bootstrap CI per seed di `dev.csv` masih mencakup nol).

---

## 7. Hasil dan Pembahasan Tahap P3 & P4: Baseline & Variasi IndoBERT (16 Run)

| ID | Perubahan vs `B0` | $n$ Seed | Val Macro F1 (Mean ± Std) | Val Accuracy | Avg Best Epoch | Avg Gen. Gap (Loss) | Avg Train Time | Peak Alloc / Resv VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`B0`** | Baseline (`len=128, lr=2e-5, wd=0.01`) | 3 | 95,78% ± 0,11% | 96,11% ± 0,09% | 4,00 | 0,1858 | 697,84 s | 2.543,4 / 2.742,0 MB |
| **`B-LR1`** | `learning_rate = 1e-5` | 3 | **96,07% ± 0,26%** | 96,38% ± 0,23% | 3,33 | **0,1449** | 865,65 s | 2.543,4 / 2.742,0 MB |
| **`B-LR2`** | `learning_rate = 5e-5` | 1 | 95,67% | 96,02% | 3,00 | 0,1481 | 712,01 s | 2.543,4 / 2.742,0 MB |
| **`B-LR3`** | `learning_rate = 1e-4` | 1 | **94,17%** | 94,61% | 2,00 | 0,1240 | 687,47 s | 2.543,4 / 2.742,0 MB |
| **`B-ML1`** | `max_len = 32` (`54,52%` trunc) | 1 | **94,24%** | 94,70% | 1,00 | 0,0440 | **539,45 s** | 2.394,1 / 2.652,0 MB |
| **`B-ML2`** | `max_len = 64` (`18,50%` trunc) | 1 | 95,07% | 95,49% | 2,00 | 0,1223 | 621,57 s | 2.399,5 / 2.704,0 MB |
| **`B-WD1`** | **`weight_decay = 0.0`** *(B-best)* | 3 | **96,10% ± 0,22%** | **96,41% ± 0,18%** | 3,67 | 0,1566 | **650,11 s** | 2.543,4 / 2.742,0 MB |
| **`B-WD2`** | `weight_decay = 0.1` | 3 | **96,05% ± 0,14%** | 96,35% ± 0,13% | 4,67 | 0,2215 | 701,32 s | 2.543,4 / 2.742,0 MB |

**Pembahasan Makna Eksperimen IndoBERT ([04_indobert_learning_curves.png](../results/figures/04_indobert_learning_curves.png) & [05_indobert_variations_and_bs.png](../results/figures/05_indobert_variations_and_bs.png)):**
1. **Konvergensi Instan vs Overfitting Awal:** Pada `B0`, Epoch 1 saja sudah menghasilkan `93,95%–95,46%` Macro F1 (`convergence_epoch_95pct = 1`), sementara `val_loss` terendah tercapai di Epoch 1–2 (`0,115–0,144`). Pada Epoch 3–5, `train_loss` anjlok ke `0,006` sementara `val_loss` naik ke `~0,23`, menandakan *fine-tuning* IndoBERT cepat menjadi *overconfident* bila dilatih terlalu lama.
2. **Destabilisasi Pretraining (`B-LR3 = 1e-4`):** Berbeda total dari LSTM, menaikkan LR ke `1e-4` merusak representasi Indo4B sehingga Val Macro F1 jatuh ke `94,17%` (dan sempat berosilasi ke `91,93%` di Epoch 3).
3. **Truncation Subword (`B-ML1` & `B-ML2`):** Pemotongan ke `32` token WordPiece memangkas waktu training (`539,45 s`) dan VRAM (`2.394 MB`), tetapi menghilangkan konteks bagi 54,52% ulasan dan menjatuhkan F1 ke `94,24%`.
4. **Micro-Benchmark Batch Fisik (`B-BS-bench`):** Pada 800 sampel data latih asli (`effective_batch = 16`), peningkatan *physical batch size* menaikkan *throughput* secara monoton: `phys=4` (`41,47 samp/s`, `2.692 MB` reserved) $\rightarrow$ `phys=8` (`57,94 samp/s`, `2.722 MB`) $\rightarrow$ `phys=16` (`65,52 samp/s`, `2.752 MB`).
5. **Status *Statistical Tie* & Penetapan `B-best`:** Audit paired bootstrap pada `dev.csv` membuktikan bahwa **`B-WD1` (`96,10%`), `B-LR1` (`96,07%`), dan `B-WD2` (`96,05%`) berada dalam kondisi *statistical tie*** (selisih rata-rata $< 0{,}06$ poin atau ~0,33 sampel dari 1.132 sampel; seluruh 95% CI berpasangan antar-ketiganya memuat `0`). **`B-WD1`** ditetapkan sebagai **`B-best`** murni mengikuti aturan objektif rata-rata Validation Macro F1 tertinggi pra-eksperimen, tanpa mengklaim keunggulan statistik atas `B-LR1` maupun `B-WD2`.

---

## 8. Evaluasi Final Tahap P5 (`test.csv`), Uji Statistik, `O1`, dan `O3`

### 8.1 Evaluasi Final pada `test.csv` ($N = 2.266$) & Pembanding Klasik
| Model | Train Samples | Test Macro F1 (Mean ± Std) | Test Accuracy (Mean ± Std) | Ensemble 3-Seed F1 | Avg Train Time |
|---|---:|---:|---:|---:|---:|
| Majority Class Baseline | 7.926 | 39,30% | 64,74% | — | 0,00 s |
| TF-IDF (1-2 gram) + LogReg | 7.926 | 90,31% | 91,22% | — | 0,99 s |
| **LSTM `L-best` (`L-LR2`)** | 7.926 | **90,99% ± 0,62%** | 91,92% ± 0,54% | 91,85% (`92,72%` Acc) | **53,82 s** |
| **IndoBERT `B-best` (`B-WD1`)** | 7.926 | **95,00% ± 0,22%** | **95,45% ± 0,19%** | **95,40%** (`95,81%` Acc) | 650,11 s |

Pada `test.csv`, IndoBERT unggul konsisten di ketiga seed (`95,26%`, `94,86%`, `94,89%`) dibandingkan LSTM (`91,04%`, `90,35%`, `91,58%`) dengan selisih rata-rata **+4,02 poin Macro F1** dan varians antar-seed hampir 3× lebih kecil. Menariknya, pada data penuh 7.926 kalimat pendek, TF-IDF + Logistic Regression (`90,31%`) hanya tertinggal 0,68 poin dari LSTM (`90,99%`), menunjukkan bahwa keunggulan utama *deep learning* baru benar-benar terasa ketika beralih ke representasi kontekstual IndoBERT (`95,00%`).

### 8.2 Analisis Statistik: Paired Bootstrap CI & Uji McNemar
- **Paired Bootstrap 95% CI ($\Delta\text{Macro F1} = \text{IndoBERT} - \text{LSTM}$, $B = 2.000$):**
  - Seed 42: `+4,22%` `[+2,99%, +5,38%]` | Seed 100: `+4,51%` `[+3,18%, +5,77%]` | Seed 2026: `+3,31%` `[+2,08%, +4,57%]`.
  - Ensemble 3-Seed: **`+3,55%` (`95% CI [+2,41%, +4,67%]`)**. Karena seluruh interval berada jauh di atas nol, keunggulan IndoBERT atas LSTM terbukti **signifikan secara statistik**.
- **Uji McNemar (Ensemble 3-Seed, $N = 2.266$):** $n_{11} = 2.063$ (keduanya benar), $n_{00} = 57$ (keduanya salah), **$n_{10} = 108$** (IndoBERT benar, LSTM salah), dan **$n_{01} = 38$** (LSTM benar, IndoBERT salah). Statistik $\chi^2 = 32,61$ dengan **$p = 1,13 \times 10^{-8}$** mengonfirmasi bahwa pola ketidaksepakatan kedua model bersifat sangat asimetris menguntungkan IndoBERT.

### 8.3 Eksperimen *Low-Resource* `O1` (2.000 Sampel Train Stratified, 3 Seed)
Ketika data latih dikurangi menjadi 2.000 sampel (dengan kosakata LSTM dibangun ulang murni dari 2.000 sampel tersebut sehingga menyusut dari `7.127` menjadi `3.254` token):
- **LSTM (`L-LR2`):** Test Macro F1 jatuh **−4,00 poin** menjadi **`86,98% ± 0,26%`** (kini jauh di bawah TF-IDF 7,9k).
- **IndoBERT (`B-WD1`):** Test Macro F1 hanya turun **−0,67 poin** menjadi **`94,33% ± 0,33%`**.
Pengetahuan bahasa hasil *pretraining* Indo4B membuat IndoBERT jauh lebih tahan terhadap kelangkaan data berlabel, memperlebar jurang performa atas LSTM menjadi **+7,35 poin Macro F1** ([06_final_test_tradeoff_and_o1.png](../results/figures/06_final_test_tradeoff_and_o1.png)).

### 8.4 Benchmark Inferensi GPU vs CPU (`O3`)
Pengukuran dilakukan setelah *warmup* penuh (`30` sampel untuk `bs=1`; `4` batch untuk `bs=64`, CPU memakai `8` thread) dengan fungsi pembentukan tensor yang identik ([08_inference_latency_gpu_cpu.png](../results/figures/08_inference_latency_gpu_cpu.png)):

| Model | Device | Batch ($N$) | Prep-Only (`ms/samp`) | Model-Only (`ms/samp`) | E2E (`ms/samp`) | E2E Throughput |
|---|---|---:|---:|---:|---:|---:|
| **LSTM (`L-LR2`)** | CUDA | 64 (`2.266`) | 0,0134 | 0,0463 | **0,0668** | **14.968,9 samp/s** |
| **IndoBERT (`B-WD1`)** | CUDA | 64 (`2.266`) | 0,0800 | 2,1676 | **2,1811** | 458,5 samp/s |
| **LSTM (`L-LR2`)** | CUDA | 1 (`200`) | 0,0245 | 1,4155 | **1,5398** | **649,5 samp/s** |
| **IndoBERT (`B-WD1`)** | CUDA | 1 (`200`) | 0,2324 | 14,9807 | **20,4422** | 48,9 samp/s |
| **LSTM (`L-LR2`)** | CPU | 64 (`2.266`) | 0,0141 | 0,1241 | **0,1463** | **6.837,0 samp/s** |
| **IndoBERT (`B-WD1`)** | CPU | 64 (`2.266`) | 0,0849 | 54,4607 | **53,3891*** | 18,7 samp/s |
| **LSTM (`L-LR2`)** | CPU | 1 (`200`) | 0,0203 | 1,1215 | **1,2173** | **821,5 samp/s** |
| **IndoBERT (`B-WD1`)** | CPU | 1 (`200`) | 0,1701 | 42,3887 | **43,0735** | 23,2 samp/s |

*\*Transparansi Pengukuran:* Pada `IndoBERT CPU bs=64`, median E2E (`53,3891 ms/samp`, total `120,98 s`) sedikit lebih rendah daripada Model-Only (`54,4607 ms/samp`, total `123,41 s`). Karena biaya tokenisasi WordPiece hanya `0,0849 ms/samp` (`0,16%` dari total durasi CPU), selisih ~`2%` tersebut merupakan variasi termal/OS antar-sapuan CPU berdurasi ~2 menit. Selain itu, pada IndoBERT CPU, `bs=64` sedikit lebih lambat per sampel daripada `bs=1` karena *dynamic padding* pada batch 64 memaksa CPU menghitung token padding hingga panjang kalimat terpanjang di dalam batch (~80 token), sedangkan `bs=1` bebas padding.

Secara keseluruhan, **LSTM 32,7× lebih cepat di GPU (`bs=64`) dan ~365× lebih cepat di CPU (`bs=64`)**, menjadikannya pilihan rasional apabila sistem harus berjalan pada infrastruktur CPU-only dengan kebutuhan *throughput* tinggi.

### 8.5 Analisis Subkelompok Negasi & Kesalahan Prediksi
Pada `test.csv`, terdapat **965 sampel** yang mengandung kata negasi dan **1.301 sampel** non-negasi ([07_confusion_matrices_and_negation.png](../results/figures/07_confusion_matrices_and_negation.png)):
- **Subkelompok Negasi ($N = 965$):** LSTM Ensemble **90,71% Macro F1** vs IndoBERT Ensemble **92,92% Macro F1**.
- **Subkelompok Non-Negasi ($N = 1.301$):** LSTM Ensemble **92,55% Macro F1** vs IndoBERT Ensemble **97,39% Macro F1**.

Analisis kualitatif menunjukkan:
1. Pada kasus kontras dan negasi langsung seperti `id=65` (*"sepatu nike yang aku beli online jelek sekali tapi aku tidak marah dan tetap memakai nya"*, label `1`) dan `id=93` (*"tidak sehat"*, label `0`), mekanisme *bidirectional attention* IndoBERT berhasil membalik sentimen secara tepat, sementara LSTM gagal karena terjebak kata *"jelek"* atau tidak cukup kuat menangkap modifikasi negasi.
2. **Batas Kemampuan IndoBERT:** IndoBERT **tidak** selalu berhasil menangani negasi (masih membuat 67 kesalahan pada subkelompok negasi, dengan selisih `-4,47` poin dibanding non-negasi). Pada kasus negasi ganda `id=340` (*"...tidak pernah benci beliau jelas saja bingung..."*, label `1`), IndoBERT masih terkecoh akumulasi kata negatif (*"menghina"*, *"benci"*, *"bingung"*).
3. **Indikasi *Label Noise* Dataset:** Pemeriksaan pada kelompok `n01` menemukan beberapa sampel seperti `id=604` (*"...tergolong mahal ... tidak direkomendasikan ."*) dan `id=380` (*"...rasanya sangat biasa saja, bland ... tidak ada yang istimewa ."*) yang berlabel asli `1` (Positif) pada dataset, di mana IndoBERT justru memprediksi `0` (Negatif) sesuai makna kalimatnya.

---

## 9. Keterbatasan Penelitian
1. **Cakupan Domain Tunggal:** Hanya menguji teks ulasan pendek (`Indonesian_sentiment`, maks 96 token kata); ketahanan *self-attention* pada dokumen panjang belum diuji karena `IndoSum` tidak memiliki label klasifikasi.
2. **Screening 1 Seed pada Beberapa Variasi P4:** Variasi `B-LR2`, `B-LR3`, `B-ML1`, dan `B-ML2` hanya diuji pada `seed=42` karena keterbatasan waktu GPU (~2,5 jam total).
3. **Kualitas Anotasi Dataset:** Adanya *label noise* pada sejumlah sampel `test.csv` membatasi batas atas akurasi evaluasi.
4. **Potensi Kontaminasi Pretraining & Kondisi Laptop:** Tidak ada cara memastikan apakah sebagian ulasan publik serupa pernah masuk ke korpus Indo4B; pengukuran waktu di laptop rentan terhadap *thermal throttling* ringan.

---

## 10. Kesimpulan dan Saran
1. **Kesimpulan:** IndoBERT (`B-WD1`) mengungguli LSTM (`L-LR2`) secara signifikan pada evaluasi final (`95,00%` vs `90,99%` Test Macro F1; *95% Paired Bootstrap CI* ensemble `[+2,41%, +4,67%]`; McNemar $p = 1,13 \times 10^{-8}$) dan jauh lebih tahan pada kondisi *low-resource* 2.000 sampel (`94,33%` vs `86,98%`). Namun keunggulan tersebut dibayar dengan biaya waktu training ~12× lebih lama, VRAM ~53× lebih besar, dan latensi inferensi CPU jauh lebih lambat (`53,39 ms` vs `0,15 ms` pada `bs=64`).
2. **Saran Pengembangan:** Untuk *deployment* produksi berbiaya rendah tanpa GPU, disarankan mengeksplorasi model Transformer terkompresi (`indobert-lite` / distilasi) atau kuantisasi `INT8` (ONNX Runtime) agar mendekati efisiensi CPU LSTM tanpa kehilangan pemahaman konteks. Selain itu, pembersihan *label noise* pada dataset ulasan dapat meningkatkan keandalan evaluasi di masa mendatang.
