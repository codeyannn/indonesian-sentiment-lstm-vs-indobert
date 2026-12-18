# Materi Presentasi Tugas 3 NLP
## Eksplorasi dan Perbandingan LSTM vs IndoBERT (Transformer) untuk Klasifikasi Teks Bahasa Indonesia

Dokumen ini disusun sebagai bahan dasar pembuatan slide PowerPoint (PPT). Setiap bagian dirancang ringkas (**satu gagasan utama per slide**), berfokus pada poin penting, tabel, dan rujukan grafik aktual, serta dilengkapi **Catatan Pembicara** untuk penjelasan lisan.

---

## Slide 1 — Judul dan Identitas Tugas
- **Judul:** Eksplorasi dan Perbandingan LSTM vs IndoBERT (Transformer) untuk Klasifikasi Sentimen Teks Bahasa Indonesia
- **Mata Kuliah:** Natural Language Processing (Semester 5)
- **Penyusun:** Muhammad Maulana Adrian
- **Fokus Utama:** Memahami *mengapa* kedua arsitektur bekerja secara berbeda, dampak perubahan hyperparameter, efisiensi komputasi, serta bukti empiris pada RTX 2050 (4 GB VRAM).

> **Catatan Pembicara:** Buka presentasi dengan menegaskan bahwa eksperimen ini tidak sekadar mengejar angka akurasi tertinggi, melainkan membedah perilaku konvergensi, sensitivitas konfigurasi, dan *trade-off* biaya komputasi antara model sekuensial yang dilatih dari nol (LSTM) dan *pretrained transformer* (IndoBERT).

---

## Slide 2 — Latar Belakang
- **Temuan Tugas 2 (SimpleRNN):** SimpleRNN murni kesulitan menjaga konteks pada sekuens panjang karena *vanishing gradient* saat *Backpropagation Through Time* (BPTT).
- **Dua Paradigma Modern dalam NLP:**
  1. **LSTM (*Long Short-Term Memory*):** Menambah jalur *cell state* dan tiga gerbang filter untuk mengatasi *short-term memory*, namun tetap memproses token **satu per satu secara berurutan** dan belajar representasi kata **dari nol**.
  2. **IndoBERT (*Transformer Encoder*):** Menggunakan *multi-head bidirectional self-attention* serta membawa pengetahuan bahasa dari *pretraining* **Indo4B (~4 miliar kata)**.

> **Catatan Pembicara:** Hubungkan langsung dengan Tugas 2 sebelumnya: kita naik tingkat dari SimpleRNN menuju dua pendekatan yang paling sering dibandingkan di industri—LSTM yang ringan vs Transformer (*IndoBERT*) yang kaya konteks.

---

## Slide 3 — Rumusan Masalah dan Tujuan Eksperimen
- **5 Pertanyaan Eksplorasi Utama:**
  1. **Epoch & Konvergensi:** Kapan kedua model mencapai konvergensi dan mulai *overfitting*?
  2. **Learning Rate:** Mengapa strategi *learning rate* LSTM (`1e-2`) berbeda drastis dengan IndoBERT (`1e-5`–`2e-5`)?
  3. **Hyperparameter Lain:** Bagaimana dampak *batch size*, *dropout*, *hidden/embed dim*, *weight decay*, dan pemotongan sekuens (*truncation*)?
  4. **Performa vs Biaya (`O1` & `O3`):** Kapan IndoBERT unggul jauh dan kapan LSTM tetap masuk akal dipilih?
  5. **Analisis Kesalahan:** Bagaimana perilaku keduanya pada kalimat bernegasi dan di mana batas keterbatasannya?

> **Catatan Pembicara:** Sampaikan bahwa seluruh pertanyaan ini dijawab dengan eksperimen terkontrol *one-factor-at-a-time* (OFAT) menggunakan 3 random seed (`42, 100, 2026`).

---

## Slide 4 — Dataset dan Karakteristik Data
- **Dataset Utama:** `sepidmnorozy/Indonesian_sentiment` (11.324 ulasan kuliner/film/tempat berbahasa Indonesia).
- **Split Resmi Bebas Kebocoran (*Zero Exact Overlap*):**
  - `train.csv`: **7.926** (64,71% Positif) | `dev.csv`: **1.132** (63,87% Positif) | `test.csv`: **2.266** (64,74% Positif).
- **Keputusan Terkait `IndoSum`:** Mirror `joshuasiagian/indosum` dari Tugas 2 (`750` baris) hanya memiliki kolom `paragraph` dan `summary` tanpa label kelas/kategori. Membuat label buatan tidak valid secara akademis, sehingga `IndoSum` **tidak digunakan**.
- **Implikasi Imbalance (~65:35):** Prediktor naif kelas mayoritas sudah meraih Accuracy **64,74%** di `test.csv`, tetapi Macro F1 hanya **39,30%**. Oleh karena itu, **Macro F1** dijadikan metrik utama.

> **Grafik Pendukung:** `results/figures/01_dataset_and_truncation.png` (Panel A: Distribusi Kelas).  
> **Catatan Pembicara:** Jelaskan keputusan metodologis mengapa `IndoSum` tidak dipaksakan, serta alasan mengapa *Macro F1* wajib dipakai sebagai penentu kualitas model pada data yang tidak seimbang.

---

## Slide 5 — Tahapan Preprocessing dan Satuan Panjang Token
Tiga satuan panjang dibedakan secara tegas agar analisis *truncation* adil:

| Satuan Panjang (`train.csv`) | Mean | Median | P95 | Max | Truncation `max_len=64` | Truncation `max_len=128` |
|---|---:|---:|---:|---:|---:|---:|
| **Kata Mentah (Whitespace)** | 34,83 | 31,0 | 72 | 110 | — | — |
| **Token Regex LSTM (`[^\W_]+`)** | 30,95 | 27,0 | 64 | 96 | **4,05%** | 0,00% |
| **Subword WordPiece IndoBERT** | 39,73 | 35,0 | 80 | 132 | **18,50%** | **0,01%** |

- **LSTM:** *Stopwords* tidak dihapus (kata *"tidak"*, *"kurang"* dipertahankan); kosakata (`7.127` token, `min_freq=2`) dibangun **hanya dari `train.csv`**.
- **IndoBERT:** Memecah kata slang/berimbuhan menjadi subword `##` + token `[CLS]` & `[SEP]`, lalu menggunakan *dynamic padding* per batch.

> **Grafik Pendukung:** `results/figures/01_dataset_and_truncation.png` (Panel B: Kurva *Truncation Rate*).  
> **Catatan Pembicara:** Tekankan bahwa pada `max_len=64`, LSTM hanya memotong 4% data, sedangkan IndoBERT memotong 18,5% karena pemecahan subword. Itulah alasan baseline LSTM memakai `max_len=64` dan IndoBERT memakai `max_len=128`.

---

## Slide 6 — Arsitektur LSTM untuk Klasifikasi Teks
- **Alur Model (`LSTMClassifier` — 830.718 Parameter pada `L0`):**
  1. `nn.Embedding(7.127, 100, padding_idx=0)` — dilatih dari awal (*from scratch*).
  2. `nn.Dropout(p=dropout)` **eksplisit ke-1** setelah embedding.
  3. `nn.LSTM(100, 128, num_layers=1)` dengan **`pack_padded_sequence`** agar token `<pad>` tidak pernah memperbarui *cell state* ($C_t$) maupun *hidden state* ($h_t$).
  4. `nn.Dropout(p=dropout)` **eksplisit ke-2** sebelum `nn.Linear(128, 2)`.
- **Stabilitas Pelatihan:** Seluruh run memakai `clip_grad_norm_(max_norm=1.0)` untuk mencegah *exploding gradient*.

> **Catatan Pembicara:** Jelaskan detail teknis penting: parameter `dropout=` bawaan `nn.LSTM` tidak aktif pada model 1-layer, sehingga `nn.Dropout` eksplisit wajib diletakkan di luar sel LSTM agar eksperimen dropout valid.

---

## Slide 7 — Arsitektur IndoBERT (Transformer)
- **Model:** `indobenchmark/indobert-base-p1` (**124.442.882 parameter**, pretrained pada Indo4B).
- **Mekanisme Kunci:** 12 lapis *Transformer Encoder* dengan *multi-head bidirectional self-attention* — setiap token langsung berinteraksi dengan seluruh token di kiri dan kanan secara paralel dalam $O(L^2)$ operasi.
- **Classification Head:** Vektor token `[CLS]` (dimensi `768`) diproyeksikan ke 2 kelas via lapisan linear baru (`768 × 2 + 2 = 1.538` parameter).
- **Optimisasi RTX 2050 (4 GB VRAM):** Menggunakan presisi native **`bfloat16`** (Ampere CC 8.6), `physical_batch_size=8` $\times$ `grad_accum=2` (*effective batch = 16*), dan `AdamW` (tanpa *weight decay* pada `bias` & `LayerNorm`).

> **Catatan Pembicara:** Soroti kontras arsitektural: pada LSTM, seluruh parameter harus mempelajari bahasa dari 7.926 ulasan; pada IndoBERT, 124,4 juta parameter sudah fasih berbahasa Indonesia sehingga *fine-tuning* hanya perlu menyelaraskan representasi dengan *learning rate* sangat kecil.

---

## Slide 8 — Rancangan Eksperimen dan Protokol Seleksi Ketat
- **Prinsip OFAT (*One-Factor-at-a-Time*):**
  - **LSTM (13 Config × 3 Seed = 39 Run):** Baseline `L0` (`len=64, emb=100, hid=128, lr=1e-3, bs=32, do=0.3, ep=20`) + variasi `LR`, `Batch Size`, `Dropout`, `Hidden Dim`, `Truncation`, `Embed Dim`.
  - **IndoBERT (8 Config = 16 Run):** Baseline `B0` (`len=128, lr=2e-5, eff_bs=16, wd=0.01, ep=5`, 3 seed) + variasi `LR` (`1e-5, 5e-5, 1e-4`), `Max Len` (`32, 64`), `Weight Decay` (`0.0, 0.1`), dan micro-benchmark batch fisik (`4/8/16`).
- **Isolasi Mutlak `test.csv`:** Seluruh pemilihan *best checkpoint* per epoch dan pemilihan `L-best` & `B-best` **100% hanya menggunakan `dev.csv`**. Variasi IndoBERT di-screening pada `seed=42`, lalu mendapat `+2 seed` konfirmasi jika mengalahkan `B0__seed42` (`95,8826%`).

> **Catatan Pembicara:** Tegaskan ke dosen bahwa `test.csv` baru disentuh satu kali di tahap paling akhir (P5) setelah `L-best` dan `B-best` dikunci, sehingga bebas dari *data leakage*.

---

## Slide 9 — Hasil Eksperimen LSTM (Tahap P2 — `dev.csv`)
| Kategori | ID (Perubahan vs `L0`) | Val Macro F1 (3 Seed) | Avg Best Epoch | Avg Gap Loss | Avg Train Time |
|---|---|---:|---:|---:|---:|
| **Baseline** | `L0` (`lr=1e-3, bs=32, do=0.3`) | 91,80% ± 0,33% | 19,00 | 0,4180 | 86,94 s |
| **Terbaik (`L-best`)** | **`L-LR2` (`lr = 1e-2`)** | **92,33% ± 0,30%** | **7,67** | 0,2786 | 53,82 s |
| **LR Rendah** | `L-LR1` (`lr = 1e-4`) | 87,76% ± 0,18% | 18,67 | **0,1383** | 60,36 s |
| **Batch Size** | `L-BS1` (`16`) vs `L-BS2` (`128`) | 92,10% vs 90,55% | 18,3 vs 16,3 | 0,494 vs 0,291 | 100,2 s vs **16,6 s** |
| **Dropout** | `L-DO1` (`0.0`) vs `L-DO2` (`0.5`) | 90,80% vs 91,36% | 14,0 vs 16,3 | 0,488 vs **0,227** | 52,8 s vs 53,0 s |
| **Truncation** | `L-SL1` (`16`) vs `L-SL2` (`32`) | 87,99% vs 90,30% | 14,7 vs 17,7 | 0,552 vs 0,448 | 118,0 s* vs 38,6 s |
| **Kapasitas** | `L-ED1` (`emb=50`, 449k param) | 91,89% ± 0,29% | 15,00 | 0,2589 | 52,49 s |

- **Temuan Kunci:** `L-LR2` (`lr=1e-2`) konvergen paling cepat (epoch 7–8) dan unggul di ketiga seed atas `L0`. Tanpa dropout (`L-DO1`), *train loss* anjlok ke `0,0008` dan memicu *overfitting* terburuk.

> **Grafik Pendukung:** `results/figures/02_lstm_learning_curves.png` & `03_lstm_hyperparameter_comparison.png`.  
> **Catatan Pembicara:** Jelaskan temuan menarik pada `L-BS2` (`bs=128`): training 5× lebih cepat, tetapi karena jumlah update bobot per 20 epoch turun dari `4.960` menjadi `1.240` langkah, performanya turun menjadi 90,55%.

---

## Slide 10 — Hasil Eksperimen IndoBERT (Tahap P3–P4 — `dev.csv`)
| ID (Perubahan vs `B0`) | $n$ Seed | Val Macro F1 | Avg Best Epoch | Avg Gap Loss | Avg Train Time | Peak Alloc / Resv VRAM |
|---|---:|---:|---:|---:|---:|---:|
| **`B-WD1` (`wd = 0.0`, `B-best`)** | **3** | **96,10% ± 0,22%** | 3,67 | 0,1566 | **650,11 s** | 2.543 / 2.742 MB |
| **`B-LR1` (`lr = 1e-5`)** | **3** | **96,07% ± 0,26%** | 3,33 | **0,1449** | 865,65 s | 2.543 / 2.742 MB |
| **`B-WD2` (`wd = 0.1`)** | **3** | **96,05% ± 0,14%** | 4,67 | 0,2215 | 701,32 s | 2.543 / 2.742 MB |
| **`B0` (`lr=2e-5, wd=0.01`)** | **3** | 95,78% ± 0,11% | 4,00 | 0,1858 | 697,84 s | 2.543 / 2.742 MB |
| `B-LR2` (`lr = 5e-5`) | 1 | 95,67% | 3,00 | 0,1481 | 712,01 s | 2.543 / 2.742 MB |
| **`B-LR3` (`lr = 1e-4`)** | 1 | **94,17%** | 2,00 | 0,1240 | 687,47 s | 2.543 / 2.742 MB |
| `B-ML2` (`max_len = 64`, 18,5% trunc) | 1 | 95,07% | 2,00 | 0,1223 | 621,57 s | 2.400 / 2.704 MB |
| `B-ML1` (`max_len = 32`, 54,5% trunc) | 1 | **94,24%** | 1,00 | 0,0440 | **539,45 s** | 2.394 / 2.652 MB |

- **Catatan Metodologis Penting:** **`B-WD1`, `B-LR1`, dan `B-WD2` berstatus *statistical tie*** pada validasi (selisih < 0,05 poin; 95% CI berpasangan mencakup `0`). `B-WD1` ditetapkan sebagai `B-best` semata-mata karena aturan objektif rata-rata Val Macro F1 tertinggi (`96,1030%`).
- **Micro-Benchmark `B-BS-bench` (800 sampel, eff=16):** Throughput naik konsisten dari **41,5 samp/s** (`phys=4`) $\rightarrow$ **57,9 samp/s** (`phys=8`) $\rightarrow$ **65,5 samp/s** (`phys=16`).

> **Grafik Pendukung:** `results/figures/04_indobert_learning_curves.png` & `05_indobert_variations_and_bs.png`.  
> **Catatan Pembicara:** Tunjukkan grafik `04`: ketika `lr` dinaikkan ke `1e-4` (`B-LR3`), kurva `Val Macro F1` anjlok dan berosilasi liar (sempat jatuh ke `91,93%` di Epoch 3) — bukti nyata destabilisasi bobot *pretrained*.

---

## Slide 11 — Perbandingan Final pada Test Set (`test.csv`, $N = 2.266$)
| Model | Train Samples | Test Macro F1 (Mean ± Std) | Test Accuracy (Mean ± Std) | Ensemble 3-Seed Macro F1 | Avg Train Time |
|---|---:|---:|---:|---:|---:|
| Majority Class Baseline | 7.926 | 39,30% | 64,74% | — | 0,00 s |
| TF-IDF (1-2 gram) + LogReg | 7.926 | 90,31% | 91,22% | — | 0,99 s |
| **LSTM `L-best` (`L-LR2`)** | 7.926 | **90,99% ± 0,62%** | 91,92% ± 0,54% | 91,85% | **53,82 s** |
| **IndoBERT `B-best` (`B-WD1`)** | 7.926 | **95,00% ± 0,22%** | **95,45% ± 0,19%** | **95,40%** | 650,11 s |

- **Selisih Performa:** IndoBERT unggul **+4,02 poin Macro F1** (rata-rata 3 seed) atau **+3,55 poin** (ensemble 3 seed) dibandingkan LSTM terbaik, sekaligus menurunkan simpangan baku antar-seed hampir 3× lebih stabil (`0,22%` vs `0,62%`).

> **Grafik Pendukung:** `results/figures/06_final_test_tradeoff_and_o1.png` (Panel B: *Cost-Performance Trade-Off*).  
> **Catatan Pembicara:** Bandingkan juga dengan `TF-IDF + LogReg` (`90,31%`): LSTM hanya unggul tipis `+0,68` poin atas metode statistik klasik pada ulasan pendek ini, sedangkan IndoBERT memberi lompatan nyata hingga `95,00%`.

---

## Slide 12 — Analisis Statistik: Paired Bootstrap CI & Uji McNemar
- **Paired Bootstrap 95% CI ($\Delta\text{Macro F1} = \text{IndoBERT} - \text{LSTM}$, $B = 2.000$ replikasi berpasangan):**
  - Seed 42: **`+4,22%`** `95% CI [+2,99%, +5,38%]` | Seed 100: **`+4,51%`** `[+3,18%, +5,77%]` | Seed 2026: **`+3,31%`** `[+2,08%, +4,57%]`.
  - **Ensemble 3-Seed:** **`+3,55%` (`95% CI [+2,41%, +4,67%]`)** — Seluruh interval berada jauh di atas nol $\rightarrow$ keunggulan IndoBERT **signifikan secara statistik**.
- **Uji McNemar (Pola Ketidaksepakatan Prediksi pada Ensemble 3-Seed):**
  - Keduanya Benar ($n_{11}$) = `2.063` | Keduanya Salah ($n_{00}$) = `57`
  - **IndoBERT Benar, LSTM Salah ($n_{10}$) = `108`** vs **LSTM Benar, IndoBERT Salah ($n_{01}$) = `38`**
  - $\chi^2 = 32{,}61$, **$p = 1{,}13 \times 10^{-8}$** $\rightarrow$ Ketidaksepakatan sangat asimetris menguntungkan IndoBERT.

> **Catatan Pembicara:** Jelaskan perbedaan peran keduanya ke dosen: *Paired Bootstrap* menguji signifikansi selisih Macro F1, sedangkan *McNemar* membedah asimetri kesalahan ($108$ vs $38$ sampel).

---

## Slide 13 — Eksperimen Low-Resource `O1` (2.000 Sampel Train Stratified)
| Model | Ukuran Vocab / Pretrain | Test Macro F1 (7.926 Full) | Test Macro F1 (2.000 `O1`) | Penurunan ($\Delta$) |
|---|---|---:|---:|---:|
| **LSTM (`L-LR2`)** | `7.127` $\rightarrow$ **`3.254` token** | 90,99% ± 0,62% | **86,98% ± 0,26%** | **−4,00 poin** |
| **IndoBERT (`B-WD1`)** | Pretrained Indo4B | 95,00% ± 0,22% | **94,33% ± 0,33%** | **−0,67 poin** |

- **Makna Eksperimen:** Ketika data latih dikurangi 75% (menjadi 2.000 sampel), LSTM kehilangan lebih dari separuh kosakatanya dan anjlok di bawah TF-IDF (`90,31%`), sedangkan IndoBERT tetap tangguh (`94,33%`) sehingga selisih keunggulannya melebar menjadi **+7,35 poin**.

> **Grafik Pendukung:** `results/figures/06_final_test_tradeoff_and_o1.png` (Panel A).  
> **Catatan Pembicara:** Ini adalah bukti paling kuat mengapa *transfer learning* (IndoBERT) sangat krusial ketika data berlabel di industri terbatas.

---

## Slide 14 — Benchmark Inferensi GPU vs CPU (`O3`)
Pengukuran dilakukan setelah *warmup* penuh (`30` sampel untuk `bs=1`; `4` batch untuk `bs=64`), dengan `torch.get_num_threads() = 8` di CPU:

| Model | Device | Batch Size | Prep-Only (`ms/samp`) | Model-Only (`ms/samp`) | End-to-End (`ms/samp`) | E2E Throughput |
|---|---|---:|---:|---:|---:|---:|
| **LSTM (`L-LR2`)** | CUDA | 64 (`2.266`) | 0,0134 | 0,0463 | **0,0668** | **14.968,9 samp/s** |
| **IndoBERT (`B-WD1`)** | CUDA | 64 (`2.266`) | 0,0800 | 2,1676 | **2,1811** | 458,5 samp/s *(32,7× lebih lambat)* |
| **LSTM (`L-LR2`)** | CPU | 64 (`2.266`) | 0,0141 | 0,1241 | **0,1463** | **6.837,0 samp/s** |
| **IndoBERT (`B-WD1`)** | CPU | 64 (`2.266`) | 0,0849 | 54,4607 | **53,3891*** | 18,7 samp/s *(365× lebih lambat)* |
| **LSTM (`L-LR2`)** | CPU | 1 (`200`) | 0,0203 | 1,1215 | **1,2173** | **821,5 samp/s** |
| **IndoBERT (`B-WD1`)** | CPU | 1 (`200`) | 0,1701 | 42,3887 | **43,0735** | 23,2 samp/s *(35,4× lebih lambat)* |

*\*Catatan Transparansi Pengukuran:* Pada `IndoBERT CPU bs=64`, median `E2E` (`53,39 ms/samp`) tercatat `~1,07 ms/samp` (`~2%`) lebih rendah daripada `Model-Only` (`54,46 ms/samp`) akibat variasi *thermal/OS* antar-pengukuran CPU yang memakan ~2 menit per repetisi (sementara `Prep-Only` hanya `0,085 ms`).

> **Grafik Pendukung:** `results/figures/08_inference_latency_gpu_cpu.png`.  
> **Catatan Pembicara:** Jawab pertanyaan *"Kapan LSTM masih masuk akal?"*: pada server **tanpa GPU (CPU-only)** berbiaya rendah atau sistem *real-time* bervolume ribuan teks per detik (`6.837` vs `18,7 samp/s`).

---

## Slide 15 — Analisis Negasi dan Bedah Kesalahan Prediksi
- **Subkelompok Negasi ($N = 965$) vs Non-Negasi ($N = 1.301$) pada `test.csv`:**
  - **Dengan Negasi:** LSTM Ensemble **90,71% Macro F1** vs IndoBERT Ensemble **92,92% Macro F1** (+2,22 poin).
  - **Tanpa Negasi:** LSTM Ensemble **92,55% Macro F1** vs IndoBERT Ensemble **97,39% Macro F1** (+4,84 poin).
- **Contoh Kasus Nyata:**
  1. **`n10` (IndoBERT Benar, LSTM Salah) — `id=65`:** *"sepatu nike yang aku beli online jelek sekali tapi aku tidak marah dan tetap memakai nya"* (`Label: Positif`). LSTM terjebak kata *"jelek sekali"* (`p=0,29`), IndoBERT menangkap klausa *"tapi aku tidak marah"* (`p=0,90`).
  2. **Batas IndoBERT pada Negasi Ganda (`n01`) — `id=340`:** *"...saya sebagai orang yang tidak pernah benci beliau jelas saja bingung kepada mereka..."* (`Label: Positif`). IndoBERT masih dapat terkecoh oleh akumulasi kata bermuatan negatif (*"menghina"*, *"benci"*, *"bingung"*) sehingga memprediksi Negatif (`p=0,31`).
  3. **Temuan *Label Noise* Dataset — `id=604` & `id=380`:** Kalimat bertulis *"tidak direkomendasikan"* dan *"keras dan kering sekali . tidak ada yang istimewa"* tercatat berlabel `Positif` pada dataset asli.

> **Grafik Pendukung:** `results/figures/07_confusion_matrices_and_negation.png`.  
> **Catatan Pembicara:** Pastikan menyatakan secara jujur bahwa IndoBERT **tidak** menyelesaikan negasi secara sempurna (skor pada negasi tetap lebih rendah dari non-negasi, `92,92%` vs `97,39%`), dan sebagian kesalahan berasal dari *label noise* dataset.

---

## Slide 16 — Keterbatasan Eksperimen
1. **Satu Domain Teks Pendek:** Hanya menggunakan ulasan `Indonesian_sentiment` (maksimum 96 token kata); perilaku pada dokumen panjang (> 512 token) belum diuji karena `IndoSum` tidak berlabel.
2. **Screening 1 Seed pada Beberapa Variasi IndoBERT:** Variasi `B-LR2`, `B-LR3`, `B-ML1`, `B-ML2` hanya diuji pada `seed=42` demi efisiensi waktu GPU (~2,5 jam total).
3. **Indikasi *Label Noise* pada Data Uji:** Ditemukan ulasan bernada keluhan eksplisit yang berlabel positif di `test.csv`.
4. **Potensi Kontaminasi Pretraining & Variasi Termal Laptop:** Tidak dapat diverifikasi apakah teks ulasan serupa pernah masuk ke korpus Indo4B; pengukuran waktu CPU/GPU laptop dipengaruhi fluktuasi suhu.

> **Catatan Pembicara:** Menyebutkan keterbatasan secara terbuka menunjukkan kedewasaan metodologis dan mengantisipasi pertanyaan kritis penguji.

---

## Slide 17 — Kesimpulan dan Saran Pengembangan
- **Kesimpulan Utama Berbasis Bukti:**
  1. **Performa:** IndoBERT (`95,00% ± 0,22%`) unggul signifikan secara statistik atas LSTM (`90,99% ± 0,62%`), baik pada data penuh maupun *low-resource* (`94,33%` vs `86,98%`).
  2. **Dinamika Training:** IndoBERT konvergen jauh lebih cepat (1–2 epoch, LR `1e-5`–`2e-5`) namun rentan destabilisasi pada `1e-4`; LSTM butuh 7–19 epoch dan optimal pada LR tinggi `1e-2` dengan *gradient clipping*.
  3. **Efisiensi vs Akurasi:** IndoBERT membutuhkan VRAM ~53× dan waktu training ~12× lebih besar serta inferensi CPU ~365× lebih lambat (`bs=64`) dibanding LSTM. Pilih **IndoBERT** untuk akurasi maksimal & data minim (dengan GPU); pilih **LSTM** (atau TF-IDF) untuk deployment CPU berlatensi milidetik.
- **Saran Pengembangan:** Gunakan model Transformer ringkas (*distilled* seperti `indobert-lite`) atau kuantisasi `INT8` (ONNX) untuk mempercepat inferensi CPU, serta lakukan audit pembersihan label (*data-centric AI*) pada sampel ambigu.
