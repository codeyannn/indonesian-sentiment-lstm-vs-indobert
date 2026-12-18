# Naskah Presentasi Tugas 3 Natural Language Processing
## Eksplorasi dan Perbandingan LSTM vs IndoBERT (Transformer) untuk Klasifikasi Sentimen Teks Bahasa Indonesia

- **Penyusun:** Muhammad Maulana Adrian
- **Program Studi:** Ilmu Komputer, Semester 5
- **Sumber Slide Utama:** `reports/presentasi_tugas3_nlp.pptx` (17 Slide)
- **Estimasi Total Durasi Presentasi:** **16 sampai 19 menit** (kecepatan bicara wajar sekitar 125 sampai 135 kata per menit, dengan alokasi ~30 sampai 45 detik untuk slide pengantar/transisi dan ~60 sampai 90 detik untuk slide metode, tabel hasil, serta analisis).

---

### Slide 1 — Judul dan Identitas Tugas

**Naskah Presentasi**

Selamat pagi/siang Bapak/Ibu Dosen dan teman-teman semua. Perkenalkan saya Muhammad Maulana Adrian. Hari ini saya akan mempresentasikan hasil eksplorasi Tugas 3 mata kuliah Natural Language Processing tentang perbandingan dua arsitektur deep learning, yaitu LSTM dan IndoBERT berbasis Transformer, untuk klasifikasi sentimen teks berbahasa Indonesia.

Tujuan utama saya di tugas ini sebenarnya bukan cuma mencari model mana yang angkanya paling tinggi. Yang lebih ingin saya bedah adalah bagaimana kedua arsitektur ini belajar, kenapa respons keduanya terhadap perubahan hyperparameter bisa sangat bertolak belakang, bagaimana ketahanannya kalau data latih kita terbatas, sampai seberapa mahal biaya komputasinya ketika dijalankan di perangkat keras kelas laptop seperti GPU RTX 2050 4 GB VRAM. Untuk memastikan perbandingannya adil, seluruh rangkaian eksperimen ini dijalankan pada 11.324 ulasan dengan 55 run pelatihan terkontrol menggunakan tiga random seed, lalu diakhiri dengan uji signifikansi statistik dan benchmark kecepatan inferensi di GPU maupun CPU.

**Inti yang Harus Disampaikan**
- Perkenalan diri dan topik utama: perbandingan empiris LSTM melawan IndoBERT pada analisis sentimen Bahasa Indonesia.
- Fokus penelitian ada pada pemahaman perilaku model, sensitivitas konfigurasi, dan trade-off antara akurasi dengan biaya komputasi, bukan sekadar lomba skor tertinggi.
- Eksperimen dilakukan secara terkontrol (55 run dengan 3 random seed) menggunakan GPU laptop RTX 2050 4 GB VRAM.

**Catatan Penyampaian**
- Durasi target: ~45 detik.
- Gunakan nada bicara yang tenang dan antusias di awal untuk menarik perhatian dosen dan teman-teman.
- Tidak perlu membacakan isi ketiga kotak kecil di bawah secara kata per kata karena semuanya akan dibahas di slide berikutnya.

---

### Slide 2 — Latar Belakang

**Naskah Presentasi**

Nah, kalau kita tarik benang merah dari Tugas 2 sebelumnya, waktu itu kita sudah mencoba SimpleRNN. Dari sana terlihat jelas bahwa SimpleRNN murni kesulitan menjaga konteks ketika kalimatnya mulai panjang, karena informasi dari kata-kata awal makin lama makin memudar saat diproses berurutan.

Untuk mengatasi masalah tersebut, di Tugas 3 ini saya membandingkan dua pendekatan yang sifat dasarnya sangat berbeda. Di sisi kiri ada LSTM. LSTM memperbaiki kelemahan SimpleRNN lewat mekanisme gerbang memori yang mengatur informasi mana yang perlu disimpan dan mana yang boleh dilupakan. Namun, cara kerjanya tetap berurutan dari kata pertama sampai kata terakhir, dan yang paling penting, di eksperimen ini LSTM belajar bahasa Indonesia benar-benar dari nol, hanya mengandalkan 7.926 kalimat latih yang kita punya.

Di sisi kanan ada IndoBERT. Pendekatannya berbeda total. Pertama, IndoBERT tidak membaca kata satu per satu secara berurutan, melainkan memperhatikan hubungan antarkata di seluruh kalimat sekaligus lewat mekanisme self-attention. Kedua, IndoBERT sudah melewati tahap pretraining pada korpus Indo4B yang ukurannya sekitar 4 miliar kata bahasa Indonesia. Jadi sebelum melihat dataset sentimen kita, IndoBERT sudah punya bekal pemahaman struktur kalimat, kata berimbuhan, sampai bahasa sehari-hari. Pertanyaannya sekarang, seberapa besar keuntungan bekal pengetahuan tersebut dibanding LSTM yang jauh lebih ringan? Itu yang kita uji lewat rumusan masalah di slide berikutnya.

**Inti yang Harus Disampaikan**
- Melanjutkan temuan Tugas 2: SimpleRNN gagal menjaga konteks panjang, sehingga kita naik ke perbandingan LSTM dan IndoBERT.
- Perbedaan mendasar cara kerja: LSTM memproses kata secara berurutan dan belajar representasi kata dari nol, sedangkan IndoBERT melihat seluruh kata sekaligus dan membawa pengetahuan bahasa dari pretraining 4 miliar kata (Indo4B).
- Ada pertukaran mendasar antara ukuran model LSTM yang ringan (~831 ribu parameter) dengan kapasitas besar IndoBERT (124,4 juta parameter).

**Catatan Penyampaian**
- Durasi target: ~60 detik.
- Tunjuk kartu sebelah kiri (hijau toska) saat membahas LSTM, lalu kartu sebelah kanan (biru) saat membahas IndoBERT.
- Hindari menjelaskan rumus gerbang LSTM atau rumus matriks Q, K, V pada Transformer; cukup jelaskan intuisi cara kedua model membaca kalimat.

---

### Slide 3 — Rumusan Masalah dan Tujuan Eksperimen

**Naskah Presentasi**

Agar eksplorasinya terarah, saya menyusun lima pertanyaan utama yang ingin dijawab lewat eksperimen. Pertama, soal konvergensi: seberapa cepat masing-masing model mencapai titik performa terbaiknya, dan di epoch berapa mereka mulai menghafal data latih atau mengalami overfitting? Kedua, soal learning rate: kenapa LSTM butuh langkah pembaruan bobot yang jauh lebih besar dibanding IndoBERT yang justru harus dilatih dengan learning rate sangat kecil?

Ketiga, kita ingin melihat dampak hyperparameter lain, seperti ukuran batch, dropout untuk mencegah overfitting, ukuran dimensi model, sampai efek pemotongan panjang kalimat atau truncation. Keempat, masuk ke aspek praktis di dunia nyata lewat eksperimen low-resource O1 dan benchmark inferensi O3: seberapa tahan kedua model kalau data latihnya kita pangkas drastis jadi 2.000 sampel saja, dan kapan LSTM sebenarnya masih jauh lebih masuk akal untuk dipakai di server produksi? Terakhir, yang kelima, kita membedah kesalahan prediksi model, terutama pada kalimat yang mengandung kata negasi seperti "tidak" atau "kurang". Seluruh pertanyaan ini diuji dengan prinsip One-Factor-at-a-Time pada tiga random seed supaya kita tahu pasti faktor mana yang menyebabkan perubahan performa.

**Inti yang Harus Disampaikan**
- Lima fokus eksplorasi mencakup dinamika konvergensi, perbedaan ekstrem learning rate, sensitivitas hyperparameter, skenario data terbatas serta kecepatan inferensi, hingga analisis kalimat bernegasi.
- Seluruh pengujian memakai pendekatan One-Factor-at-a-Time (OFAT), artinya setiap kali menguji satu variabel, variabel lain dikunci sama persis dengan baseline.

**Catatan Penyampaian**
- Durasi target: ~55 detik.
- Jangan terpaku membaca teks di kelima kartu; rangkum secara mengalir sebagai "peta jalan" dari apa yang akan dilihat audiens di slide-slide hasil nanti.

---

### Slide 4 — Dataset dan Karakteristik Data

**Naskah Presentasi**

Sekarang kita masuk ke dataset yang digunakan, yaitu Indonesian_sentiment yang berisi 11.324 ulasan kuliner, film, dan tempat wisata berbahasa Indonesia. Dataset ini sudah terbagi secara resmi menjadi 7.926 data latih, 1.132 data validasi, dan 2.266 data uji. Waktu saya periksa di tahap eksplorasi awal, datanya bersih: tidak ada nilai kosong dan tidak ada kebocoran kalimat yang sama persis antar-split.

Sebelum lanjut, ada satu keputusan metodologis yang perlu saya jelaskan di kartu tengah. Di Tugas 2 sebelumnya kita sempat mengenal dataset berita IndoSum. Namun setelah saya periksa isi file lokalnya, IndoSum hanya berisi pasangan paragraf berita dan ringkasannya tanpa label kategori atau kelas sama sekali. Kalau kita memaksakan membuat label buatan sendiri dengan aturan kata kunci, hasilnya akan bias dan tidak valid untuk menguji klasifikasi. Karena itu, IndoSum tidak digunakan dan kita fokus mendalami Indonesian_sentiment.

Hal penting lainnya terlihat di grafik Panel A di bagian bawah. Proporsi kelas di dataset ini tidak seimbang, sekitar 65 persen positif dan 35 persen negatif. Akibatnya, kalau ada model bodoh yang kerjanya hanya menebak semua ulasan sebagai "Positif", akurasinya sudah langsung mencapai 64,74 persen, padahal dia gagal total mengenali ulasan negatif. Di kondisi seperti ini, metrik Accuracy bisa menipu. Karena itulah saya menetapkan Macro F1 sebagai metrik utama penentu model terbaik, karena Macro F1 memberikan bobot penilaian yang sama rata antara kelas positif dan kelas negatif.

**Inti yang Harus Disampaikan**
- Dataset `Indonesian_sentiment` (11.324 sampel) memiliki pembagian train, dev, dan test yang bersih tanpa kebocoran data.
- Alasan ilmiah menolak `IndoSum`: dataset tersebut dirancang untuk peringkasan teks dan tidak memiliki label kelas asli.
- Alasan memilih Macro F1 di atas Accuracy: proporsi kelas timpang (~65:35), sehingga Macro F1 lebih jujur dalam mengukur kemampuan model pada kedua kelas.

**Catatan Penyampaian**
- Durasi target: ~65 detik.
- Tunjuk grafik batang Panel A di kiri bawah untuk memperlihatkan ketimpangan batang hijau (Positif) dan abu-abu (Negatif).
- Sebutkan kontras angka baseline mayoritas: akurasi 64,74 persen tetapi Macro F1 hanya 39,30 persen.

---

### Slide 5 — Tahapan Preprocessing dan Satuan Panjang Token

**Naskah Presentasi**

Masih terkait karakteristik data, waktu membandingkan LSTM dan IndoBERT kita tidak bisa langsung menyamakan batas potongan panjang kalimat atau `max_len` begitu saja, karena cara kedua model memecah kata itu berbeda. Di tabel atas saya memisahkan tiga cara hitung panjang teks pada data latih.

Untuk LSTM, kita memakai tokenisasi kata berbasis regex yang memisahkan kata utuh. Di sini stopwords sengaja tidak saya hapus, supaya kata penentu sentimen seperti "tidak", "bukan", atau "kurang" tidak hilang. Kosakatanya juga dibangun murni hanya dari data latih dengan minimal kemunculan dua kali, menghasilkan 7.127 token unik. Kalau kita lihat baris kedua tabel, 95 persen ulasan versi token LSTM panjangnya maksimal 64 kata. Jadi saat kita pasang `max_len` 64 untuk LSTM, hanya sekitar 4 persen ulasan yang ujungnya terpotong.

Sebaliknya, IndoBERT menggunakan tokenisasi subword WordPiece. Kata berimbuhan atau kata tidak baku sering dipecah menjadi beberapa potongan subword plus tambahan token khusus di awal dan akhir kalimat. Akibatnya, kalimat yang sama ketika diubah ke token IndoBERT menjadi lebih panjang. Kalau IndoBERT dipaksa memakai `max_len` 64 seperti LSTM, ada 18,50 persen ulasan yang terpotong, seperti yang terlihat pada garis biru di grafik bawah. Supaya perbandingannya adil dan informasi kalimat di IndoBERT tidak banyak terbuang, baseline IndoBERT ditetapkan memakai `max_len` 128 yang hanya memotong 0,01 persen data, sementara variasi pemotongan ke 64 dan 32 tetap kita uji di tahap eksperimen.

**Inti yang Harus Disampaikan**
- Tokenisasi kata pada LSTM dan subword WordPiece pada IndoBERT menghasilkan jumlah token yang berbeda untuk kalimat yang sama.
- Pada `max_len=64`, LSTM hanya memotong 4,05% sampel, sedangkan IndoBERT memotong 18,50% sampel karena pemecahan subword.
- Itulah alasan ilmiah mengapa baseline LSTM menggunakan `max_len=64` dan baseline IndoBERT menggunakan `max_len=128`, serta mengapa stopwords dipertahankan.

**Catatan Penyampaian**
- Durasi target: ~70 detik.
- Tunjuk angka `4,05%` vs `18,50%` pada kolom `Trunc. max_len=64` di tabel, lalu arahkan pandangan audiens ke kurva garis di grafik bawah.
- Tekankan bahwa kosakata 7.127 token LSTM dibangun hanya dari `train.csv` agar tidak terjadi kebocoran informasi dari data uji.

---

### Slide 6 — Arsitektur LSTM untuk Klasifikasi Teks

**Naskah Presentasi**

Selanjutnya kita lihat bagaimana arsitektur LSTM dirancang di eksperimen ini. Secara keseluruhan, model baseline `L0` memiliki sekitar 830 ribu parameter, dan menariknya hampir 86 persen dari parameter tersebut berada di lapisan pertama, yaitu matriks Embedding berukuran 7.127 kali 100 dimensi. Artinya, sebagian besar beban belajar LSTM memang dihabiskan untuk mengenali makna kata dari nol.

Ada tiga detail teknis penting yang saya terapkan agar eksperimen LSTM ini benar-benar valid. Pertama, soal Dropout. Di PyTorch, parameter dropout bawaan di dalam modul `nn.LSTM` sebenarnya tidak aktif kalau kita hanya memakai satu layer LSTM. Kalau kita tidak hati-hati, eksperimen variasi dropout tidak akan mengubah apa-apa. Karena itu, saya memasang dua layer `nn.Dropout` secara eksplisit di luar sel LSTM, yaitu tepat setelah embedding dan tepat sebelum lapisan klasifikasi akhir.

Kedua, kita menggunakan mekanisme `pack_padded_sequence`. Tujuannya sederhana: karena panjang ulasan berbeda-beda, kalimat yang pendek biasanya diberi token bantalan atau padding. Dengan `pack_padded_sequence`, LSTM berhenti memproses tepat di kata terakhir kalimat asli, sehingga token padding tidak ikut mengotori memori akhir model. Ketiga, semua run dilengkapi pemotongan gradien atau `clip_grad_norm` di angka 1,0 agar pelatihan tetap stabil meskipun kita mencoba learning rate yang tinggi.

**Inti yang Harus Disampaikan**
- Alur kerja 6 tahap `LSTMClassifier` dengan total 830.718 parameter (mayoritas ada di lapisan Embedding yang belajar dari nol).
- Alasan teknis pemasangan dua layer `nn.Dropout` eksplisit (karena dropout internal PyTorch tidak jalan pada LSTM 1-layer) dan `pack_padded_sequence` (agar token padding tidak merusak representasi kalimat).
- Penggunaan `gradient clipping` untuk menjaga stabilitas saat melatih jaringan rekuren.

**Catatan Penyampaian**
- Durasi target: ~65 detik.
- Ikuti alur blok diagram dari kiri ke kanan secara singkat, lalu fokuskan penjelasan pada ketiga kartu di bawahnya.
- Penjelasan tentang dropout eksplisit dan `pack_padded_sequence` biasanya sangat diapresiasi dosen karena menunjukkan pemahaman implementasi PyTorch yang mendalam.

---

### Slide 7 — Arsitektur IndoBERT (Transformer)

**Naskah Presentasi**

Sekarang kita bandingkan dengan arsitektur IndoBERT di Slide 7. Di sini kita menggunakan model `indobenchmark/indobert-base-p1` yang tersusun atas 12 lapis Transformer Encoder dengan total 124,4 juta parameter, atau sekitar 150 kali lipat lebih besar daripada model LSTM tadi. Ketika kalimat masuk sebagai urutan subword, seluruh kata langsung saling bertukar informasi secara dua arah di setiap lapis, lalu rangkuman konteks kalimat pada token `[CLS]` di bagian depan diteruskan ke satu lapisan linear kecil berisi 1.538 parameter baru untuk menebak sentimen positif atau negatif.

Karena ukuran modelnya besar sedangkan eksperimen dijalankan di GPU laptop RTX 2050 yang VRAM-nya hanya 4 GB, kita perlu strategi khusus agar tidak kehabisan memori atau out-of-memory. Setelah melakukan pengujian VRAM di tahap awal, saya menerapkan dua optimisasi utama. Pertama, memanfaatkan presisi `bfloat16` bawaan arsitektur GPU Ampere yang memangkas pemakaian memori hampir separuh tanpa mengorbankan kestabilan angka. Kedua, menggunakan *gradient accumulation*: GPU memproses batch fisik berisi 8 kalimat setiap langkah, lalu mengakumulasikan gradiennya sebanyak 2 kali sebelum memperbarui bobot, sehingga secara matematis setara dengan ukuran batch efektif 16. Dengan cara ini, pemakaian VRAM tertahan aman di kisaran 2,54 GB dari kapasitas 4 GB.

**Inti yang Harus Disampaikan**
- IndoBERT memiliki 124,4 juta parameter yang sudah terlatih, sehingga saat fine-tuning kita hanya menambahkan 1.538 parameter baru di bagian kepala klasifikasi.
- Strategi rekayasa memori agar IndoBERT berjalan mulus di GPU 4 GB VRAM: presisi `bfloat16` dan `gradient accumulation` (batch fisik 8 dikali akumulasi 2 = batch efektif 16).

**Catatan Penyampaian**
- Durasi target: ~65 detik.
- Tunjuk kontras ukuran parameter: 830 ribu pada LSTM melawan 124,4 juta pada IndoBERT.
- Tekankan bahwa penggunaan `bfloat16` dan `gradient accumulation` membuktikan model sekelas BERT tetap bisa dieksplorasi secara penuh di perangkat keras mahasiswa dengan pengaturan yang tepat.

---

### Slide 8 — Rancangan Eksperimen dan Protokol Seleksi Ketat

**Naskah Presentasi**

Sebelum melihat tabel hasil, di Slide 8 ini saya ingin menjelaskan aturan main eksperimennya supaya hasil perbandingan nanti benar-benar bisa dipertanggungjawabkan. Seluruh eksperimen mengikuti prinsip *One-Factor-at-a-Time*. Pada Tahap P2 untuk LSTM, kita punya 13 konfigurasi yang memvariasikan learning rate, batch size, dropout, dimensi hidden, panjang pemotongan kalimat, dan dimensi embedding. Karena pelatihan LSTM relatif cepat, ke-13 konfigurasi ini semuanya dijalankan penuh pada 3 random seed, yaitu 42, 100, dan 2026, sehingga total ada 39 run.

Untuk IndoBERT di Tahap P3 dan P4, satu run membutuhkan waktu sekitar 11 menit. Karena itu, baseline `B0` dijalankan penuh 3 seed, lalu ketujuh variasi hyperparameter diuji lebih dulu pada seed 42 sebagai tahap *screening*. Aturan objektif yang saya tetapkan sebelum eksperimen dimulai adalah: variasi mana pun yang di seed 42 berhasil mengalahkan skor Macro F1 `B0` seed 42, yaitu 95,8826 persen, otomatis wajib dijalankan pada dua seed tambahan untuk konfirmasi.

Poin yang paling krusial ada di kotak bawah: selama 55 run pencarian model terbaik ini, file `test.csv` dikunci rapat dan sama sekali tidak pernah disentuh. Pemilihan epoch terbaik maupun penetapan model juara `L-best` dan `B-best` seratus persen hanya melihat skor Macro F1 di `dev.csv`. Data uji `test.csv` baru dibuka satu kali saja di Tahap P5.

**Inti yang Harus Disampaikan**
- Total 55 run pelatihan terkontrol: 39 run LSTM (13 konfigurasi x 3 seed) dan 16 run IndoBERT (baseline 3 seed + screening variasi + konfirmasi 3 seed bagi kandidat unggulan).
- Protokol bebas kebocoran data (*anti-data leakage*): seluruh keputusan pemilihan hyperparameter dan checkpoint terbaik hanya menggunakan `dev.csv`, sedangkan `test.csv` baru dievaluasi satu kali di akhir.

**Catatan Penyampaian**
- Durasi target: ~65 detik.
- Tekankan bagian kotak biru tua di bawah karena isolasi `test.csv` adalah standar emas metodologi machine learning yang sering diuji oleh dosen.

---

### Slide 9 — Hasil Eksperimen LSTM (Tahap P2 — dev.csv)

**Naskah Presentasi**

Nah, sekarang kita lihat apa yang terjadi pada 39 run LSTM di data validasi. Dari tabel dan kedua grafik di bawah, ada beberapa pola menarik yang langsung menjawab pertanyaan rumusan masalah kita tadi.

Pertama, soal learning rate, yang bisa kita amati di kurva kiri bawah. Ketika learning rate diturunkan ke `1e-4` pada garis abu-abu, pergerakan belajarnya terlalu lambat untuk menggeser bobot embedding yang awalnya acak, sehingga dalam 20 epoch model mengalami *underfitting* dan tertahan di 87,76 persen. Sebaliknya, ketika learning rate dinaikkan ke `1e-2` pada konfigurasi `L-LR2` (garis oranye), model justru langsung melesat sejak epoch awal, mencapai puncak rata-rata Macro F1 tertinggi di **92,33 persen** sekitar epoch ke-7 atau ke-8, dan konsisten mengungguli baseline di ketiga seed. Memang setelah epoch ke-10 kurva validasi loss-nya mulai naik karena overfitting, tetapi karena kita menyimpan checkpoint berdasarkan Macro F1 validasi terbaik, kita mendapatkan model yang paling optimal sekaligus waktu konvergensi yang cepat.

Temuan kedua terlihat pada eksperimen ukuran batch dan dropout. Ketika ukuran batch diperbesar ke 128 pada `L-BS2`, waktu latihnya memang jauh lebih singkat, hanya 16,6 detik. Namun, karena data dibagi ke kantong-kantong yang besar, jumlah langkah pembaruan bobot selama 20 epoch menyusut empat kali lipat, sehingga akurasinya ikut turun ke 90,55 persen. Sementara itu, ketika dropout dimatikan sepenuhnya pada `L-DO1`, loss di data latih turun hampir menyentuh nol, tetapi performanya di data validasi jatuh karena model sekadar menghafal kalimat latih. Berdasarkan aturan seleksi rata-rata Macro F1 validasi tertinggi, **`L-LR2` (`lr = 1e-2`)** resmi ditetapkan sebagai model terbaik LSTM atau **`L-best`**.

**Inti yang Harus Disampaikan**
- Learning rate `1e-2` (`L-LR2`) menjadi konfigurasi terbaik LSTM (`L-best`) dengan Validation Macro F1 **92,33% ± 0,30%** dan konvergensi cepat (rata-rata epoch 7,67).
- Bukti empiris peran jumlah update bobot (`bs=128` cepat tetapi kurang update sehingga skor turun ke 90,55%) dan pentingnya regularisasi dropout (tanpa dropout terjadi overfitting paling parah).
- Pemotongan kalimat terlalu pendek (`max_len=16`, memotong 75% kalimat) menjatuhkan performa ke 87,99%, membuktikan informasi penentu sentimen banyak berada di bagian tengah hingga akhir ulasan.

**Catatan Penyampaian**
- Durasi target: ~85 detik.
- Tunjuk baris kedua tabel yang diberi warna sorot hijau muda (`L-LR2`), lalu tunjuk grafik kiri bawah untuk memperlihatkan kontras garis oranye (`1e-2`) vs abu-abu (`1e-4`), dan grafik kanan bawah untuk melihat urutan peringkat ke-13 konfigurasi.

---

### Slide 10 — Hasil Eksperimen IndoBERT (Tahap P3–P4 — dev.csv)

**Naskah Presentasi**

Sekarang kita beralih ke hasil IndoBERT di Slide 10, dan di sinilah kontras perilaku antara model yang belajar dari nol dengan model *pretrained* terlihat sangat mencolok. Kalau tadi LSTM justru bagus saat diberi learning rate besar, pada IndoBERT hal sebaliknya yang terjadi. Coba perhatikan grafik kiri bawah pada garis merah putus-putus, yaitu konfigurasi `B-LR3` dengan learning rate `1e-4`. Begitu diberi learning rate yang agak besar, kurva validasi IndoBERT langsung bergejolak tajam dan anjlok di epoch ke-3. Kenapa? Karena langkah pembaruan yang terlalu kasar justru merusak susunan pengetahuan bahasa dari korpus Indo4B yang sudah mapan di dalam 124 juta parameternya. IndoBERT baru bekerja sangat baik pada learning rate yang halus, yaitu di kisaran `1e-5` sampai `2e-5`, dan hanya butuh 1 sampai 4 epoch untuk konvergen.

Dari tahap screening di seed 42, ada tiga konfigurasi yang berhasil melewati baseline `B0` dan lanjut ke pengujian penuh 3 seed, yaitu `B-WD1` (tanpa weight decay) di **96,10 persen**, `B-LR1` (`lr = 1e-5`) di **96,07 persen**, serta `B-WD2` (`wd = 0,1`) di **96,05 persen**.

Namun, ada satu catatan metodologis yang sangat penting di kotak biru muda tengah. Selisih rata-rata di antara ketiga kandidat teratas ini kurang dari 0,06 poin, atau setara selisih kurang dari satu kalimat pada 1.132 data validasi. Setelah diuji dengan *paired bootstrap*, rentang kepercayaan selisih ketiganya masih mencakup angka nol. Artinya, **`B-WD1`, `B-LR1`, dan `B-WD2` secara ilmiah berstatus *statistical tie* atau seri secara statistik**. Jadi saya tidak mengklaim bahwa menghilangkan weight decay terbukti lebih unggul secara statistik, melainkan kita memilih **`B-WD1`** sebagai **`B-best`** semata-mata karena kita harus patuh pada aturan objektif yang sudah ditetapkan di awal, yaitu memilih rata-rata Validation Macro F1 tertinggi sebelum menyentuh data uji. Selain itu, lewat micro-benchmark batch fisik di grafik kanan bawah, terlihat bahwa menaikkan ukuran batch fisik dari 4 ke 8 hingga 16 meningkatkan kecepatan pemrosesan secara konsisten dari 41,5 menjadi 65,5 sampel per detik.

**Inti yang Harus Disampaikan**
- Kontras perilaku learning rate: IndoBERT konvergen sejak epoch 1 sampai 2 pada LR kecil (`1e-5` sampai `2e-5`), tetapi mengalami kerusakan representasi (*catastrophic forgetting/destabilization*) ketika LR dinaikkan ke `1e-4`.
- Kejujuran ilmiah terkait **statistical tie**: `B-WD1` (96,10%), `B-LR1` (96,07%), dan `B-WD2` (96,05%) setara secara statistik pada data validasi; `B-WD1` dipilih sebagai `B-best` murni mengikuti aturan objektif nilai rata-rata tertinggi.
- Pemotongan panjang subword ke 32 (`B-ML1`) menurunkan F1 ke 94,24% karena memotong lebih dari separuh ulasan.

**Catatan Penyampaian**
- Durasi target: ~90 detik.
- Tekankan istilah **statistical tie** di kotak tengah. Ini poin penting yang menunjukkan kamu paham cara membaca variasi statistik dan tidak membuat klaim berlebihan.
- Tunjuk kurva merah pada grafik kiri bawah (`B-LR3`) sebagai bukti visual destabilisasi bobot pretrained.

---

### Slide 11 — Perbandingan Final pada Test Set (test.csv, N = 2.266)

**Naskah Presentasi**

Setelah `L-best` (`L-LR2`) dan `B-best` (`B-WD1`) dikunci dari tahap validasi, barulah kita membuka `test.csv` yang berisi 2.266 sampel untuk evaluasi final satu kali di Slide 11. Sebagai titik acuan tambahan, saya juga menyertakan dua metode pembanding klasik, yaitu *Majority Class Baseline* dan *TF-IDF bigram + Logistic Regression*.

Ada dua temuan menarik kalau kita membaca tabel ini secara berurutan. Pertama, coba bandingkan baris kedua dan baris ketiga: metode klasik TF-IDF + Logistic Regression yang waktu latihnya kurang dari 1 detik ternyata sudah mampu meraih Macro F1 **90,31 persen**, sedangkan LSTM terbaik kita berada di **90,99 persen** dengan waktu latih sekitar 54 detik. Artinya, pada ulasan pendek seperti ini, jaringan saraf LSTM yang dilatih dari nol hanya unggul tipis 0,68 poin di atas metode statistik klasik berbasis frekuensi kata.

Lompatan performa yang benar-benar besar baru terlihat ketika kita masuk ke baris keempat, yaitu IndoBERT `B-WD1` yang mencapai rata-rata Macro F1 **95,00 persen** (atau **95,40 persen** jika ketiga seed digabung secara ensemble). Itu berarti IndoBERT unggul **+4,02 poin Macro F1** di atas LSTM, sekaligus memangkas hampir separuh kesalahan prediksi yang dibuat oleh LSTM. Selain lebih akurat, simpangan baku IndoBERT antar-seed juga hampir tiga kali lebih kecil, yaitu 0,22 persen dibanding 0,62 persen pada LSTM, yang menandakan hasil fine-tuning IndoBERT jauh lebih konsisten. Tentu saja, seperti yang terlihat di grafik kanan bawah, keunggulan 4 poin ini dibayar dengan waktu pelatihan sekitar 12 kali lebih lama, yakni rata-rata 650 detik per seed.

**Inti yang Harus Disampaikan**
- Pada `test.csv`, IndoBERT `B-WD1` meraih **95,00% ± 0,22%** (Ensemble **95,40%**), unggul **+4,02 poin** atas LSTM `L-LR2` (**90,99% ± 0,62%**, Ensemble **91,85%**).
- Temuan kritis: LSTM yang dilatih dari nol hanya unggul tipis (+0,68 poin) atas baseline klasik TF-IDF + Logistic Regression (90,31%), sehingga manfaat nyata deep learning pada dataset ini baru muncul lewat transfer learning IndoBERT.
- IndoBERT hampir 3 kali lebih stabil antar-seed dibanding LSTM, namun membutuhkan waktu training ~12 kali lebih lama.

**Catatan Penyampaian**
- Durasi target: ~80 detik.
- Tunjuk perbandingan tiga angka berurutan di kolom Test Macro F1: `90,31%` (TF-IDF) -> `90,99%` (LSTM) -> `95,00%` (IndoBERT).
- Jika ada yang bertanya mengapa selisih rata-rata ditulis `+4,02` poin padahal `95,00 - 90,99 = 4,01`, jelaskan singkat bahwa angka `+4,02` berasal dari pengurangan presisi 4 desimal sebelum pembulatan (`95,0038% - 90,9885% = 4,0153%`).

---

### Slide 12 — Analisis Statistik: Paired Bootstrap CI & Uji McNemar

**Naskah Presentasi**

Mungkin muncul pertanyaan: apakah keunggulan sekitar 4 poin di test set tadi benar-benar bermakna, atau jangan-jangan hanya kebetulan pada sampel data uji ini? Untuk menjawabnya secara ilmiah, di Slide 12 saya melakukan dua pengujian statistik berpasangan pada 2.266 sampel uji yang sama.

Di kartu sebelah kiri, kita menggunakan *Paired Bootstrap* dengan 2.000 kali pengambilan sampel ulang. Tujuannya adalah melihat rentang kepercayaan 95 persen dari selisih skor Macro F1 IndoBERT dikurangi LSTM. Hasilnya konsisten: baik pada Seed 42, Seed 100, Seed 2026, maupun pada model gabungan Ensemble yang selisihnya **+3,55 persen**, seluruh batas bawah interval kepercayaannya berada jauh di atas angka nol, yakni minimal di atas +2 persen. Karena angka nol tidak pernah masuk ke dalam rentang tersebut, kita bisa menyimpulkan bahwa keunggulan IndoBERT atas LSTM bukan faktor kebetulan.

Di kartu sebelah kanan, kita membedah lebih dalam lewat *Uji McNemar* dengan melihat kasus di mana kedua model berbeda pendapat. Dari 2.266 ulasan uji, keduanya sama-sama benar di 2.063 ulasan dan sama-sama salah di 57 ulasan. Nah, yang menentukan adalah 146 ulasan sisanya ketika kedua model tidak sepakat: tercatat ada **108 ulasan di mana IndoBERT berhasil menebak dengan benar saat LSTM salah**, tetapi hanya ada **38 ulasan di mana LSTM benar saat IndoBERT salah**. Rasio kemenangan hampir 3 banding 1 ini menghasilkan nilai chi-square 32,61 dengan *p-value* $1,13 \times 10^{-8}$, sangat jauh di bawah batas 0,001. Jadi baik dari sisi selisih metrik maupun pola ketidaksepakatan prediksi, IndoBERT terbukti unggul secara meyakinkan.

**Inti yang Harus Disampaikan**
- Tujuan pengujian statistik adalah memastikan keunggulan IndoBERT pada data uji bukan sekadar fluktuasi sampel.
- *Paired Bootstrap 95% CI* membuktikan selisih Macro F1 selalu bernilai positif di atas nol pada seluruh seed dan ensemble (`+3,55% [+2,41%, +4,67%]`).
- *Uji McNemar* memperlihatkan asimetri ketidaksepakatan yang tajam: 108 kali IndoBERT mengoreksi kesalahan LSTM, berbanding hanya 38 kali sebaliknya ($p = 1,13 \times 10^{-8}$).

**Catatan Penyampaian**
- Durasi target: ~75 detik.
- Jangan membahas rumus chi-square atau algoritma resampling bootstrap; fokuskan perhatian audiens pada perbandingan angka **108 lawan 38 sampel** di tabel kanan yang sangat mudah dibayangkan secara intuitif.

---

### Slide 13 — Eksperimen Low-Resource O1 (2.000 Sampel Train Stratified)

**Naskah Presentasi**

Selanjutnya di Slide 13, kita menguji pertanyaan keempat yang sangat relevan dengan kondisi proyek nyata: bagaimana kalau kita tidak punya 8.000 data berlabel, melainkan hanya punya 2.000 sampel data latih? Di eksperimen *low-resource* O1 ini, saya memangkas data latih sebesar 75 persen menjadi 2.000 sampel secara *stratified* agar proporsi kelasnya tetap sama. Satu hal penting yang saya jaga ketat di sini adalah kosakata LSTM wajib dibangun ulang murni dari 2.000 sampel tersebut, sehingga ukuran kamus katanya menyusut lebih dari separuh, dari 7.127 token menjadi hanya **3.254 token**.

Dampaknya terlihat sangat kontras di tabel atas dan grafik kiri bawah. Karena LSTM belajar dari nol, ketika data latihnya dikurangi menjadi 2.000 sampel, banyak sekali kata di data uji yang menjadi kata asing atau *out-of-vocabulary*. Akibatnya, Macro F1 LSTM jatuh cukup dalam sebesar **4,00 poin**, turun dari 90,99 persen ke **86,98 persen**.

Sebaliknya, apa yang terjadi pada IndoBERT? Karena IndoBERT sudah mengenal kosakata dan struktur bahasa Indonesia dari pretraining Indo4B, pengurangan data latih sebesar 75 persen tadi hampir tidak menggoyahkan performanya. Skor IndoBERT hanya turun tipis **0,67 poin**, dari 95,00 persen menjadi **94,33 persen**, sehingga jurang keunggulan IndoBERT atas LSTM kini melebar menjadi **+7,35 poin Macro F1**. Temuan ini memberi pesan praktis yang jelas: semakin sedikit data berlabel yang kita miliki, semakin besar manfaat menggunakan *pretrained model* seperti IndoBERT.

**Inti yang Harus Disampaikan**
- Saat data latih dipangkas 75% menjadi 2.000 sampel, kosakata LSTM menyusut dari 7.127 menjadi 3.254 token sehingga performanya anjlok **−4,00 poin** ke **86,98%**.
- IndoBERT sangat tahan terhadap kelangkaan data dan hanya turun **−0,67 poin** ke **94,33%**, memperlebar keunggulan atas LSTM menjadi **+7,35 poin**.
- Ini adalah bukti empiris terkuat mengenai manfaat *transfer learning* ketika biaya pelabelan data di dunia nyata terbatas.

**Catatan Penyampaian**
- Durasi target: ~70 detik.
- Tunjuk grafik Panel A di sebelah kiri bawah: perhatikan bagaimana kemiringan garis hijau (LSTM) turun tajam saat sampel berkurang ke 2.000, sedangkan garis biru (IndoBERT) hampir mendatar.

---

### Slide 14 — Benchmark Inferensi GPU vs CPU (O3)

**Naskah Presentasi**

Kalau dari tadi IndoBERT terlihat unggul terus, lalu kapan LSTM masih layak kita pilih? Jawabannya ada di Slide 14 ketika kita mengukur kecepatan inferensi atau waktu prediksi di GPU dan CPU pada skenario batch 64 maupun satu per satu (batch 1).

Kalau server kita memiliki GPU CUDA dan memproses data secara *batching* 64 kalimat sekaligus, IndoBERT sebenarnya masih cukup cepat, mampu memproses sekitar **458 sampel per detik** atau sekitar 2,18 milidetik per kalimat. Namun begitu kita pindah ke lingkungan **tanpa GPU atau CPU-only**, kondisinya berbalik drastis. Pada CPU dengan ukuran batch 64, LSTM mampu melesat memproses **6.837 kalimat per detik** (hanya 0,15 milidetik per kalimat), sedangkan IndoBERT tertahan di **18,7 kalimat per detik** atau sekitar **365 kali lebih lambat**. Bahkan untuk pemrosesan satu kalimat secara langsung di CPU (`bs=1`), LSTM selesai dalam 1,22 milidetik sedangkan IndoBERT membutuhkan 43,07 milidetik.

Sebagai bentuk transparansi laporan, di catatan bawah tabel saya juga mencantumkan dua fenomena menarik pada pengukuran IndoBERT di CPU. Pertama, untuk `CPU bs=64`, angka median *End-to-End* tercatat 53,39 milidetik, sedikit lebih rendah sekitar 2 persen dibanding *Model-Only* 54,46 milidetik. Ini bukan karena tahapan preprocessing mengurangi waktu, sebab biaya tokenisasi WordPiece aslinya hanya 0,085 milidetik, melainkan karena satu kali sapuan penuh 2.266 sampel dengan IndoBERT di CPU memakan waktu sekitar 2 menit penuh, sehingga terdapat fluktuasi normal dari suhu prosesor dan penjadwalan sistem operasi antar-pengulangan. Kedua, di CPU terlihat `bs=64` sedikit lebih lambat per sampelnya dibanding `bs=1` (53,39 ms lawan 43,07 ms) karena pada batch 64 sistem harus melakukan *dynamic padding* mengikuti kalimat terpanjang di dalam batch, sehingga CPU ikut menghitung banyak token padding yang tidak ada ketika kalimat diproses satu per satu.

**Inti yang Harus Disampaikan**
- Terdapat pertukaran besar antara akurasi dan kecepatan: di CPU (`bs=64`), LSTM **~365 kali lebih cepat** daripada IndoBERT (`6.837` vs `18,7` sampel/detik).
- Implikasi praktis: jika aplikasi harus berjalan di server CPU berbiaya rendah atau membutuhkan respons milidetik dengan trafik ribuan teks per detik, LSTM (atau TF-IDF) jauh lebih rasional dibanding IndoBERT standar.
- Transparansi metodologis atas variasi ~2% pada median `IndoBERT CPU bs=64` (akibat fluktuasi termal/OS selama eksekusi ~2 menit per repetisi) serta efek *dynamic padding* pada CPU.

**Catatan Penyampaian**
- Durasi target: ~85 detik.
- Tunjuk grafik batang berlogaritma di bagian bawah untuk memperlihatkan seberapa jauh jarak tinggi batang biru (IndoBERT) dan batang hijau (LSTM), terutama pada kelompok CPU di sisi kanan.
- Sampaikan penjelasan tentang catatan bintang (`*`) dengan tenang; dosen penguji sangat menghargai mahasiswa yang menyadari dan mampu menjelaskan anomali kecil pada alat ukurnya.

---

### Slide 15 — Analisis Negasi dan Bedah Kesalahan Prediksi

**Naskah Presentasi**

Sekarang kita masuk ke Slide 15 untuk melihat *mengapa* prediksi kedua model bisa berbeda dengan membedah subkelompok kalimat yang mengandung kata negasi, seperti "tidak", "bukan", "kurang", atau "jangan". Dari 2.266 data uji, ternyata ada 965 ulasan yang memuat kata negasi. Di subkelompok negasi ini, skor Macro F1 kedua model sama-sama lebih rendah dibanding kalimat tanpa negasi, tetapi IndoBERT tetap unggul di **92,92 persen** berbanding **90,71 persen** pada LSTM.

Untuk melihat perbedaannya secara konkret, saya mengangkat tiga kasus nyata dari data uji di kartu tengah. Kasus pertama (`id=65`) adalah contoh ketika IndoBERT benar dan LSTM salah: kalimatnya berbunyi *"sepatu nike yang aku beli online jelek sekali tapi aku tidak marah dan tetap memakai nya"*, dengan label asli Positif. Di sini LSTM terkecoh oleh kata *"jelek sekali"* di bagian awal dan langsung menebak Negatif. Sebaliknya, berkat perhatian dua arahnya, IndoBERT berhasil menangkap klausa pertentangan *"tapi aku tidak marah"* di paruh kedua kalimat sehingga menebak Positif dengan tepat.

Namun kita juga harus objektif: di kartu kedua (`id=340`), **IndoBERT tidak menyelesaikan seluruh persoalan negasi dengan sempurna**. IndoBERT masih melakukan 67 kesalahan pada kalimat bernegasi. Contohnya pada kalimat yang memuat negasi ganda *"sebagai orang yang tidak pernah benci beliau jelas saja bingung kepada mereka..."*. Karena di dalam kalimat itu bertumpuk kata-kata bernuansa negatif seperti *"menghina"*, *"benci"*, dan *"bingung"*, IndoBERT pun ikut terkecoh menebak Negatif.

Terakhir di kartu ketiga (`id=604` dan `id=380`), waktu saya memeriksa 38 sampel di mana IndoBERT disalahkan oleh label dataset, ternyata ditemukan adanya **label noise** atau kesalahan pelabelan dari pembuat dataset aslinya. Misalnya ulasan yang jelas-jelas menulis *"tergolong mahal... tidak direkomendasikan"* atau *"keras dan kering sekali, tidak ada yang istimewa"*, di dataset tercatat berlabel Positif. Di kasus seperti ini, prediksi Negatif dari IndoBERT sebenarnya justru sudah sesuai dengan makna kalimatnya.

**Inti yang Harus Disampaikan**
- Kalimat bernegasi ($N=965$) lebih sulit bagi kedua model dibanding kalimat tanpa negasi ($N=1.301$), di mana IndoBERT unggul `92,92%` vs `90,71%` pada subkelompok negasi.
- IndoBERT unggul dalam menghubungkan klausa kontras jarak menengah (`id=65`), namun **tidak sempurna** dan masih gagal pada konstruksi negasi ganda yang kompleks (`id=340`).
- Ditemukan bukti *label noise* pada dataset asli (`id=604` dan `id=380`), di mana ulasan keluhan eksplisit tercatat berlabel Positif.

**Catatan Penyampaian**
- Durasi target: ~90 detik.
- Slide ini adalah salah satu bagian paling menarik secara kualitatif; bacakan potongan kalimat `id=65` dan `id=604` dengan intonasi yang jelas agar audiens langsung merasakan bedanya.
- Jangan lupa menegaskan bahwa IndoBERT masih membuat 67 kesalahan pada kalimat negasi agar tidak terkesan mengklaim IndoBERT sempurna.

---

### Slide 16 — Keterbatasan Eksperimen

**Naskah Presentasi**

Sebelum menarik kesimpulan akhir, di Slide 16 saya merangkum empat keterbatasan dari eksperimen ini agar ruang lingkup temuannya tetap proporsional. Pertama, dari sisi cakupan domain, pengujian kita baru mencakup teks ulasan pendek dengan panjang maksimal sekitar 96 kata. Kita belum menguji bagaimana perilaku kedua arsitektur ini pada dokumen berita atau artikel panjang di atas 512 token karena dataset IndoSum tadi tidak memiliki label klasifikasi.

Kedua, terkait efisiensi waktu GPU yang totalnya memakan sekitar dua setengah jam di tahap P3 dan P4, empat variasi IndoBERT yang pada tahap screening seed 42 tidak melampaui baseline hanya dijalankan pada satu seed, sementara replikasi penuh 3 seed diprioritaskan untuk baseline dan ketiga kandidat terbaik. Ketiga, seperti yang baru saja kita lihat di Slide 15, adanya *label noise* pada sebagian kecil data uji membuat skor maksimal yang mungkin dicapai model menjadi sedikit tertahan. Dan keempat, karena IndoBERT dilatih pada korpus publik yang sangat luas, kita tidak bisa memverifikasi seratus persen apakah ada ulasan serupa di internet yang pernah terbaca saat pretraining, serta pengukuran waktu di laptop tentu memiliki sedikit variasi suhu dibanding server pusat data.

**Inti yang Harus Disampaikan**
- Empat batasan validitas yang diakui secara transparan: cakupan satu domain ulasan pendek, *screening* 1 seed untuk variasi IndoBERT yang kalah di tahap awal, adanya *label noise* pada `test.csv`, serta sifat perangkat keras laptop dan korpus pretraining publik.

**Catatan Penyampaian**
- Durasi target: ~55 detik.
- Sampaikan bagian ini dengan lugas dan percaya diri. Menyebutkan keterbatasan bukan berarti melemahkan penelitian, melainkan menunjukkan bahwa kita memahami batas generalisasi dari klaim yang kita buat.

---

### Slide 17 — Kesimpulan dan Saran Pengembangan

**Naskah Presentasi**

Sebagai penutup di Slide 17, ada tiga kesimpulan utama berbasis bukti yang bisa kita tarik dari seluruh rangkaian eksperimen Tugas 3 ini. Pertama, dari sisi kualitas prediksi dan ketahanan data, IndoBERT (`B-WD1`) terbukti mengungguli LSTM (`L-LR2`) secara signifikan pada evaluasi final dengan Macro F1 **95,00 persen berbanding 90,99 persen**, dan keunggulannya semakin terasa ketika data latih terbatas hanya 2.000 sampel, di mana IndoBERT bertahan di **94,33 persen** sementara LSTM turun ke **86,98 persen**.

Kedua, dari sisi perilaku pelatihan, kedua arsitektur menuntut strategi optimisasi yang berlawanan: LSTM yang belajar dari nol membutuhkan learning rate tinggi (`1e-2`) dengan bantuan *gradient clipping* selama 7 sampai 19 epoch, sedangkan IndoBERT hanya membutuhkan penyesuaian halus pada learning rate kecil (`1e-5` sampai `2e-5`) selama 1 sampai 4 epoch agar pengetahuan pralatihnya tidak rusak.

Ketiga, tidak ada satu model yang mutlak terbaik untuk segala situasi. Keunggulan akurasi IndoBERT harus dibayar dengan memori VRAM sekitar 53 kali lebih besar, waktu pelatihan 12 kali lebih lama, dan kecepatan inferensi CPU hingga 365 kali lebih lambat pada pemrosesan batch. Jadi rekomendasinya jelas: gunakan **IndoBERT** apabila prioritas utamanya adalah akurasi tinggi atau ketika data berlabel kita sedikit dan tersedia GPU; sebaliknya, pilih **LSTM** (atau bahkan TF-IDF) apabila sistem harus berjalan di server CPU berbiaya rendah dengan tuntutan respons milidetik. Untuk pengembangan ke depan, celah kecepatan IndoBERT di CPU ini sangat menarik untuk dijembatani lewat teknik kompresi model seperti *knowledge distillation* (`indobert-lite`) atau kuantisasi `INT8` menggunakan ONNX Runtime, disertai pembersihan *label noise* pada dataset.

Sekian presentasi dari saya. Terima kasih banyak atas perhatian Bapak/Ibu Dosen dan teman-teman semua. Saya sangat terbuka untuk pertanyaan atau diskusi.

**Inti yang Harus Disampaikan**
- Rangkuman tiga pilar temuan: keunggulan signifikan IndoBERT pada data penuh dan *low-resource*, perbedaan ekstrem strategi *learning rate* & konvergensi, serta *trade-off* tajam antara akurasi dan biaya komputasi CPU/GPU.
- Panduan pemilihan model yang aplikatif beserta saran pengembangan lanjutan (distilasi/kuantisasi `INT8` dan pembersihan label dataset).

**Catatan Penyampaian**
- Durasi target: ~75 detik.
- Gunakan intonasi yang tegas dan terstruktur saat menyebutkan poin 1, 2, dan 3 agar kesimpulan melekat kuat di benak penguji sebelum sesi tanya jawab dimulai.

---

## Persiapan Menghadapi Pertanyaan Dosen (10 Pertanyaan Potensial & Jawaban Taktis)

### 1. Mengapa untuk LSTM tidak menggunakan *pretrained word embedding* seperti FastText atau Word2Vec Bahasa Indonesia supaya perbandingannya lebih seimbang dengan IndoBERT?
**Jawaban:**  
"Pertanyaan yang sangat bagus, Pak/Bu. Di tugas ini saya sengaja melatih embedding LSTM dari nol (*from scratch*) karena tujuan utamanya adalah membandingkan dua paradigma yang paling sering menjadi titik ekstrem pilihan arsitektur: model sekuensial ringan yang murni mengandalkan data tugas target melawan *pretrained language model* kontekstual. Kalau kita memakai FastText, representasi katanya memang terbantu di awal, tetapi sifat embedding FastText tetap statis (satu kata hanya punya satu vektor yang sama meskipun konteks kalimatnya berbeda), sedangkan IndoBERT menghasilkan vektor yang dinamis sesuai kalimatnya. Itu juga bisa menjadi langkah eksperimen lanjutan yang menarik untuk melihat seberapa jauh *static pretrained embedding* bisa memperkecil jarak 4 poin tadi."

### 2. Mengapa arsitektur LSTM yang dipakai hanya 1 layer dan *unidirectional* (satu arah), bukan *Bidirectional LSTM* (BiLSTM) atau 2 layer?
**Jawaban:**  
"Alasan utamanya adalah menjaga fokus eksperimen pada perilaku dasar LSTM terlebih dahulu dan melihat dampak kapasitas model secara terukur lewat variasi dimensi. Di Tahap P2 kita sudah menguji peningkatan kapasitas lewat `hidden_dim = 256` (`L-HD2`, 1,08 juta parameter) dan `embed_dim = 200` (`L-ED2`, 1,59 juta parameter). Hasilnya ternyata tidak meningkatkan skor validasi dibanding baseline `L0`, bahkan cenderung memperbesar risiko *overfitting* karena jumlah data latih kita hanya 7.926 kalimat pendek. Jadi pada ukuran dataset ini, kendala utamanya bukan kurangnya kedalaman layer rekuren, melainkan keterbatasan kosakata dan representasi kata yang harus dipelajari dari nol."

### 3. Tadi disebutkan pada Slide 10 bahwa `B-WD1`, `B-LR1`, dan `B-WD2` mengalami *statistical tie*. Kalau memang seri secara statistik, kenapa akhirnya tetap memilih `B-WD1` (`weight_decay = 0.0`) sebagai model terbaik?
**Jawaban:**  
"Karena sebelum membuka `test.csv`, kita tetap harus memilih tepat satu konfigurasi untuk mewakili IndoBERT agar tidak melanggar protokol isolasi data uji. Supaya pemilihannya tidak subjektif atau memilih-milih, sejak awal rancangan eksperimen sudah ditetapkan aturan baku: pilih konfigurasi dengan rata-rata Validation Macro F1 3-seed tertinggi. Secara angka rata-rata, `B-WD1` berada di posisi pertama (`96,1030%`), disusul sangat tipis oleh `B-LR1` (`96,0703%`) dan `B-WD2` (`96,0479%`). Namun secara ilmiah tetap saya laporkan bahwa ketiganya setara secara statistik di validasi, sehingga kita tidak membuat klaim berlebihan bahwa meniadakan *weight decay* pasti lebih hebat daripada `weight_decay = 0.01` atau `0.1`."

### 4. Mengapa pada LSTM `learning_rate = 1e-2` bisa menghasilkan performa terbaik, padahal biasanya `1e-2` dianggap terlalu besar untuk Adam optimizer?
**Jawaban:**  
"Betul sekali, Pak/Bu. Biasanya `1e-2` pada jaringan rekuren rawan memicu *exploding gradient*. Namun di eksperimen ini ada dua faktor yang membuatnya berhasil. Pertama, kita memasang `clip_grad_norm` dengan batas 1,0 di setiap langkah update, sehingga lonjakan gradien yang ekstrem langsung dipangkas dan pelatihan tetap stabil. Kedua, karena 85 persen parameter LSTM ada di matriks embedding yang diinisialisasi acak dan kalimat ulasan kita jarang berbagi kata yang sama persis, langkah update yang besar di epoch-epoch awal justru membantu bobot embedding cepat menemukan pemisahan kelas yang baik di epoch ke-7 atau ke-8 sebelum akhirnya kita amankan lewat *best checkpoint selection*."

### 5. Mengapa pada eksperimen P4 IndoBERT, sebagian variasi seperti `B-LR2`, `B-LR3`, `B-ML1`, dan `B-ML2` hanya dijalankan pada 1 seed (`seed = 42`), tidak 3 seed seperti LSTM?
**Jawaban:**  
"Ini adalah keputusan efisiensi komputasi yang terukur pada GPU laptop RTX 2050, Pak/Bu. Satu run IndoBERT memakan waktu sekitar 10 sampai 15 menit. Kalau seluruh 8 konfigurasi dijalankan 3 seed, waktu komputasinya akan sangat panjang. Karena itu saya menggunakan protokol *screening* dua tahap: semua variasi diuji dulu di `seed = 42` dengan patokan skor baseline `B0__seed42` (`95,8826%`). Variasi yang di seed 42 ternyata jatuh cukup jauh, seperti `B-LR3` (`94,17%`) atau `B-ML1` (`94,24%`), tidak perlu diulang 3 seed karena arah dampaknya sudah jelas negatif. Sebaliknya, semua variasi yang berhasil melampaui patokan `B0` langsung wajib dijalankan penuh pada 3 seed."

### 6. Pada Slide 11 terlihat metode klasik TF-IDF + Logistic Regression sudah mencapai 90,31%, hanya beda 0,68 poin dari LSTM (90,99%). Mengapa LSTM tidak bisa menang jauh dari TF-IDF?
**Jawaban:**  
"Ada dua alasan utama dari hasil analisis kita. Pertama, ulasan di dataset `Indonesian_sentiment` rata-rata pendek (sekitar 31 kata), dan sebagian besar sentimen dapat dikenali dari keberadaan kata sifat atau frasa dua kata (*bigram*) seperti *'sangat enak'*, *'tidak ramah'*, atau *'pelayanan buruk'*. Karena TF-IDF kita menggunakan rentang *unigram* dan *bigram* `(1, 2)`, pasangan kata negasi sederhana sudah langsung tertangkap oleh TF-IDF. Kedua, baik TF-IDF maupun LSTM sama-sama hanya mengenal kata yang muncul di `train.csv`. Keunggulan baru melonjak ke 95,00% pada IndoBERT karena IndoBERT membawa pengetahuan semantik dari 4 miliar kata di luar data latih."

### 7. Mengapa di Slide 12 digunakan dua uji statistik sekaligus (*Paired Bootstrap* dan *McNemar*)? Bukankah satu saja sudah cukup?
**Jawaban:**  
"Keduanya menjawab aspek pertanyaan yang sedikit berbeda namun saling menguatkan, Pak/Bu. *Paired Bootstrap* bekerja langsung pada metrik utama kita, yaitu **Macro F1**, untuk memberikan rentang seberapa besar selisih poin peningkatan IndoBERT di atas LSTM (yaitu `+3,55%` dengan rentang `+2,41%` sampai `+4,67%`). Sedangkan *Uji McNemar* mengabaikan skor F1 dan langsung membedah tabel kontingensi $2 \times 2$ pada tingkat sampel individu: dari 146 kasus ketika kedua model berbeda tebakan, berapa kali IndoBERT yang benar (108 kali) dibanding berapa kali LSTM yang benar (38 kali). Jadi Bootstrap memberi tahu *seberapa besar rentang selisih metriknya*, sementara McNemar membuktikan *asimetri perbaikan kesalahan per sampelnya*."

### 8. Pada Slide 14 (Benchmark O3), mengapa pada IndoBERT di CPU, memproses `batch_size = 64` (`53,39 ms/sampel`) justru lebih lambat per sampelnya dibandingkan `batch_size = 1` (`43,07 ms/sampel`)?
**Jawaban:**  
"Penyebabnya adalah mekanisme *dynamic padding* dan kompleksitas perhatian Transformer, Pak/Bu. Ketika kita memproses `batch_size = 1`, tidak ada token *padding* sama sekali; kalimat sepanjang 25 token hanya dihitung sepanjang 25 token. Tetapi ketika kita menggabungkan 64 kalimat ke dalam satu batch, panjang tensor satu batch harus mengikuti kalimat **terpanjang** di antara ke-64 kalimat tersebut (misalnya mencapai 80 atau 100 token). Di GPU yang punya ribuan inti paralel, tambahan token padding ini bisa dihitung hampir bersamaan. Namun di CPU (8 thread), tambahan puluhan token padding pada 64 kalimat sekaligus menciptakan beban perkalian matriks ekstra yang membuat rata-rata waktu per kalimatnya menjadi sedikit lebih mahal."

### 9. Kalau ditemukan ada *label noise* pada `test.csv` seperti kasus `id=604` dan `id=380`, mengapa label di `test.csv` tidak diperbaiki saja dulu sebelum evaluasi final?
**Jawaban:**  
"Saya sengaja tidak mengubah satu baris pun di `test.csv` untuk menjaga integritas dan keterbandingan ilmiah terhadap dataset publik aslinya (`sepidmnorozy/Indonesian_sentiment`). Kalau kita mengubah label data uji setelah melihat prediksi model, dikhawatirkan muncul bias konfirmasi yang menguntungkan salah satu model. Pendekatan yang paling tepat secara metodologis adalah membiarkan `test.csv` tetap murni sesuai sumber aslinya, lalu melaporkan temuan *label noise* tersebut secara eksplisit di bagian analisis kesalahan dan keterbatasan penelitian."

### 10. Jika besok kamu diminta men-deploy model klasifikasi sentimen ini untuk perusahaan rintisan (startup) yang hanya punya server VPS CPU biasa tanpa GPU, model mana yang akan kamu pasang dan bagaimana solusinya?
**Jawaban:**  
"Kalau harus langsung berjalan di VPS CPU standar dengan beban ribuan request dan tanpa optimisasi tambahan, memasang IndoBERT `fp32` murni jelas terlalu berat karena latensinya sekitar 43 sampai 53 milidetik per ulasan. Dalam kondisi mendesak, saya akan memasang **LSTM `L-LR2`** (atau **TF-IDF + Logistic Regression**) terlebih dahulu karena kecepatannya di bawah 1,3 milidetik per sampel dengan akurasi sudah di atas 91 persen. Namun untuk tahap berikutnya, solusi terbaik agar tetap mendapat akurasi tinggi sekelas IndoBERT di CPU adalah menerapkan **kuantisasi dinamis `INT8` pada ONNX Runtime** atau melakukan *knowledge distillation* dari IndoBERT yang sudah di-*fine-tune* ke model yang lebih ringkas."
