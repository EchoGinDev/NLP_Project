# Modul Penjelasan Lengkap Proyek NLP — Tugas B
## Prediksi Kueri untuk Mesin Pencari (Language Model N-gram + TF-IDF)

**Mata Kuliah:** Pengolahan Bahasa Natural (IT6073) — Prodi Informatika, UKDW  
**Anggota Kelompok:**
1. **71230992** — Andriano Kurniawan Ladjeba
2. **71241159** — Richard Vanuella
3. **71241160** — Anselmus Chriesto Damar Hoedyono

---

## 1. Gambaran Umum Proyek

Proyek ini adalah aplikasi desktop sederhana berbasis **Python (Tkinter)** yang menggabungkan dua sistem NLP:
1. **Prediksi Kueri (*Query Prediction / Autocomplete*)**: menebak kata selanjutnya secara *real-time* saat pengguna mengetik **1 atau 2 kata** menggunakan **Language Model N-gram** (Unigram, Bigram, Trigram dengan *Add-k Smoothing*).
2. **Mesin Pencari Leksikal (*Lexical Search Engine*)**: mencari dan meranking dokumen jurnal `.pdf` / `.txt` yang paling relevan terhadap kueri menggunakan **TF-IDF** dan **Cosine Similarity** (integrasi Tugas Pemrograman II untuk target **bonus +5%**).

---

## 2. Visualisasi Arsitektur Sistem

Sistem dibagi menjadi dua tahap utama:
- **Tahap 1 (Offline / Pengindeksan)**: membaca dokumen korpus, membersihkan teks, menghitung frekuensi unigram/bigram/trigram, lalu menyimpannya ke file indeks JSON.
- **Tahap 2 (Online / Interaksi Pengguna)**: setiap pengguna mengetik kueri di aplikasi desktop, sistem langsung menghitung prediksi kata berikutnya dan meranking dokumen paling relevan.

```mermaid
flowchart TD
    subgraph OFFLINE["1. Tahap Pengindeksan (Offline / Saat Refresh Indeks)"]
        C["Korpus Dokumen (.pdf / .txt)<br/>folder corpus/"]
        R["Ekstraksi Teks<br/>read_file_text() — pypdf"]
        P["Praproses Teks<br/>preprocess(): lowercase, hapus tanda baca, tokenisasi"]
        N["Hitung Unigram, Bigram, Trigram<br/>build_index() — NLTK FreqDist & ngrams"]
        IDX[("File Indeks N-gram<br/>index/ngram_index.json")]
        CORP["Korpus Teks Bersih<br/>load_corpus()"]

        C --> R --> P
        P --> N --> IDX
        P --> CORP
    end

    subgraph ONLINE["2. Tahap Interaksi Pengguna (Online — main.py / Tkinter)"]
        UI["Kotak Input Kueri (Tkinter)<br/>Pengguna mengetik 1–2 kata"]
        QP["Praproses Kueri<br/>preprocess()"]

        LM["Language Model Prediksi Kata<br/>predict_next_word() — Trigram / Bigram + Add-k"]
        SE["Mesin Pencari Leksikal<br/>search_documents() — TF-IDF + Cosine Similarity"]

        OUT1["Output 1: Listbox Saran Prediksi<br/>(Top-5 probabilitas tertinggi)"]
        OUT2["Output 2: Hasil Pencarian Dokumen<br/>(Nama file, skor Cosine, cuplikan isi)"]

        UI --> QP
        QP --> LM --> OUT1
        OUT1 -. "Klik saran melengkapi kueri" .-> UI
        QP --> SE --> OUT2
    end

    IDX --> LM
    CORP --> SE
```

---

## 3. Visualisasi Alur Kerja (Sequence Diagram)

Diagram berikut memperlihatkan urutan proses dari saat aplikasi dibuka, pengguna mengetik kueri, memilih saran, hingga hasil pencarian tampil di layar:

```mermaid
sequenceDiagram
    actor User as Pengguna
    participant GUI as main.py (Tkinter)
    participant LM as ngram_model.py
    participant SE as search_engine.py
    participant JSON as index/ngram_index.json

    Note over GUI,JSON: Saat aplikasi pertama kali dijalankan (python main.py)
    GUI->>LM: load_index()
    alt File index belum ada
        LM->>LM: build_index() (baca corpus/*.pdf & *.txt)
        LM->>JSON: Simpan hasil unigram, bigram, trigram
    else File index sudah ada
        JSON-->>LM: Baca data JSON
    end
    LM-->>GUI: index_data siap dipakai
    GUI->>SE: load_corpus()
    SE-->>GUI: dokumen_korpus siap dicari

    Note over User,SE: Saat pengguna mengetik 1 atau 2 kata kueri
    User->>GUI: Ketik kueri (misal: "analisis sentimen")
    GUI->>LM: predict_next_word(kueri, index_data, top_k=5)
    LM-->>GUI: Top-5 kandidat + probabilitas (Trigram / Bigram)
    GUI-->>User: Tampilkan saran di Listbox

    Note over User,SE: Saat pengguna klik saran atau tekan Enter / tombol Cari
    User->>GUI: Klik saran / tekan Enter
    GUI->>SE: search_documents(kueri, dokumen_korpus, top_k=5)
    SE-->>GUI: Daftar dokumen terurut berdasarkan skor Cosine
    GUI-->>User: Tampilkan ranking dokumen & cuplikan teks
```

---

## 4. Visualisasi Hubungan Antar File & Folder

```mermaid
flowchart LR
    CORPUS["corpus/<br/>(Kumpulan Jurnal .pdf & .txt)"] --> NM["ngram_model.py<br/>(Praproses, Indeks, & Language Model)"]
    NM --> IDX["index/ngram_index.json<br/>(Penyimpanan Frekuensi N-gram)"]
    NM --> SE["search_engine.py<br/>(Mesin Pencari TF-IDF + Cosine)"]
    NM --> MAIN["main.py<br/>(Main File — Desktop GUI Tkinter)"]
    SE --> MAIN
```

### Kegunaan Setiap File & Folder

| File / Folder | Kegunaan Utama |
|---|---|
| `corpus/` | Tempat menyimpan seluruh dokumen sumber korpus (`.pdf` atau `.txt`). Target akhir kelompok: **45 PDF** (3 topik × 15 dokumen per anggota: *Cloud Computing*, *Artificial Intelligence*, *Data Engineering*). |
| `index/ngram_index.json` | File JSON hasil komputasi indeks yang dibuat otomatis oleh `build_index()`. Menyimpan jumlah dokumen, ukuran kosakata (`vocab_size`), total `count` unigram/bigram/trigram korpus, serta frekuensi per dokumen. |
| `ngram_model.py` | **Otak utama Tugas B.** Mengurus pembacaan file PDF/TXT, praproses teks, pembuatan indeks N-gram, dan rumus probabilitas Language Model untuk memprediksi kata berikutnya. |
| `search_engine.py` | **Modul Mesin Pencari Leksikal (Tugas II).** Membaca korpus, mengubah teks & kueri menjadi vektor TF-IDF, menghitung Cosine Similarity, lalu meranking dokumen paling relevan. |
| `main.py` | **Main File (Entry Point).** Menampilkan jendela desktop Tkinter yang menghubungkan pengguna dengan `ngram_model.py` dan `search_engine.py`. |
| `requirements.txt` | Daftar pustaka Python yang diperlukan proyek (`nltk`, `scikit-learn`, `pypdf`). |
| `ReadMe.txt` | Dokumentasi wajib untuk pengumpulan tugas di eclass (berisi Nama, NIM, struktur berkas, dan cara menjalankan). |
| `README.md` | Dokumentasi utama untuk tampilan repositori di GitHub. |

---

## 5. Penjelasan Lengkap Setiap Function

### A. File `ngram_model.py`

#### 1. `read_file_text(path)`
- **Kegunaan:** Membaca isi dokumen teks dari file `.pdf` atau `.txt` dan mengembalikannya sebagai satu string teks.
- **Input:** `path` (lokasi file di folder `corpus/`).
- **Cara kerja:**
  - Jika ekstensi file `.pdf`, menggunakan `PdfReader` dari pustaka `pypdf` untuk mengambil teks dari tiap halaman lalu menggabungkannya dengan baris baru (`\n`).
  - Jika `.txt`, membuka file biasa dengan encoding `utf-8`.
- **Output:** `str` berisi seluruh teks mentah dokumen.

#### 2. `preprocess(text)`
- **Kegunaan:** Melakukan praproses teks seperlunya sesuai ketentuan Tugas B (tanpa menghapus *stopword* atau *stemming* agar urutan kata alami tetap terjaga untuk N-gram).
- **Input:** `text` (string mentah dari dokumen atau kueri pengguna).
- **Cara kerja:**
  1. `text.lower()` — *case folding* (ubah semua huruf menjadi huruf kecil).
  2. `text.translate(str.maketrans("", "", string.punctuation))` — menghapus seluruh tanda baca.
  3. `tokenizer.tokenize(text)` — memecah string menjadi daftar kata (token alfanumerik) menggunakan `RegexpTokenizer` dari NLTK.
- **Output:** `list[str]` berupa daftar token kata (contoh: `["analisis", "sentimen", "terhadap", "program"]`).

#### 3. `build_index(corpus_dir=CORPUS_DIR, index_file=INDEX_FILE)`
- **Kegunaan:** Menghitung frekuensi **unigram, bigram, dan trigram** untuk setiap dokumen sekaligus total keseluruhan korpus, lalu menyimpannya ke `index/ngram_index.json`.
- **Input:** `corpus_dir` (default `"corpus"`), `index_file` (default `"index/ngram_index.json"`).
- **Cara kerja:**
  1. Melakukan iterasi semua file `.pdf` dan `.txt` di folder `corpus/`.
  2. Membaca teks via `read_file_text()` dan membersihkan via `preprocess()`.
  3. Membentuk dan menghitung frekuensi:
     - **Unigram** (1 kata): `FreqDist(tokens)`
     - **Bigram** (2 kata berurutan): `FreqDist(" ".join(g) for g in ngrams(tokens, 2))`
     - **Trigram** (3 kata berurutan): `FreqDist(" ".join(g) for g in ngrams(tokens, 3))`
  4. Menjumlahkan semua frekuensi dokumen ke total korpus (`total_uni`, `total_bi`, `total_tri`).
  5. Menyimpan seluruh hasilnya ke `index/ngram_index.json`.
- **Output:** `dict` berisi `jumlah_dokumen`, `vocab_size`, `unigram`, `bigram`, `trigram`, dan `dokumen`.

#### 4. `load_index(index_file=INDEX_FILE)`
- **Kegunaan:** Memuat data indeks dari `index/ngram_index.json` agar aplikasi tidak perlu menghitung ulang dari awal setiap kali dibuka.
- **Cara kerja:** Jika file JSON belum ada, otomatis memanggil `build_index()`. Jika sudah ada, langsung membaca file JSON.
- **Output:** `dict` struktur indeks N-gram.

#### 5. `predict_next_word(query, index_data, top_k=5, k=0.01)`
- **Kegunaan:** Menebak kata selanjutnya dari 1 atau 2 kata kueri yang diketik pengguna menggunakan rumus **Language Model (Add-k Smoothing)**.
- **Input:**
  - `query`: teks kueri dari pengguna.
  - `index_data`: data indeks dari `load_index()`.
  - `top_k`: jumlah maksimal saran yang ditampilkan (default `5`).
  - `k`: parameter *Add-k / Lidstone smoothing* (default `0.01`, sesuai modul praktikum Minggu 5).
- **Cara kerja:**
  1. Membersihkan kueri dengan `preprocess(query)`.
  2. **Jika kueri ≥ 2 kata**: mengambil 2 kata terakhir `(w1, w2)` lalu mencari semua trigram `(w1, w2, w3)` dan menghitung probabilitasnya:
     $$P(w_3 \mid w_1, w_2) = \frac{C(w_1, w_2, w_3) + k}{C(w_1, w_2) + k \cdot |V|}$$
  3. **Jika kueri 1 kata (atau trigram tidak ditemukan)**: mengambil kata terakhir `w1` lalu mencari semua bigram `(w1, w2)` dan menghitung probabilitasnya:
     $$P(w_2 \mid w_1) = \frac{C(w_1, w_2) + k}{C(w_1) + k \cdot |V|}$$
  4. Mengurutkan semua kandidat dari probabilitas tertinggi ke terendah (`reverse=True`) lalu mengambil `top_k` teratas.
- **Output:** `list[tuple]` berisi `(kueri_lengkap, probabilitas, model)` — contoh: `[("analisis sentimen terhadap", 0.1436, "trigram"), ...]`.

---

### B. File `search_engine.py`

#### 6. `load_corpus(corpus_dir=CORPUS_DIR)`
- **Kegunaan:** Membaca seluruh file `.pdf` dan `.txt` di folder `corpus/` untuk disiapkan sebagai bahan pencarian mesin pencari.
- **Cara kerja:** Untuk tiap file, menyimpan 3 hal dalam dictionary: `"nama"` (nama file), `"isi"` (teks asli untuk cuplikan), dan `"bersih"` (teks hasil `preprocess()` untuk TF-IDF).
- **Output:** `list[dict]` daftar seluruh dokumen korpus.

#### 7. `search_documents(query, dokumen, top_k=5)`
- **Kegunaan:** Mencari dokumen yang paling relevan dengan kueri pengguna menggunakan **Vector Space Model (TF-IDF + Cosine Similarity)**.
- **Cara kerja:**
  1. Membersihkan kueri dengan `preprocess(query)`.
  2. Membangun matriks **TF-IDF** korpus menggunakan `TfidfVectorizer().fit_transform(teks_korpus)` dan mengubah kueri menjadi vektor dengan `vectorizer.transform([query_bersih])`.
  3. Menghitung kemiripan sudut antar vektor menggunakan `cosine_similarity(tfidf_kueri, tfidf_dokumen)`.
  4. Menyaring dokumen yang skornya `> 0`, mengambil cuplikan 180 karakter pertama, lalu mengurutkan dari skor tertinggi dan mengambil `top_k` dokumen teratas.
- **Output:** `list[tuple]` berisi `(nama_file, skor_cosine, cuplikan_teks)`.

---

### C. File `main.py` (Antarmuka Desktop Tkinter)

#### 8. `update_info()`
- **Kegunaan:** Memperbarui teks ringkasan statistik di bagian atas jendela aplikasi (`Dokumen | Unigram | Bigram | Trigram`).

#### 9. `update_prediksi(_event=None)`
- **Kegunaan:** Dipanggil otomatis setiap kali pengguna menekan/melepas tombol keyboard di kotak kueri (`<KeyRelease>`).
- **Cara kerja:** Mengambil teks dari `entry_kueri`, memanggil `predict_next_word()`, menghapus isi `Listbox` lama, lalu menampilkan Top-5 saran baru beserta nilai probabilitas `P` dan jenis model (`trigram`/`bigram`).

#### 10. `pilih_prediksi(_event=None)`
- **Kegunaan:** Dipanggil saat pengguna mengklik salah satu saran di `Listbox` (`<<ListboxSelect>>`).
- **Cara kerja:** Memasukkan frasa saran ke kotak input `entry_kueri`, memperbarui prediksi kata berikutnya, dan otomatis memanggil `cari_dokumen()`.

#### 11. `cari_dokumen(_event=None)`
- **Kegunaan:** Dipanggil saat pengguna menekan tombol **Cari** atau tombol **Enter** (`<Return>`).
- **Cara kerja:** Memanggil `search_documents()`, lalu mencetak daftar dokumen terurut (nama file, skor Cosine Similarity, dan cuplikan isi) ke kotak `ScrolledText` di bagian bawah.

#### 12. `refresh_indeks()`
- **Kegunaan:** Dipanggil saat pengguna mengklik tombol **Refresh Indeks**.
- **Cara kerja:** Menjalankan ulang `build_index()` dan `load_corpus()` agar dokumen PDF/TXT baru yang ditambahkan ke folder `corpus/` langsung terindeks tanpa perlu menutup aplikasi, lalu menampilkan pop-up konfirmasi.

---

## 6. Contoh Perhitungan Nyata Language Model

Misalkan dari korpus terdapat:
- Jumlah kosakata unik $|V| = 3.566$
- Frekuensi bigram `C("analisis sentimen") = 20`
- Frekuensi trigram `C("analisis sentimen terhadap") = 8`
- Parameter smoothing $k = 0.01$

Maka probabilitas kata `"terhadap"` muncul setelah `"analisis sentimen"` adalah:

$$P(\text{terhadap} \mid \text{analisis sentimen}) = \frac{8 + 0.01}{20 + (0.01 \times 3566)} = \frac{8.01}{55.66} \approx 0.1439$$

Semakin sering suatu pasangan kata muncul di korpus, semakin besar nilai probabilitas $P$-nya, sehingga naik ke urutan teratas di daftar saran!

---

## 7. Panduan Singkat Demo & Persiapan Tanya Jawab Dosen

### Cara Demo Saat Presentasi
1. Jalankan `python main.py` dari terminal.
2. Tunjukkan info statistik korpus di bagian atas (*jumlah dokumen, unigram, bigram, trigram*).
3. Ketik 1 kata (misalnya `cloud` atau `logistic`) → tunjukkan saran **Bigram** muncul otomatis beserta probabilitasnya.
4. Lanjutkan jadi 2 kata (misalnya `cloud computing` atau `analisis sentimen`) → tunjukkan saran berubah memakai **Trigram**.
5. Klik salah satu saran → tunjukkan hasil **Mesin Pencari Leksikal (TF-IDF + Cosine Similarity)** langsung tampil di bawah.
6. Jelaskan tombol **Refresh Indeks** untuk memperbarui `index/ngram_index.json` saat dokumen baru dimasukkan.

### Contoh Pertanyaan yang Sering Ditanyakan Dosen
- **Kenapa praproses untuk Prediksi Kueri tidak menghapus stopword atau melakukan stemming?**  
  Karena Language Model N-gram membutuhkan urutan kata alami dalam bahasa Indonesia (misalnya `"analisis sentimen terhadap"` atau `"pemanfaatan komputasi awan pada"`). Jika stopword dihapus atau di-stemming, frasa saran kueri jadi tidak natural.
- **Kenapa memakai Add-k Smoothing ($k = 0.01$) dan bukan MLE biasa?**  
  Sesuai materi Minggu 5 (*NLP26_week05_LM* & *practiceSession_week05*), korpus bersifat terbatas sehingga banyak kombinasi n-gram yang frekuensinya 0 (*zero probability*). *Add-k smoothing* dengan $k = 0.01$ mencegah probabilitas bernilai 0 tanpa terlalu mendistorsi distribusi probabilitas asli seperti *Laplace* ($k = 1$).
- **Apa yang terjadi jika 2 kata yang diketik tidak ada di Trigram?**  
  Sistem otomatis melakukan *fallback* ke model **Bigram** menggunakan kata terakhir dari kueri agar tetap bisa memberikan saran prediksi.
