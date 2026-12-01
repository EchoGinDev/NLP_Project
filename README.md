# Prediksi Kueri untuk Mesin Pencari (Tugas B — NLP IT6073)

Aplikasi desktop sederhana berbasis **Python (Tkinter)** untuk **Prediksi Kueri berbasis N-gram Language Model** yang terintegrasi dengan **Mesin Pencari Tataran Leksikal (VSM: TF-IDF + Cosine Similarity)**.

> **Catatan Pengumpulan eclass:** Berkas [ReadMe.txt](ReadMe.txt) tetap dipertahankan sesuai ketentuan panduan tugas akhir. Lengkapi **Nama & NIM** anggota kelompok di `ReadMe.txt` dan tabel di bawah ini.

## Anggota Kelompok

| No | Nama | NIM |
|----|------|-----|
| 1  | [Nama Anggota 1] | [NIM Anggota 1] |
| 2  | [Nama Anggota 2] | [NIM Anggota 2] |
| 3  | [Nama Anggota 3] | [NIM Anggota 3] |

## Fitur Utama

- **Main File Desktop Sederhana (`main.py`)**: antarmuka Tkinter bawaan Python — tanpa perlu server web.
- **Praproses Teks (`preprocess.py`)**:
  - *Language Model*: lowercase, penghilangan tanda baca, segmentasi kalimat, tokenisasi NLTK.
  - *Mesin Pencari*: normalisasi, tokenisasi, penghilangan *stopword* Bahasa Indonesia, dan *stemming* Sastrawi (opsional).
- **Pengindeksan N-gram (`ngram_indexer.py`)**: menghitung unigram, bigram, dan trigram per dokumen & total korpus menggunakan NLTK (`FreqDist` & `nltk.ngrams`), disimpan ke `index/ngram_index.json`.
- **Language Model (`language_model.py`)**: mendukung **MLE**, **Laplace (Add-One)**, dan **Add-k / Lidstone Smoothing** ($k = 0.01$ & $k = 0.1$) dengan *backoff* trigram → bigram.
- **Mesin Pencari Leksikal (`search_engine.py`)**: Inverted Index + **TF-IDF** (`TfidfVectorizer`) + **Cosine Similarity** (`scikit-learn`).

## Struktur Folder

```text
.
├── corpus/                   # Dokumen korpus (.txt) — minimal 15 dokumen per anggota
├── index/                    # Output indeks otomatis (ngram_index.json, search_index.json)
├── tugas2_mesin_pencari/     # Folder opsional untuk kode Tugas Pemrograman II
├── main.py                   # MAIN FILE (Aplikasi Desktop Tkinter)
├── preprocess.py             # Praproses teks (LM & Mesin Pencari)
├── ngram_indexer.py          # Komputasi & penyimpanan indeks unigram, bigram, trigram
├── language_model.py         # Rumus Language Model (MLE, Laplace, Add-k) & prediksi kueri
├── search_engine.py          # Mesin pencari leksikal (TF-IDF + Cosine Similarity)
├── requirements.txt          # Daftar pustaka Python
├── ReadMe.txt                # Dokumentasi wajib untuk pengumpulan eclass
└── README.md                 # Dokumentasi repositori GitHub
```

## Instalasi & Menjalankan

1. **Pasang dependensi:**

   ```bash
   pip install -r requirements.txt
   ```

2. **Masukkan dokumen korpus (`.txt`)** ke folder `corpus/` (minimal 15 dokumen per anggota kelompok).

3. **Jalankan aplikasi desktop:**

   ```bash
   python main.py
   ```

   *(Untuk membangun ulang indeks lewat terminal tanpa membuka GUI, jalankan `python main.py --rebuild`, atau cukup klik tombol **Bangun Ulang Indeks** di dalam aplikasi.)*
