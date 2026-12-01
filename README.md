# Prediksi Kueri untuk Mesin Pencari (Tugas B — NLP IT6073)

Sistem **Prediksi Kueri berbasis N-gram Language Model** yang terintegrasi dengan **Mesin Pencari Tataran Leksikal (VSM: TF-IDF + Cosine Similarity)** serta **Antarmuka Web Flask** dengan *real-time autocomplete*.

> **Catatan Pengumpulan eclass:** Berkas [ReadMe.txt](ReadMe.txt) tetap dipertahankan sesuai ketentuan panduan tugas akhir. Silakan lengkapi daftar **Nama & NIM** anggota kelompok di `ReadMe.txt` dan di bagian bawah dokumen ini.

## Anggota Kelompok

| No | Nama | NIM |
|----|------|-----|
| 1  | [Nama Anggota 1] | [NIM Anggota 1] |
| 2  | [Nama Anggota 2] | [NIM Anggota 2] |
| 3  | [Nama Anggota 3] | [NIM Anggota 3] |

## Fitur Utama

- **Praproses Teks (`preprocess.py`)**
  - Pipeline Language Model: *case folding* (lowercase), penghilangan tanda baca, segmentasi kalimat, dan tokenisasi NLTK (`RegexpTokenizer`).
  - Pipeline Mesin Pencari: normalisasi, tokenisasi, penghilangan *stopword* Bahasa Indonesia, dan *stemming* Sastrawi (opsional jika `PySastrawi` terpasang).
- **Pengindeksan N-gram (`ngram_indexer.py`)**
  - Menghitung frekuensi **unigram, bigram, dan trigram** per dokumen serta total `count` korpus menggunakan NLTK (`FreqDist` & `nltk.ngrams`), lalu menyimpannya ke `index/ngram_index.json`.
- **Language Model & Smoothing (`language_model.py`)**
  - Mendukung **MLE**, **Laplacian (Add-One) Smoothing**, dan **Add-k / Lidstone Smoothing** ($k = 0.01$ & $k = 0.1$) dengan *backoff* trigram → bigram.
  - Menampilkan kandidat kata berikutnya berdasarkan probabilitas tertinggi (`top_k`).
- **Mesin Pencari Leksikal (`search_engine.py`)**
  - Inverted Index + pembobotan **TF-IDF** (`TfidfVectorizer`) + **Cosine Similarity** (`scikit-learn`).
- **Antarmuka Web Flask (`app.py`, `ui_template.py`) & CLI (`cli.py`)**
  - *Real-time autocomplete* saat mengetik 1 atau 2 kata kueri, pemilih metode *smoothing*, hasil pencarian berperingkat dengan *highlight* kata cocok, dan tombol **Bangun Ulang Indeks**.

## Struktur Folder

```text
.
├── corpus/                   # Dokumen korpus (.txt) — minimal 15 dokumen per anggota
├── index/                    # Output indeks otomatis (ngram_index.json, search_index.json)
├── tugas2_mesin_pencari/     # Folder opsional untuk kode Tugas Pemrograman II
├── preprocess.py             # Praproses teks (LM & Mesin Pencari)
├── ngram_indexer.py          # Komputasi & penyimpanan indeks unigram, bigram, trigram
├── language_model.py         # Rumus Language Model (MLE, Laplace, Add-k) & prediksi kueri
├── search_engine.py          # Mesin pencari leksikal (TF-IDF + Cosine Similarity)
├── build_index.py            # Skrip pembangun ulang seluruh indeks
├── ui_template.py            # Template antarmuka web (dalam format .py)
├── app.py                    # Server Web Flask
├── cli.py                    # Antarmuka terminal (CLI)
├── requirements.txt          # Daftar pustaka Python
├── ReadMe.txt                # Dokumentasi wajib untuk pengumpulan eclass
└── README.md                 # Dokumentasi repositori GitHub
```

## Instalasi & Menjalankan

1. **Pasang dependensi** (disarankan menggunakan *virtual environment*):

   ```bash
   pip install -r requirements.txt
   ```

   *(Opsional)* Pasang Sastrawi untuk *stemming* Bahasa Indonesia:

   ```bash
   pip install PySastrawi
   ```

2. **Tambahkan korpus dokumen (`.txt`)** ke folder `corpus/` (minimal 15 dokumen per anggota kelompok).

3. **Bangun indeks N-gram & Mesin Pencari:**

   ```bash
   python build_index.py
   ```

4. **Jalankan Web UI (Flask):**

   ```bash
   python app.py
   ```

   Buka browser dan akses `http://127.0.0.1:5000`.

5. **Alternatif mode terminal (CLI):**

   ```bash
   python cli.py
   ```
