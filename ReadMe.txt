====================================================================
TUGAS PEMROGRAMAN AKHIR NLP (IT6073)
Tugas B: Prediksi Kueri untuk Mesin Pencari (Aplikasi Desktop Tkinter)
====================================================================

ANGGOTA KELOMPOK:
1. Andriano Kurniawan Ladjeba - 71230992
2. Richard Vanuella - 71241159
3. Anselmus Chriesto Damar Hoedyono - 71241160

--------------------------------------------------------------------
1. STRUKTUR BERKAS
--------------------------------------------------------------------
- corpus/          : Folder dokumen korpus (.pdf / .txt) — minimal 15 dokumen per anggota.
- index/           : Tempat penyimpanan indeks CSV (ngram_index.csv, dokumen_ngram_index.csv,
                     corpus_cache.csv — dibuat otomatis).
- docs/            : Modul penjelasan proyek (.md & .pdf), PPT presentasi, & diagram arsitektur.
- main.py          : MAIN FILE — antarmuka desktop Tkinter.
- ngram_model.py   : Praproses teks, hitung unigram/bigram/trigram, simpan indeks,
                     dan prediksi kueri (Language Model Add-k Smoothing).
- search_engine.py : Mesin pencari leksikal (TF-IDF + Cosine Similarity).
- requirements.txt : Daftar pustaka Python (nltk, scikit-learn, pypdf).

--------------------------------------------------------------------
2. CARA MENJALANKAN
--------------------------------------------------------------------
1. Pasang dependensi:
       pip install -r requirements.txt

2. Masukkan dokumen korpus (.pdf / .txt) ke folder `corpus/`.

3. Jalankan program utama:
       python main.py

   (Klik tombol "Refresh Indeks" di dalam aplikasi setiap kali
    menambah atau mengubah dokumen di folder `corpus/`.)

--------------------------------------------------------------------
3. CATATAN KORPUS (BATAS UNGGAH ECLASS 2 MB)
--------------------------------------------------------------------
Karena keterbatasan ukuran unggah eclass (maks. 2 MB), folder `corpus/`
pada arsip .zip ini dikosongkan. Seluruh koleksi dokumen korpus PDF
(54 jurnal) dan kode lengkap tersedia di repositori GitHub kami:
    https://github.com/EchoGinDev/NLP_Project
