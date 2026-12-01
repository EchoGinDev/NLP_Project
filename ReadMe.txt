====================================================================
TUGAS PEMROGRAMAN AKHIR NLP (IT6073)
Tugas B: Prediksi Kueri untuk Mesin Pencari (dengan Web UI & Integrasi Pencarian)
====================================================================

ANGGOTA KELOMPOK:
1. [Nama Anggota 1] - [NIM Anggota 1]
2. [Nama Anggota 2] - [NIM Anggota 2]
3. [Nama Anggota 3] - [NIM Anggota 3]
(Silakan sesuaikan dengan jumlah dan data anggota kelompok Anda)

--------------------------------------------------------------------
1. REFERENSI MODUL KULIAH YANG DIGUNAKAN
--------------------------------------------------------------------
- NLP26_week02_text_preprocessing.pdf  : Praproses teks (case folding, hapus tanda baca, tokenisasi)
- NLPTA26_week03.pdf                   : Bag of Words (BoW) dan Word N-gram (1-gram, 2-gram, 3-gram)
- NLP26_week05_LM.pdf                  : Language Model (MLE, Laplacian/Add-One, Add-k/Lidstone Smoothing)
- NLPTA26_week06.pdf                   : Indexing (Inverted Index), VSM, TF-IDF, dan Cosine Similarity
- NLP_practiceSession26_week05.pdf     : Implementasi NLTK (RegexpTokenizer, FreqDist, ngrams, Add-k k=0.01)
- NLP_practiceSession26_week11.pdf     : Implementasi Mesin Pencari Leksikal (TfidfVectorizer, Cosine Similarity)

--------------------------------------------------------------------
2. STRUKTUR FOLDER & BERKAS
--------------------------------------------------------------------
- corpus/                  : Folder dokumen teks korpus (.txt).
                             (Minimal 15 dokumen per anggota kelompok.
                              Hapus file contoh_*.txt setelah korpus asli dimasukkan.)
- index/                   : Folder penyimpanan indeks hasil komputasi (.json):
                             * ngram_index.json  -> unigram, bigram, trigram per dokumen & korpus
                             * search_index.json -> inverted index, DF, & data TF-IDF mesin pencari
- tugas2_mesin_pencari/    : Folder opsional untuk menaruh kode Tugas Pemrograman II.
- preprocess.py            : Praproses teks (LM: lowercase, hapus tanda baca, tokenisasi per kalimat;
                             Search: + stopword Indonesia & stemming Sastrawi jika terpasang).
- ngram_indexer.py         : Komputasi unigram, bigram, trigram + count korpus & simpan indeks.
- language_model.py        : Rumus Language Model (MLE, Laplace, Add-k/Lidstone + Backoff) & prediksi top-k.
- search_engine.py         : Mesin pencari tataran leksikal (Inverted Index + TF-IDF + Cosine Similarity).
- build_index.py           : Skrip untuk membangun/memperbarui indeks dari folder corpus/.
- ui_template.py           : Antarmuka Web (HTML/CSS/JS dalam format .py).
- app.py                   : Server Web Flask (Prediksi Kueri real-time + pemilih Smoothing + Mesin Pencari).
- cli.py                   : Versi antarmuka terminal (CLI).
- requirements.txt         : Daftar pustaka Python (nltk, flask, scikit-learn, numpy).

--------------------------------------------------------------------
3. PERSYARATAN & INSTALASI
--------------------------------------------------------------------
Pastikan Python 3.10+ terpasang, lalu pasang dependensi:

    pip install -r requirements.txt

(Opsional) Jika ingin mengaktifkan stemming Bahasa Indonesia Sastrawi:

    pip install PySastrawi

--------------------------------------------------------------------
4. CARA MENJALANKAN PROGRAM
--------------------------------------------------------------------
Langkah 1 — Masukkan dokumen korpus (.txt) ke dalam folder `corpus/`.

Langkah 2 — Bangun indeks N-gram dan indeks Mesin Pencari:

    python build_index.py

Langkah 3 — Jalankan aplikasi Web UI (Flask):

    python app.py

Lalu buka browser dan akses:

    http://127.0.0.1:5000

Alternatif mode terminal (CLI):

    python cli.py

--------------------------------------------------------------------
5. RINGKASAN METODE LANGUAGE MODEL & MESIN PENCARI
--------------------------------------------------------------------
Language Model (dengan M = total token, V = ukuran kosakata):
- MLE      : P(w_n | w_{n-1}) = C(w_{n-1}, w_n) / C(w_{n-1})
             P(w_n | w_{n-2}, w_{n-1}) = C(w_{n-2}, w_{n-1}, w_n) / C(w_{n-2}, w_{n-1})
- Laplace  : (C(...) + 1) / (C(konteks) + V)
- Add-k    : (C(...) + k) / (C(konteks) + k * V), default k = 0.01 (atau k = 0.1)
- Backoff  : Jika kueri >= 2 kata dan kandidat trigram kurang dari top-k,
             sistem melakukan backoff ke bigram kata terakhir (alpha = 0.4).

Mesin Pencari Leksikal (VSM):
- Praproses (case folding, hapus tanda baca, tokenisasi, stopword removal, stemming)
- Pembobotan TF-IDF (TfidfVectorizer) + pengukuran kemiripan Cosine Similarity
- Pengurutan dokumen berdasarkan skor kemiripan tertinggi.
