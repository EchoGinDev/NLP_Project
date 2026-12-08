# Prediksi Kueri untuk Mesin Pencari (Tugas B — NLP IT6073)

Aplikasi desktop sederhana berbasis **Python (Tkinter)** untuk **Prediksi Kueri (Language Model N-gram)** yang terintegrasi dengan **Mesin Pencari Leksikal (TF-IDF + Cosine Similarity)**.

## Anggota Kelompok

| No | Nama | NIM |
|----|------|-----|
| 1  | [Nama Anggota 1] | [NIM Anggota 1] |
| 2  | [Nama Anggota 2] | [NIM Anggota 2] |
| 3  | [Nama Anggota 3] | [NIM Anggota 3] |

## Struktur Proyek

```text
.
├── corpus/            # Dokumen korpus (.pdf / .txt) — minimal 5 dokumen per anggota
├── index/             # Indeks N-gram otomatis (ngram_index.json)
├── main.py            # MAIN FILE (Aplikasi Desktop Tkinter)
├── ngram_model.py     # Praproses, indeks unigram/bigram/trigram, & prediksi LM
├── search_engine.py   # Mesin pencari leksikal (TF-IDF + Cosine Similarity)
├── requirements.txt   # Dependensi (nltk, scikit-learn, pypdf)
├── ReadMe.txt         # Dokumentasi wajib untuk pengumpulan eclass
└── README.md          # Dokumentasi GitHub
```

## Cara Menjalankan

1. Pasang dependensi:
   ```bash
   pip install -r requirements.txt
   ```
2. Masukkan dokumen korpus (`.pdf / .txt`) ke folder `corpus/`.
3. Jalankan aplikasi:
   ```bash
   python main.py
   ```
   *(Klik tombol **Refresh Indeks** di dalam aplikasi setiap kali dokumen korpus ditambah atau diubah.)*
