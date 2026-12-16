# Prediksi Kueri untuk Mesin Pencari (Tugas B — NLP IT6073)

Aplikasi desktop sederhana berbasis **Python (Tkinter)** untuk **Prediksi Kueri (Language Model N-gram)** yang terintegrasi dengan **Mesin Pencari Leksikal (TF-IDF + Cosine Similarity)**.

## Anggota Kelompok

| No | Nama | NIM |
|----|------|-----|
| 1  | Andriano Kurniawan Ladjeba | 71230992 |
| 2  | Richard Vanuella | 71241159 |
| 3  | Anselmus Chriesto Damar Hoedyono | 71241160 |

## Struktur Proyek

```text
.
├── corpus/            # Dokumen korpus (.pdf / .txt) — 3 topik IT
├── index/             # Indeks N-gram & cache korpus otomatis (.csv)
├── docs/              # Modul penjelasan (.md & .pdf), PPT presentasi, & diagram arsitektur
├── main.py            # MAIN FILE (Aplikasi Desktop Tkinter)
├── ngram_model.py     # Praproses, indeks unigram/bigram/trigram (.csv), & prediksi LM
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
