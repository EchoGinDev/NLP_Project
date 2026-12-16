"""Mesin Pencari Leksikal sederhana menggunakan TF-IDF dan Cosine Similarity
(sesuai modul praktikum NLP: scikit-learn TfidfVectorizer & cosine_similarity).
"""

import csv
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ngram_model import CORPUS_DIR, preprocess, read_document_text

csv.field_size_limit(10_000_000)

CORPUS_CACHE = os.path.join("index", "corpus_cache.csv")


# Buat ngambil semua dokumen (.txt & .pdf) di folder corpus, pakai cache csv biar pas buka aplikasi langsung cepat
def load_corpus(corpus_dir=CORPUS_DIR, cache_file=CORPUS_CACHE, force_rebuild=False):
    if not force_rebuild and os.path.exists(cache_file):
        with open(cache_file, "r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    dokumen = []
    for nama_file in sorted(os.listdir(corpus_dir)):
        if not nama_file.lower().endswith((".txt", ".pdf")):
            continue
        path = os.path.join(corpus_dir, nama_file)
        isi = read_document_text(path)
        if isi is None:
            continue
        isi = isi.strip()
        dokumen.append(
            {
                "nama": nama_file,
                "isi": isi[:300].replace("\n", " "),
                "bersih": " ".join(preprocess(isi)),
            }
        )

    os.makedirs(os.path.dirname(cache_file), exist_ok=True)
    with open(cache_file, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["nama", "isi", "bersih"])
        writer.writeheader()
        writer.writerows(dokumen)
    return dokumen


# Buat nyari dokumen yg paling nyambung sama kueri pakai TF-IDF + Cosine Similarity
def search_documents(query, dokumen, top_k=5):
    query_bersih = " ".join(preprocess(query))
    if not query_bersih or not dokumen:
        return []

    # Ubah korpus sama kueri jadi vektor TF-IDF
    teks_korpus = [d["bersih"] for d in dokumen]
    vectorizer = TfidfVectorizer()
    tfidf_dokumen = vectorizer.fit_transform(teks_korpus)
    tfidf_kueri = vectorizer.transform([query_bersih])

    # Hitung kemiripan kueri ke masing-masing dokumen
    skor_list = cosine_similarity(tfidf_kueri, tfidf_dokumen)[0]

    hasil = []
    for doc, skor in zip(dokumen, skor_list):
        if skor > 0:
            cuplikan = doc["isi"].replace("\n", " ")[:180]
            hasil.append((doc["nama"], float(skor), cuplikan))

    # Urutin dari skor kemiripan yg paling besar, ambil top_k aja
    hasil.sort(key=lambda x: x[1], reverse=True)
    return hasil[:top_k]
