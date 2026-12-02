"""Mesin Pencari Leksikal sederhana menggunakan TF-IDF dan Cosine Similarity
(sesuai modul praktikum NLP: scikit-learn TfidfVectorizer & cosine_similarity).
"""

import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ngram_model import CORPUS_DIR, preprocess


def load_corpus(corpus_dir=CORPUS_DIR):
    """Membaca seluruh dokumen .txt dari folder korpus."""
    dokumen = []
    for nama_file in sorted(os.listdir(corpus_dir)):
        if not nama_file.endswith(".txt"):
            continue
        path = os.path.join(corpus_dir, nama_file)
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            isi = f.read().strip()
        dokumen.append(
            {
                "nama": nama_file,
                "isi": isi,
                "bersih": " ".join(preprocess(isi)),
            }
        )
    return dokumen


def search_documents(query, dokumen, top_k=5):
    """Mencari dokumen paling relevan dengan TF-IDF + Cosine Similarity."""
    query_bersih = " ".join(preprocess(query))
    if not query_bersih or not dokumen:
        return []

    teks_korpus = [d["bersih"] for d in dokumen]
    vectorizer = TfidfVectorizer()
    tfidf_dokumen = vectorizer.fit_transform(teks_korpus)
    tfidf_kueri = vectorizer.transform([query_bersih])

    skor_list = cosine_similarity(tfidf_kueri, tfidf_dokumen)[0]

    hasil = []
    for doc, skor in zip(dokumen, skor_list):
        if skor > 0:
            cuplikan = doc["isi"].replace("\n", " ")[:180]
            hasil.append((doc["nama"], float(skor), cuplikan))

    hasil.sort(key=lambda x: x[1], reverse=True)
    return hasil[:top_k]
