"""Mesin Pencari Leksikal sederhana menggunakan TF-IDF dan Cosine Similarity
(sesuai modul praktikum NLP: scikit-learn TfidfVectorizer & cosine_similarity).
"""

import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ngram_model import CORPUS_DIR, preprocess, read_file_text


# Buat ngambil semua dokumen (.txt & .pdf) di folder corpus terus siapin versi teks bersihnya
def load_corpus(corpus_dir=CORPUS_DIR):
    dokumen = []
    for nama_file in sorted(os.listdir(corpus_dir)):
        if not nama_file.lower().endswith((".txt", ".pdf")):
            continue
        path = os.path.join(corpus_dir, nama_file)
        isi = read_file_text(path).strip()
        dokumen.append(
            {
                "nama": nama_file,
                "isi": isi,
                "bersih": " ".join(preprocess(isi)),
            }
        )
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
