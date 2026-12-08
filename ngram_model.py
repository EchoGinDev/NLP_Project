"""Praproses teks, pengindeksan N-gram (unigram, bigram, trigram),
dan prediksi kueri menggunakan Language Model (Add-k Smoothing).
"""

import json
import logging
import os
import string
from nltk import FreqDist
from nltk.tokenize import RegexpTokenizer
from nltk.util import ngrams
from pypdf import PdfReader

logging.getLogger("pypdf").setLevel(logging.ERROR)

CORPUS_DIR = "corpus"
INDEX_FILE = os.path.join("index", "ngram_index.json")

tokenizer = RegexpTokenizer(r"\b[a-z0-9]+\b")


# Buat baca isi file yg ada di folder corpus, bisa file .pdf atau .txt
def read_file_text(path):
    # Kalau filenya pdf, ambil teks dari semua halaman lalu gabungin
    if path.lower().endswith(".pdf"):
        reader = PdfReader(path)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    # Kalau bukan pdf (txt), langsung baca biasa aja
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


# Buat bersihin teks seperlunya aja: ubah ke huruf kecil, buang tanda baca, lalu pecah jadi token kata
def preprocess(text):
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return tokenizer.tokenize(text)


# Buat bikin index dari semua dokumen di folder corpus (hitung unigram, bigram, trigram) terus simpan ke json
def build_index(corpus_dir=CORPUS_DIR, index_file=INDEX_FILE):
    total_uni = FreqDist()
    total_bi = FreqDist()
    total_tri = FreqDist()
    per_dokumen = {}

    for nama_file in sorted(os.listdir(corpus_dir)):
        # Skip aja kalau bukan file .txt atau .pdf
        if not nama_file.lower().endswith((".txt", ".pdf")):
            continue

        path = os.path.join(corpus_dir, nama_file)
        tokens = preprocess(read_file_text(path))

        # Hitung frekuensi unigram, bigram, sama trigram di tiap dokumen
        uni = FreqDist(tokens)
        bi = FreqDist(" ".join(g) for g in ngrams(tokens, 2))
        tri = FreqDist(" ".join(g) for g in ngrams(tokens, 3))

        # Masukin ke total hitungan seluruh korpus
        total_uni.update(uni)
        total_bi.update(bi)
        total_tri.update(tri)

        per_dokumen[nama_file] = {
            "unigram": dict(uni),
            "bigram": dict(bi),
            "trigram": dict(tri),
        }

    index_data = {
        "jumlah_dokumen": len(per_dokumen),
        "vocab_size": len(total_uni),
        "unigram": dict(total_uni),
        "bigram": dict(total_bi),
        "trigram": dict(total_tri),
        "dokumen": per_dokumen,
    }

    # Pastikan folder index udh ada, baru simpan ke json
    os.makedirs(os.path.dirname(index_file), exist_ok=True)
    with open(index_file, "w", encoding="utf-8") as f:
        json.dump(index_data, f, ensure_ascii=False, indent=2)

    return index_data


# Buat ngambil data index dari file json, kalau belum ada langsung dibikinin otomatis
def load_index(index_file=INDEX_FILE):
    if not os.path.exists(index_file):
        return build_index(CORPUS_DIR, index_file)
    with open(index_file, "r", encoding="utf-8") as f:
        return json.load(f)


# Buat nebak kata selanjutnya dari 1 atau 2 kata kueri yg diketik pakai rumus Language Model (Add-k Smoothing)
def predict_next_word(query, index_data, top_k=5, k=0.01):
    tokens = preprocess(query)
    if not tokens:
        return []

    uni = index_data["unigram"]
    bi = index_data["bigram"]
    tri = index_data["trigram"]
    vocab_size = index_data["vocab_size"]
    base_query = " ".join(tokens)

    kandidat = []

    # Kalau kueri udh 2 kata atau lebih, cek dulu di trigram: P(w3 | w1, w2)
    if len(tokens) >= 2:
        konteks = f"{tokens[-2]} {tokens[-1]}"
        count_konteks = bi.get(konteks, 0)
        if count_konteks > 0:
            prefix = konteks + " "
            for phrase, count in tri.items():
                if phrase.startswith(prefix):
                    next_word = phrase.split(" ")[-1]
                    prob = (count + k) / (count_konteks + k * vocab_size)
                    kandidat.append((f"{base_query} {next_word}", prob, "trigram"))

    # Kalau kueri cuma 1 kata atau di trigram ngk ketemu, mundur pakai bigram: P(w2 | w1)
    if not kandidat:
        konteks = tokens[-1]
        count_konteks = uni.get(konteks, 0)
        if count_konteks > 0:
            prefix = konteks + " "
            for phrase, count in bi.items():
                if phrase.startswith(prefix):
                    next_word = phrase.split(" ")[-1]
                    prob = (count + k) / (count_konteks + k * vocab_size)
                    kandidat.append((f"{base_query} {next_word}", prob, "bigram"))

    # Urutin dari probabilitas yg paling tinggi terus ambil top_k aja
    kandidat.sort(key=lambda x: x[1], reverse=True)
    return kandidat[:top_k]
