"""Praproses teks, pengindeksan N-gram (unigram, bigram, trigram),
dan prediksi kueri menggunakan Language Model (Add-k Smoothing).
"""

import csv
import logging
import os
import string
from nltk import FreqDist
from nltk.tokenize import RegexpTokenizer
from nltk.util import ngrams
from pypdf import PdfReader

logging.getLogger("pypdf").setLevel(logging.ERROR)

CORPUS_DIR = "corpus"
INDEX_FILE = os.path.join("index", "ngram_index.csv")
DOC_INDEX_FILE = os.path.join("index", "dokumen_ngram_index.csv")
CORPUS_CACHE_FILE = os.path.join("index", "corpus_cache.csv")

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


# Buat bikin index dari semua dokumen di folder corpus sekali baca aja (hemat waktu 2x) terus simpan ke csv
def build_index(
    corpus_dir=CORPUS_DIR,
    index_file=INDEX_FILE,
    doc_index_file=DOC_INDEX_FILE,
    corpus_cache_file=CORPUS_CACHE_FILE,
    on_progress=None,
):
    total_uni = FreqDist()
    total_bi = FreqDist()
    total_tri = FreqDist()
    per_dokumen = {}
    dok_cache = []

    daftar_file = [
        f for f in sorted(os.listdir(corpus_dir)) if f.lower().endswith((".txt", ".pdf"))
    ]
    total_file = len(daftar_file)

    for idx, nama_file in enumerate(daftar_file, start=1):
        if on_progress:
            on_progress(idx, total_file)

        path = os.path.join(corpus_dir, nama_file)
        isi = read_file_text(path).strip()
        tokens = preprocess(isi)

        # Hitung frekuensi unigram, bigram, sama trigram di tiap dokumen
        uni = FreqDist(tokens)
        bi = FreqDist(" ".join(g) for g in ngrams(tokens, 2))
        tri = FreqDist(" ".join(g) for g in ngrams(tokens, 3))

        # Masukin ke total hitungan seluruh korpus
        total_uni.update(uni)
        total_bi.update(bi)
        total_tri.update(tri)

        per_dokumen[nama_file] = {
            "unigram": uni,
            "bigram": bi,
            "trigram": tri,
        }
        dok_cache.append(
            {
                "nama": nama_file,
                "isi": isi[:300].replace("\n", " "),
                "bersih": " ".join(tokens),
            }
        )

    # Pastikan folder index udh ada, baru simpan total korpus, per artikel, & cache korpus ke csv sekaligus
    os.makedirs(os.path.dirname(index_file), exist_ok=True)
    with open(index_file, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tipe", "ngram", "count"])
        for tipe, dist in (("unigram", total_uni), ("bigram", total_bi), ("trigram", total_tri)):
            for phrase, count in dist.most_common():
                writer.writerow([tipe, phrase, count])

    with open(doc_index_file, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dokumen", "tipe", "ngram", "count"])
        for nama_file, data_dok in per_dokumen.items():
            for tipe in ("unigram", "bigram", "trigram"):
                for phrase, count in data_dok[tipe].most_common():
                    writer.writerow([nama_file, tipe, phrase, count])

    if corpus_cache_file:
        with open(corpus_cache_file, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["nama", "isi", "bersih"])
            writer.writeheader()
            writer.writerows(dok_cache)

    return {
        "jumlah_dokumen": len(per_dokumen),
        "vocab_size": len(total_uni),
        "unigram": dict(total_uni),
        "bigram": dict(total_bi),
        "trigram": dict(total_tri),
    }


def index_is_current(
    corpus_dir=CORPUS_DIR,
    index_file=INDEX_FILE,
    doc_index_file=DOC_INDEX_FILE,
    corpus_cache_file=CORPUS_CACHE_FILE,
):
    source_files = [
        os.path.join(corpus_dir, nama_file)
        for nama_file in os.listdir(corpus_dir)
        if nama_file.lower().endswith((".txt", ".pdf"))
    ]
    output_files = (index_file, doc_index_file, corpus_cache_file)
    if not all(os.path.isfile(path) for path in output_files):
        return False

    with open(corpus_cache_file, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "nama" not in reader.fieldnames:
            return False
        cached_names = {row["nama"] for row in reader if row.get("nama")}
    if cached_names != {os.path.basename(path) for path in source_files}:
        return False

    if not source_files:
        return True

    newest_source = max(os.stat(path).st_mtime_ns for path in source_files)
    return all(os.stat(path).st_mtime_ns >= newest_source for path in output_files)


# Buat ngambil data index dari file csv, kalau belum ada langsung dibikinin otomatis
def load_index(index_file=INDEX_FILE, doc_index_file=DOC_INDEX_FILE):
    if not os.path.exists(index_file):
        return build_index(CORPUS_DIR, index_file, doc_index_file)

    uni, bi, tri = {}, {}, {}
    with open(index_file, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            tipe = row["tipe"]
            count = int(row["count"])
            if tipe == "unigram":
                uni[row["ngram"]] = count
            elif tipe == "bigram":
                bi[row["ngram"]] = count
            elif tipe == "trigram":
                tri[row["ngram"]] = count

    # Hitung jumlah dokumen yg ada di folder corpus
    jumlah_dok = sum(
        1 for f in os.listdir(CORPUS_DIR) if f.lower().endswith((".txt", ".pdf"))
    )

    return {
        "jumlah_dokumen": jumlah_dok,
        "vocab_size": len(uni),
        "unigram": uni,
        "bigram": bi,
        "trigram": tri,
    }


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
