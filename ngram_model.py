"""Praproses teks, pengindeksan N-gram (unigram, bigram, trigram),
dan prediksi kueri menggunakan Language Model (Add-k Smoothing).
"""

import csv
import json
import logging
import os
import string
from collections import Counter
from nltk import FreqDist
from nltk.tokenize import RegexpTokenizer
from nltk.util import ngrams
from pypdf import PdfReader
from pypdf.errors import PdfReadError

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


def read_document_text(path):
    try:
        return read_file_text(path)
    except (OSError, PdfReadError, ValueError) as err:
        if not path.lower().endswith(".pdf"):
            raise
        logging.warning("PDF dilewati karena gagal dibaca (%s): %s", path, err)
        return None


# Buat bersihin teks seperlunya aja: ubah ke huruf kecil, buang tanda baca, lalu pecah jadi token kata
def preprocess(text):
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return tokenizer.tokenize(text)


def _source_signatures(corpus_dir):
    return {
        nama_file: {
            "size": os.stat(os.path.join(corpus_dir, nama_file)).st_size,
            "mtime_ns": os.stat(os.path.join(corpus_dir, nama_file)).st_mtime_ns,
        }
        for nama_file in sorted(os.listdir(corpus_dir))
        if nama_file.lower().endswith((".txt", ".pdf"))
    }


def _state_file(index_file):
    return index_file + ".state.json"


def _file_signature(path):
    stat = os.stat(path)
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _read_index_state(index_file):
    try:
        with open(_state_file(index_file), "r", encoding="utf-8") as f:
            state = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(state, dict) or not isinstance(state.get("sources"), dict):
        return None
    if not isinstance(state.get("outputs"), dict):
        return None
    return state


def _outputs_match_state(state, output_files):
    expected = {
        os.path.normcase(path): signature
        for path, signature in state["outputs"].items()
    }
    return all(
        os.path.normcase(os.path.abspath(path)) in expected
        and expected[os.path.normcase(os.path.abspath(path))]
        == _file_signature(path)
        for path in output_files
    ) and len(expected) == len(output_files)


def _save_index_state(index_file, corpus_dir, output_files, source_signatures=None):
    state = {
        "sources": source_signatures or _source_signatures(corpus_dir),
        "outputs": {
            os.path.normcase(os.path.abspath(path)): _file_signature(path)
            for path in output_files
        },
    }
    state_path = _state_file(index_file)
    os.makedirs(os.path.dirname(state_path), exist_ok=True)
    temp_path = state_path + ".tmp"
    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False)
    os.replace(temp_path, state_path)


def _load_corpus_cache(corpus_cache_file):
    with open(corpus_cache_file, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not {"nama", "isi", "bersih"}.issubset(reader.fieldnames):
            raise ValueError(f"Format cache korpus tidak valid: {corpus_cache_file}")
        return {row["nama"]: row for row in reader if row.get("nama")}


def _load_total_counts(index_file):
    totals = {tipe: Counter() for tipe in ("unigram", "bigram", "trigram")}
    with open(index_file, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not {"tipe", "ngram", "count"}.issubset(reader.fieldnames):
            raise ValueError(f"Format indeks tidak valid: {index_file}")
        for row in reader:
            if row["tipe"] in totals:
                totals[row["tipe"]][row["ngram"]] = int(row["count"])
    return totals


def _load_document_counts(doc_index_file):
    per_dokumen = {}
    with open(doc_index_file, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not {"dokumen", "tipe", "ngram", "count"}.issubset(reader.fieldnames):
            raise ValueError(f"Format indeks dokumen tidak valid: {doc_index_file}")
        for row in reader:
            tipe = row["tipe"]
            if tipe not in ("unigram", "bigram", "trigram"):
                continue
            per_dokumen.setdefault(
                row["dokumen"],
                {name: Counter() for name in ("unigram", "bigram", "trigram")},
            )[tipe][row["ngram"]] = int(row["count"])
    return per_dokumen


def _write_index_files(
    total_counts,
    per_dokumen,
    dok_cache,
    index_file,
    doc_index_file,
    corpus_cache_file,
):
    os.makedirs(os.path.dirname(index_file), exist_ok=True)
    with open(index_file, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tipe", "ngram", "count"])
        for tipe in ("unigram", "bigram", "trigram"):
            for phrase, count in total_counts[tipe].most_common():
                if count > 0:
                    writer.writerow([tipe, phrase, count])

    with open(doc_index_file, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dokumen", "tipe", "ngram", "count"])
        for nama_file in sorted(per_dokumen):
            for tipe in ("unigram", "bigram", "trigram"):
                for phrase, count in per_dokumen[nama_file][tipe].most_common():
                    if count > 0:
                        writer.writerow([nama_file, tipe, phrase, count])

    if corpus_cache_file:
        os.makedirs(os.path.dirname(corpus_cache_file), exist_ok=True)
        with open(corpus_cache_file, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["nama", "isi", "bersih"])
            writer.writeheader()
            writer.writerows(dok_cache)


def _index_result(total_counts, jumlah_dokumen, jumlah_tidak_terbaca=0):
    return {
        "jumlah_dokumen": jumlah_dokumen,
        "jumlah_dokumen_tidak_terbaca": jumlah_tidak_terbaca,
        "vocab_size": len(total_counts["unigram"]),
        "unigram": dict(total_counts["unigram"]),
        "bigram": dict(total_counts["bigram"]),
        "trigram": dict(total_counts["trigram"]),
    }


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
    source_signatures = _source_signatures(corpus_dir)
    total_file = len(daftar_file)

    for idx, nama_file in enumerate(daftar_file, start=1):
        if on_progress:
            on_progress(idx, total_file)

        path = os.path.join(corpus_dir, nama_file)
        isi = read_document_text(path)
        if isi is None:
            continue
        isi = isi.strip()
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

    total_counts = {
        "unigram": total_uni,
        "bigram": total_bi,
        "trigram": total_tri,
    }
    _write_index_files(
        total_counts,
        per_dokumen,
        dok_cache,
        index_file,
        doc_index_file,
        corpus_cache_file,
    )
    if corpus_cache_file:
        _save_index_state(
            index_file,
            corpus_dir,
            (index_file, doc_index_file, corpus_cache_file),
            source_signatures,
        )

    return _index_result(
        total_counts,
        len(per_dokumen),
        len(source_signatures) - len(dok_cache),
    )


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

    source_signatures = _source_signatures(corpus_dir)
    state = _read_index_state(index_file)
    if state is not None:
        return (
            state["sources"] == source_signatures
            and _outputs_match_state(state, output_files)
        )

    try:
        cached_names = set(_load_corpus_cache(corpus_cache_file))
    except (csv.Error, UnicodeError, ValueError):
        return False
    if cached_names != {os.path.basename(path) for path in source_files}:
        return False

    if source_files:
        newest_source = max(os.stat(path).st_mtime_ns for path in source_files)
        if not all(os.stat(path).st_mtime_ns >= newest_source for path in output_files):
            return False

    _save_index_state(
        index_file, corpus_dir, output_files, source_signatures
    )
    return True


def refresh_index(
    corpus_dir=CORPUS_DIR,
    index_file=INDEX_FILE,
    doc_index_file=DOC_INDEX_FILE,
    corpus_cache_file=CORPUS_CACHE_FILE,
    on_progress=None,
):
    output_files = (index_file, doc_index_file, corpus_cache_file)
    if not corpus_cache_file or not all(os.path.isfile(path) for path in output_files):
        return build_index(
            corpus_dir,
            index_file,
            doc_index_file,
            corpus_cache_file,
            on_progress,
        )

    source_signatures = _source_signatures(corpus_dir)
    source_names = set(source_signatures)
    state = _read_index_state(index_file)
    if state is not None and not _outputs_match_state(state, output_files):
        return build_index(
            corpus_dir,
            index_file,
            doc_index_file,
            corpus_cache_file,
            on_progress,
        )

    try:
        total_counts = _load_total_counts(index_file)
        per_dokumen = _load_document_counts(doc_index_file)
        cached_documents = _load_corpus_cache(corpus_cache_file)
    except (csv.Error, UnicodeError, ValueError, KeyError):
        return build_index(
            corpus_dir,
            index_file,
            doc_index_file,
            corpus_cache_file,
            on_progress,
        )

    if state is not None:
        previous_signatures = state["sources"]
        changed_names = {
            name
            for name, signature in source_signatures.items()
            if previous_signatures.get(name) != signature
        }
        removed_names = set(previous_signatures) - source_names
    else:
        output_times = [os.stat(path).st_mtime_ns for path in output_files]
        changed_names = {
            name
            for name, signature in source_signatures.items()
            if name not in cached_documents
            or not all(timestamp >= signature["mtime_ns"] for timestamp in output_times)
        }
        removed_names = set(cached_documents) - source_names

    affected_names = changed_names | removed_names
    for nama_file in affected_names:
        old_counts = per_dokumen.pop(nama_file, None)
        if old_counts:
            for tipe in ("unigram", "bigram", "trigram"):
                total_counts[tipe].subtract(old_counts[tipe])
                total_counts[tipe] += Counter()
        cached_documents.pop(nama_file, None)

    changed_files = sorted(changed_names)
    for idx, nama_file in enumerate(changed_files, start=1):
        if on_progress:
            on_progress(idx, len(changed_files))

        path = os.path.join(corpus_dir, nama_file)
        isi = read_document_text(path)
        if isi is None:
            continue
        isi = isi.strip()
        tokens = preprocess(isi)
        data_dok = {
            "unigram": Counter(tokens),
            "bigram": Counter(" ".join(g) for g in ngrams(tokens, 2)),
            "trigram": Counter(" ".join(g) for g in ngrams(tokens, 3)),
        }
        per_dokumen[nama_file] = data_dok
        cached_documents[nama_file] = {
            "nama": nama_file,
            "isi": isi[:300].replace("\n", " "),
            "bersih": " ".join(tokens),
        }
        for tipe in ("unigram", "bigram", "trigram"):
            total_counts[tipe].update(data_dok[tipe])

    _write_index_files(
        total_counts,
        per_dokumen,
        [cached_documents[name] for name in sorted(cached_documents)],
        index_file,
        doc_index_file,
        corpus_cache_file,
    )
    _save_index_state(
        index_file,
        corpus_dir,
        output_files,
        source_signatures,
    )
    return _index_result(
        total_counts,
        len(cached_documents),
        len(source_names - set(cached_documents)),
    )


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

    # Samakan jumlah dokumen dengan dokumen valid yang sudah masuk ke cache korpus.
    if os.path.isfile(CORPUS_CACHE_FILE):
        cached_names = set(_load_corpus_cache(CORPUS_CACHE_FILE))
        jumlah_dok = len(cached_names)
        jumlah_tidak_terbaca = len(
            {
                f
                for f in os.listdir(CORPUS_DIR)
                if f.lower().endswith((".txt", ".pdf"))
            }
            - cached_names
        )
    else:
        jumlah_dok = sum(
            1 for f in os.listdir(CORPUS_DIR) if f.lower().endswith((".txt", ".pdf"))
        )
        jumlah_tidak_terbaca = 0

    return {
        "jumlah_dokumen": jumlah_dok,
        "jumlah_dokumen_tidak_terbaca": jumlah_tidak_terbaca,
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
