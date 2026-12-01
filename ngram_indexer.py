"""Modul pengindeksan N-gram (unigram, bigram, trigram) menggunakan NLTK.

Referensi modul kuliah:
- NLPTA26_week03.pdf (BoW dan Word N-gram)
- NLP_practiceSession26_week05.pdf (Bab 3: BoW dan N-Grams, FreqDist, nltk.ngrams, sent_tokenize)

Menghitung:
1. Frekuensi unigram, bigram, dan trigram pada masing-masing dokumen (dibentuk per kalimat).
2. Jumlah total kemunculan (count) unigram, bigram, dan trigram di seluruh korpus.
3. Menyimpan hasil ke berkas indeks JSON di folder index/.
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple

from nltk import FreqDist
from nltk.util import ngrams

from preprocess import preprocess_text, split_sentences

DEFAULT_CORPUS_DIR = Path(__file__).resolve().parent / "corpus"
DEFAULT_INDEX_PATH = Path(__file__).resolve().parent / "index" / "ngram_index.json"


def read_document_text(file_path: Path) -> str:
    """Membaca berkas teks dengan fallback encoding agar aman untuk dokumen lokal."""
    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return file_path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    return file_path.read_text(encoding="utf-8", errors="ignore")


def compute_document_ngrams_by_sentence(
    raw_text: str,
) -> Tuple[int, FreqDist, FreqDist, FreqDist]:
    """Menghitung unigram, bigram, dan trigram dokumen dengan batas kalimat."""
    unigrams = FreqDist()
    bigrams = FreqDist()
    trigrams = FreqDist()
    token_count = 0

    sentences = split_sentences(raw_text)
    if not sentences:
        sentences = [raw_text]

    for sentence in sentences:
        tokens = preprocess_text(sentence)
        if not tokens:
            continue
        token_count += len(tokens)
        unigrams.update(tokens)
        if len(tokens) >= 2:
            bigrams.update(" ".join(bg) for bg in ngrams(tokens, 2))
        if len(tokens) >= 3:
            trigrams.update(" ".join(tg) for tg in ngrams(tokens, 3))

    return token_count, unigrams, bigrams, trigrams


def build_ngram_index(
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    index_path: Path = DEFAULT_INDEX_PATH,
) -> Dict:
    """Membangun indeks n-gram dari seluruh dokumen .txt di corpus_dir dan menyimpannya."""
    corpus_dir = Path(corpus_dir)
    index_path = Path(index_path)

    if not corpus_dir.exists():
        raise FileNotFoundError(f"Folder korpus tidak ditemukan: {corpus_dir}")

    doc_files = sorted(corpus_dir.rglob("*.txt"))
    if not doc_files:
        raise ValueError(
            f"Tidak ada dokumen .txt di folder korpus: {corpus_dir}. "
            "Tambahkan minimal 15 dokumen per anggota kelompok."
        )

    corpus_unigrams = FreqDist()
    corpus_bigrams = FreqDist()
    corpus_trigrams = FreqDist()

    documents_index: Dict[str, Dict] = {}
    total_tokens = 0

    for doc_file in doc_files:
        doc_id = str(doc_file.relative_to(corpus_dir)).replace("\\", "/")
        raw_text = read_document_text(doc_file)
        token_count, doc_uni, doc_bi, doc_tri = compute_document_ngrams_by_sentence(raw_text)
        total_tokens += token_count

        corpus_unigrams.update(doc_uni)
        corpus_bigrams.update(doc_bi)
        corpus_trigrams.update(doc_tri)

        documents_index[doc_id] = {
            "filename": doc_file.name,
            "path": doc_id,
            "token_count": token_count,
            "unigrams": dict(doc_uni.most_common()),
            "bigrams": dict(doc_bi.most_common()),
            "trigrams": dict(doc_tri.most_common()),
        }

    index_data = {
        "metadata": {
            "corpus_dir": str(corpus_dir),
            "total_documents": len(doc_files),
            "total_tokens": total_tokens,
            "vocabulary_size": len(corpus_unigrams),
            "unique_bigrams": len(corpus_bigrams),
            "unique_trigrams": len(corpus_trigrams),
        },
        "corpus_counts": {
            "unigrams": dict(corpus_unigrams.most_common()),
            "bigrams": dict(corpus_bigrams.most_common()),
            "trigrams": dict(corpus_trigrams.most_common()),
        },
        "documents": documents_index,
    }

    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text(
        json.dumps(index_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return index_data


def load_ngram_index(index_path: Path = DEFAULT_INDEX_PATH) -> Dict:
    """Memuat indeks n-gram dari berkas JSON."""
    index_path = Path(index_path)
    if not index_path.exists():
        raise FileNotFoundError(
            f"Berkas indeks belum ada: {index_path}. Jalankan build_index.py terlebih dahulu."
        )
    return json.loads(index_path.read_text(encoding="utf-8"))
