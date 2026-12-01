"""Skrip untuk membangun ulang indeks N-gram dan indeks Mesin Pencari dari folder corpus/."""

from pathlib import Path

from ngram_indexer import DEFAULT_CORPUS_DIR, DEFAULT_INDEX_PATH, build_ngram_index
from search_engine import DEFAULT_SEARCH_INDEX_PATH, LexicalSearchEngine


def rebuild_all_indices(
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    ngram_index_path: Path = DEFAULT_INDEX_PATH,
    search_index_path: Path = DEFAULT_SEARCH_INDEX_PATH,
) -> dict:
    """Membangun ulang indeks N-gram dan indeks Mesin Pencari sekaligus."""
    ngram_data = build_ngram_index(corpus_dir=corpus_dir, index_path=ngram_index_path)
    search_engine = LexicalSearchEngine()
    search_data = search_engine.build_index(
        corpus_dir=corpus_dir,
        index_path=search_index_path,
    )
    return {
        "ngram": ngram_data["metadata"],
        "search": search_data["metadata"],
    }


if __name__ == "__main__":
    summary = rebuild_all_indices()
    meta = summary["ngram"]
    print("=== Indeks Berhasil Dibangun ===")
    print(f"Folder korpus   : {meta['corpus_dir']}")
    print(f"Jumlah dokumen  : {meta['total_documents']}")
    print(f"Total token     : {meta['total_tokens']}")
    print(f"Unigram unik    : {meta['vocabulary_size']}")
    print(f"Bigram unik     : {meta['unique_bigrams']}")
    print(f"Trigram unik    : {meta['unique_trigrams']}")
    print(f"Indeks N-gram   : {DEFAULT_INDEX_PATH}")
    print(f"Indeks Pencari  : {DEFAULT_SEARCH_INDEX_PATH}")
