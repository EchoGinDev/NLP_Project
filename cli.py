"""Antarmuka Terminal (CLI) untuk menguji Prediksi Kueri & Mesin Pencari."""

from build_index import rebuild_all_indices
from language_model import NgramLanguageModel
from ngram_indexer import DEFAULT_INDEX_PATH
from search_engine import DEFAULT_SEARCH_INDEX_PATH, LexicalSearchEngine


def main() -> None:
    if not DEFAULT_INDEX_PATH.exists() or not DEFAULT_SEARCH_INDEX_PATH.exists():
        print("Indeks belum ditemukan. Membangun indeks dari folder corpus/...")
        rebuild_all_indices()

    lm = NgramLanguageModel.from_index_file(DEFAULT_INDEX_PATH)
    engine = LexicalSearchEngine.from_index_file(DEFAULT_SEARCH_INDEX_PATH)

    print("=== Sistem Prediksi Kueri & Mesin Pencari (CLI) ===")
    print(f"Total dokumen: {lm.metadata.get('total_documents', 0)} | "
          f"Unigram: {lm.metadata.get('vocabulary_size', 0)} | "
          f"Bigram: {lm.metadata.get('unique_bigrams', 0)} | "
          f"Trigram: {lm.metadata.get('unique_trigrams', 0)}")
    print("Ketik 1 atau 2 kata kueri untuk melihat prediksi & hasil pencarian.")
    print("Ketik 'exit' untuk keluar.\n")

    while True:
        try:
            query = input("Kueri > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nKeluar.")
            break

        if not query or query.lower() in {"exit", "quit"}:
            print("Selesai.")
            break

        predictions = lm.predict_next_words(query, top_k=5, smoothing="add_k", k=0.01)
        print("\n[Prediksi Kata Berikutnya]")
        if predictions:
            for idx, item in enumerate(predictions, start=1):
                print(
                    f"  {idx}. {item['full_query']}  "
                    f"[P={item['probability']:.4f}, count={item['ngram_count']}/{item['context_count']}, "
                    f"{item['model']}, {item['smoothing']}]"
                )
        else:
            print("  (Tidak ada prediksi kata berikutnya di korpus)")

        results = engine.search(query, top_k=5)
        print("\n[Hasil Mesin Pencari Leksikal]")
        if results:
            for idx, doc in enumerate(results, start=1):
                print(f"  {idx}. {doc['filename']} (skor={doc['score']:.4f}) -> {doc['snippet'][:100]}")
        else:
            print("  (Tidak ada dokumen relevan)")
        print()


if __name__ == "__main__":
    main()
