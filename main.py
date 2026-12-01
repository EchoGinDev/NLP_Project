"""Main file aplikasi desktop sederhana (Tkinter) untuk Tugas B NLP:
Prediksi Kueri berbasis Language Model N-gram + Mesin Pencari Leksikal (TF-IDF).

Cara menjalankan:
    python main.py            -> membuka aplikasi desktop
    python main.py --rebuild  -> membangun ulang indeks dari folder corpus/ via terminal
"""

import sys
import tkinter as tk
from tkinter import messagebox, scrolledtext, ttk

from language_model import NgramLanguageModel
from ngram_indexer import DEFAULT_CORPUS_DIR, DEFAULT_INDEX_PATH, build_ngram_index
from search_engine import DEFAULT_SEARCH_INDEX_PATH, LexicalSearchEngine

SMOOTHING_OPTIONS = {
    "Add-k / Lidstone (k = 0.01)": ("add_k", 0.01),
    "Add-k / Lidstone (k = 0.1)": ("add_k", 0.1),
    "Laplace / Add-One (k = 1)": ("laplace", 1.0),
    "MLE (Tanpa Smoothing)": ("mle", 0.0),
}


def rebuild_all_indices() -> tuple[NgramLanguageModel, LexicalSearchEngine]:
    """Membangun ulang indeks N-gram dan indeks Mesin Pencari dari folder corpus/."""
    ngram_data = build_ngram_index(
        corpus_dir=DEFAULT_CORPUS_DIR,
        index_path=DEFAULT_INDEX_PATH,
    )
    engine = LexicalSearchEngine()
    engine.build_index(
        corpus_dir=DEFAULT_CORPUS_DIR,
        index_path=DEFAULT_SEARCH_INDEX_PATH,
    )
    return NgramLanguageModel(ngram_data), engine


def load_or_build_models() -> tuple[NgramLanguageModel, LexicalSearchEngine]:
    """Memuat model dari indeks; jika belum ada, bangun otomatis."""
    if not DEFAULT_INDEX_PATH.exists() or not DEFAULT_SEARCH_INDEX_PATH.exists():
        return rebuild_all_indices()
    lm = NgramLanguageModel.from_index_file(DEFAULT_INDEX_PATH)
    engine = LexicalSearchEngine.from_index_file(DEFAULT_SEARCH_INDEX_PATH)
    return lm, engine


class QueryPredictionApp:
    """Antarmuka Desktop sederhana berbasis Tkinter."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Prediksi Kueri & Mesin Pencari — Tugas B NLP")
        self.root.geometry("760x620")
        self.root.minsize(640, 520)

        self.lm, self.engine = load_or_build_models()
        self.current_predictions: list[dict] = []

        self._build_ui()
        self._update_stats_label()

    def _build_ui(self) -> None:
        main_frame = ttk.Frame(self.root, padding=16)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # Header
        header_frame = ttk.Frame(main_frame)
        header_frame.pack(fill=tk.X, pady=(0, 10))

        ttk.Label(
            header_frame,
            text="Prediksi Kueri & Mesin Pencari",
            font=("Segoe UI", 15, "bold"),
        ).pack(anchor=tk.W)

        stats_row = ttk.Frame(header_frame)
        stats_row.pack(fill=tk.X, pady=(4, 0))

        self.stats_var = tk.StringVar()
        ttk.Label(stats_row, textvariable=self.stats_var, foreground="#475569").pack(
            side=tk.LEFT
        )
        ttk.Button(
            stats_row,
            text="Bangun Ulang Indeks",
            command=self._on_rebuild,
        ).pack(side=tk.RIGHT)

        ttk.Separator(main_frame, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=(0, 12))

        # Input kueri + pemilih smoothing
        input_label_row = ttk.Frame(main_frame)
        input_label_row.pack(fill=tk.X)

        ttk.Label(
            input_label_row,
            text="Masukkan 1 atau 2 kata kueri:",
            font=("Segoe UI", 10, "bold"),
        ).pack(side=tk.LEFT)

        smoothing_frame = ttk.Frame(input_label_row)
        smoothing_frame.pack(side=tk.RIGHT)
        ttk.Label(smoothing_frame, text="Smoothing:").pack(side=tk.LEFT, padx=(0, 6))

        self.smoothing_var = tk.StringVar(value="Add-k / Lidstone (k = 0.01)")
        smoothing_combo = ttk.Combobox(
            smoothing_frame,
            textvariable=self.smoothing_var,
            values=list(SMOOTHING_OPTIONS.keys()),
            state="readonly",
            width=26,
        )
        smoothing_combo.pack(side=tk.LEFT)
        smoothing_combo.bind("<<ComboboxSelected>>", lambda _e: self._update_predictions())

        search_row = ttk.Frame(main_frame)
        search_row.pack(fill=tk.X, pady=(6, 12))

        self.query_var = tk.StringVar()
        self.query_entry = ttk.Entry(
            search_row,
            textvariable=self.query_var,
            font=("Segoe UI", 11),
        )
        self.query_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))
        self.query_entry.bind("<KeyRelease>", lambda _e: self._update_predictions())
        self.query_entry.bind("<Return>", lambda _e: self._run_search())
        self.query_entry.focus()

        ttk.Button(search_row, text="Cari", command=self._run_search, width=12).pack(
            side=tk.RIGHT
        )

        # Panel saran prediksi kata berikutnya
        ttk.Label(
            main_frame,
            text="Saran Prediksi Kata Berikutnya (klik untuk memilih):",
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor=tk.W)

        self.prediction_list = tk.Listbox(
            main_frame,
            height=6,
            font=("Consolas", 10),
            activestyle="dotbox",
        )
        self.prediction_list.pack(fill=tk.X, pady=(4, 14))
        self.prediction_list.bind("<<ListboxSelect>>", self._on_select_prediction)

        # Panel hasil mesin pencari leksikal
        ttk.Label(
            main_frame,
            text="Hasil Mesin Pencari Leksikal (TF-IDF + Cosine Similarity):",
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor=tk.W)

        self.results_box = scrolledtext.ScrolledText(
            main_frame,
            wrap=tk.WORD,
            font=("Segoe UI", 10),
            state=tk.DISABLED,
        )
        self.results_box.pack(fill=tk.BOTH, expand=True, pady=(4, 0))
        self._set_results_text(
            "Ketik 1 atau 2 kata pada kotak kueri di atas untuk melihat prediksi kata "
            "berikutnya berdasarkan Language Model, lalu tekan Enter atau klik 'Cari'."
        )

    def _update_stats_label(self) -> None:
        meta = self.lm.metadata
        self.stats_var.set(
            f"Dokumen: {meta.get('total_documents', 0)}  |  "
            f"Unigram: {meta.get('vocabulary_size', 0)}  |  "
            f"Bigram: {meta.get('unique_bigrams', 0)}  |  "
            f"Trigram: {meta.get('unique_trigrams', 0)}"
        )

    def _get_smoothing(self) -> tuple[str, float]:
        return SMOOTHING_OPTIONS.get(self.smoothing_var.get(), ("add_k", 0.01))

    def _update_predictions(self) -> None:
        query = self.query_var.get().strip()
        self.prediction_list.delete(0, tk.END)
        self.current_predictions = []

        if not query:
            return

        smoothing, k_val = self._get_smoothing()
        predictions = self.lm.predict_next_words(
            query, top_k=5, smoothing=smoothing, k=k_val
        )
        self.current_predictions = predictions

        if not predictions:
            self.prediction_list.insert(
                tk.END, "  (Tidak ada prediksi kata berikutnya di korpus)"
            )
            return

        for idx, item in enumerate(predictions, start=1):
            line = (
                f"{idx}. {item['full_query']:<32} "
                f"[P={item['probability']:.4f} | count {item['ngram_count']}/{item['context_count']} | {item['model']}]"
            )
            self.prediction_list.insert(tk.END, line)

    def _on_select_prediction(self, _event) -> None:
        selection = self.prediction_list.curselection()
        if not selection or not self.current_predictions:
            return
        idx = selection[0]
        if idx >= len(self.current_predictions):
            return
        chosen_query = self.current_predictions[idx]["full_query"]
        self.query_var.set(chosen_query)
        self.query_entry.icursor(tk.END)
        self._update_predictions()
        self._run_search()

    def _set_results_text(self, text: str) -> None:
        self.results_box.configure(state=tk.NORMAL)
        self.results_box.delete("1.0", tk.END)
        self.results_box.insert(tk.END, text)
        self.results_box.configure(state=tk.DISABLED)

    def _run_search(self) -> None:
        query = self.query_var.get().strip()
        if not query:
            return

        results = self.engine.search(query, top_k=10)
        if not results:
            self._set_results_text(
                f"Tidak ditemukan dokumen yang cocok untuk kueri: \"{query}\"."
            )
            return

        lines = [f"Menampilkan {len(results)} dokumen relevan untuk \"{query}\":\n"]
        for idx, doc in enumerate(results, start=1):
            terms = ", ".join(doc["matched_terms"])
            lines.append(
                f"{idx}. {doc['filename']}  (Skor Cosine: {doc['score']:.4f})\n"
                f"   Kata cocok : {terms}\n"
                f"   Cuplikan   : {doc['snippet']}\n"
            )
        self._set_results_text("\n".join(lines))

    def _on_rebuild(self) -> None:
        try:
            self.lm, self.engine = rebuild_all_indices()
            self._update_stats_label()
            self._update_predictions()
            messagebox.showinfo(
                "Berhasil",
                f"Indeks berhasil dibangun ulang ({self.lm.metadata.get('total_documents', 0)} dokumen).",
            )
        except Exception as exc:
            messagebox.showerror("Gagal Membangun Indeks", str(exc))


def main() -> None:
    if "--rebuild" in sys.argv:
        lm, _ = rebuild_all_indices()
        meta = lm.metadata
        print("=== Indeks Berhasil Dibangun ===")
        print(f"Jumlah dokumen : {meta['total_documents']}")
        print(f"Total token    : {meta['total_tokens']}")
        print(f"Unigram unik   : {meta['vocabulary_size']}")
        print(f"Bigram unik    : {meta['unique_bigrams']}")
        print(f"Trigram unik   : {meta['unique_trigrams']}")
        return

    root = tk.Tk()
    QueryPredictionApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
