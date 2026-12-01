"""Aplikasi Web Flask untuk Tugas B: Prediksi Kueri & Mesin Pencari Leksikal.

Menjalankan antarmuka web interaktif dengan:
- Real-time autocomplete / prediksi kata berikutnya (Language Model Bigram & Trigram)
- Mesin pencari dokumen tataran leksikal (TF-IDF + Cosine Similarity)
- Tombol bangun ulang indeks saat korpus diperbarui
"""

from flask import Flask, jsonify, render_template_string, request

from build_index import rebuild_all_indices
from language_model import NgramLanguageModel
from ngram_indexer import DEFAULT_INDEX_PATH
from search_engine import DEFAULT_SEARCH_INDEX_PATH, LexicalSearchEngine
from ui_template import HTML_TEMPLATE

app = Flask(__name__)

lm_model: NgramLanguageModel | None = None
search_engine: LexicalSearchEngine | None = None


def init_models() -> None:
    """Memuat model dari indeks; jika indeks belum ada, bangun otomatis terlebih dahulu."""
    global lm_model, search_engine
    if not DEFAULT_INDEX_PATH.exists() or not DEFAULT_SEARCH_INDEX_PATH.exists():
        rebuild_all_indices()
    lm_model = NgramLanguageModel.from_index_file(DEFAULT_INDEX_PATH)
    search_engine = LexicalSearchEngine.from_index_file(DEFAULT_SEARCH_INDEX_PATH)


@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route("/api/stats")
def api_stats():
    if lm_model is None:
        init_models()
    return jsonify(lm_model.metadata)


@app.route("/api/predict")
def api_predict():
    if lm_model is None:
        init_models()
    query = request.args.get("q", "")
    top_k = request.args.get("top_k", default=5, type=int)
    top_k = max(1, min(top_k, 20))
    smoothing = request.args.get("smoothing", default="add_k")
    if smoothing not in {"add_k", "laplace", "mle"}:
        smoothing = "add_k"
    k = request.args.get("k", default=0.01, type=float)
    predictions = lm_model.predict_next_words(
        query, top_k=top_k, smoothing=smoothing, k=k
    )
    return jsonify(
        {
            "query": query,
            "smoothing": smoothing,
            "k": k,
            "predictions": predictions,
        }
    )


@app.route("/api/search")
def api_search():
    if search_engine is None:
        init_models()
    query = request.args.get("q", "")
    top_k = request.args.get("top_k", default=10, type=int)
    top_k = max(1, min(top_k, 50))
    results = search_engine.search(query, top_k=top_k)
    return jsonify({"query": query, "results": results})


@app.route("/api/rebuild", methods=["POST"])
def api_rebuild():
    try:
        summary = rebuild_all_indices()
        init_models()
        return jsonify(summary)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


if __name__ == "__main__":
    init_models()
    print("Server berjalan di http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
