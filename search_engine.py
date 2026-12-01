"""Modul Mesin Pencari Tataran Leksikal (Vector Space Model: TF-IDF + Cosine Similarity).

Referensi modul kuliah:
- NLPTA26_week06.pdf (Indexing, Inverted Index, VSM, TF-IDF, dan Cosine Similarity)
- NLP_practiceSession26_week11.pdf (Bab 4.4 TfidfVectorizer, 4.5 Cosine Similarity,
  dan 4.6 Tugas Pemrograman Kelompok II)

Menggunakan praproses lengkap Tugas II (normalisasi, tokenisasi, penghilangan stopword
Bahasa Indonesia, serta stemming Sastrawi jika terpasang), menyimpan inverted index &
DF/IDF ke index/search_index.json, dan menghitung kemiripan kueri-dokumen menggunakan
TF-IDF + Cosine Similarity (scikit-learn).
"""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ngram_indexer import DEFAULT_CORPUS_DIR, read_document_text
from preprocess import preprocess_for_search

DEFAULT_SEARCH_INDEX_PATH = Path(__file__).resolve().parent / "index" / "search_index.json"


class LexicalSearchEngine:
    """Mesin pencari dokumen berbasis Inverted Index, TF-IDF, dan Cosine Similarity."""

    def __init__(self, index_data: Dict | None = None) -> None:
        self.index_data = index_data or {}
        self.inverted_index: Dict[str, Dict[str, int]] = self.index_data.get("inverted_index", {})
        self.documents: Dict[str, Dict] = self.index_data.get("documents", {})
        self.doc_ids: List[str] = self.index_data.get("doc_ids", [])
        self.metadata: Dict = self.index_data.get("metadata", {})

        self._vectorizer: TfidfVectorizer | None = None
        self._tfidf_matrix = None
        if self.doc_ids:
            self._fit_vectorizer_from_index()

    @classmethod
    def from_index_file(
        cls, index_path: Path = DEFAULT_SEARCH_INDEX_PATH
    ) -> "LexicalSearchEngine":
        """Memuat indeks mesin pencari dari berkas JSON."""
        index_path = Path(index_path)
        if not index_path.exists():
            raise FileNotFoundError(
                f"Indeks mesin pencari belum ada: {index_path}. Jalankan build_index.py terlebih dahulu."
            )
        data = json.loads(index_path.read_text(encoding="utf-8"))
        return cls(data)

    def _fit_vectorizer_from_index(self) -> None:
        """Membangun matriks TF-IDF scikit-learn dari teks terpraproses yang tersimpan."""
        clean_corpus = [
            self.documents[doc_id].get("clean_text", "") for doc_id in self.doc_ids
        ]
        if not any(clean_corpus):
            return
        self._vectorizer = TfidfVectorizer(token_pattern=r"\b[a-z0-9]+\b")
        self._tfidf_matrix = self._vectorizer.fit_transform(clean_corpus)

    def build_index(
        self,
        corpus_dir: Path = DEFAULT_CORPUS_DIR,
        index_path: Path = DEFAULT_SEARCH_INDEX_PATH,
    ) -> Dict:
        """Membangun inverted index, DF, dan matriks TF-IDF dari seluruh dokumen .txt."""
        corpus_dir = Path(corpus_dir)
        index_path = Path(index_path)
        doc_files = sorted(corpus_dir.rglob("*.txt"))

        if not doc_files:
            raise ValueError(f"Tidak ada dokumen .txt di folder korpus: {corpus_dir}")

        inverted_index: Dict[str, Dict[str, int]] = defaultdict(dict)
        documents: Dict[str, Dict] = {}
        doc_ids: List[str] = []

        for doc_file in doc_files:
            doc_id = str(doc_file.relative_to(corpus_dir)).replace("\\", "/")
            raw_text = read_document_text(doc_file).strip()
            terms = preprocess_for_search(raw_text)
            tf = Counter(terms)

            for term, freq in tf.items():
                inverted_index[term][doc_id] = freq

            doc_ids.append(doc_id)
            documents[doc_id] = {
                "filename": doc_file.name,
                "path": doc_id,
                "token_count": len(terms),
                "clean_text": " ".join(terms),
                "preview": raw_text[:450],
            }

        df_map = {term: len(postings) for term, postings in inverted_index.items()}

        self.index_data = {
            "metadata": {
                "corpus_dir": str(corpus_dir),
                "total_documents": len(doc_files),
                "vocabulary_size": len(inverted_index),
                "model": "VSM (TF-IDF + Cosine Similarity)",
            },
            "doc_ids": doc_ids,
            "document_frequency": df_map,
            "inverted_index": dict(inverted_index),
            "documents": documents,
        }
        self.inverted_index = self.index_data["inverted_index"]
        self.documents = self.index_data["documents"]
        self.doc_ids = self.index_data["doc_ids"]
        self.metadata = self.index_data["metadata"]
        self._fit_vectorizer_from_index()

        index_path.parent.mkdir(parents=True, exist_ok=True)
        index_path.write_text(
            json.dumps(self.index_data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return self.index_data

    def _make_snippet(self, preview: str, query_terms: List[str], max_len: int = 240) -> str:
        """Membuat potongan teks ringkas di sekitar kemunculan term kueri."""
        clean_text = re.sub(r"\s+", " ", preview).strip()
        if len(clean_text) <= max_len:
            return clean_text

        lower_text = clean_text.lower()
        first_pos = len(clean_text)
        for term in query_terms:
            pos = lower_text.find(term)
            if pos != -1 and pos < first_pos:
                first_pos = pos

        if first_pos == len(clean_text):
            return clean_text[:max_len].rstrip() + "..."

        start = max(0, first_pos - 60)
        end = min(len(clean_text), start + max_len)
        snippet = clean_text[start:end].strip()
        if start > 0:
            snippet = "..." + snippet
        if end < len(clean_text):
            snippet = snippet + "..."
        return snippet

    def search(self, query: str, top_k: int = 10) -> List[Dict]:
        """Mencari dokumen paling relevan menggunakan TF-IDF & Cosine Similarity."""
        if self._vectorizer is None or self._tfidf_matrix is None:
            return []

        query_terms = preprocess_for_search(query)
        if not query_terms:
            return []

        query_vec = self._vectorizer.transform([" ".join(query_terms)])
        similarities = cosine_similarity(query_vec, self._tfidf_matrix).flatten()

        ranked_indices = np.argsort(-similarities)
        results: List[Dict] = []

        for idx in ranked_indices:
            score = float(similarities[idx])
            if score <= 0.0:
                continue
            doc_id = self.doc_ids[int(idx)]
            doc_info = self.documents.get(doc_id, {})
            matched = sorted(
                {term for term in query_terms if doc_id in self.inverted_index.get(term, {})}
            )
            results.append(
                {
                    "doc_id": doc_id,
                    "filename": doc_info.get("filename", doc_id),
                    "score": round(score, 4),
                    "matched_terms": matched,
                    "token_count": doc_info.get("token_count", 0),
                    "snippet": self._make_snippet(doc_info.get("preview", ""), matched),
                }
            )
            if len(results) >= top_k:
                break

        return results
