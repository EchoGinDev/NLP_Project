"""Modul Language Model (N-gram) untuk Prediksi Kueri Mesin Pencari.

Referensi modul kuliah:
- NLP26_week05_LM.pdf (Salindia 15–22: Chain Rule, Markov Assumption, MLE,
  Laplacian/Add-One Smoothing, dan Add-k/Lidstone Smoothing)
- NLP_practiceSession26_week05.pdf (Bab 5: Language Model dengan Add-k Smoothing k=0.01)

Rumus yang diimplementasikan (dengan M = total token, V = ukuran kosakata):
1. Maximum Likelihood Estimation (MLE):
   - Unigram : P(w_i)              = C(w_i) / M
   - Bigram  : P(w_n | w_{n-1})    = C(w_{n-1}, w_n) / C(w_{n-1})
   - Trigram : P(w_n | w_{n-2}, w_{n-1}) = C(w_{n-2}, w_{n-1}, w_n) / C(w_{n-2}, w_{n-1})

2. Laplacian (Add-One) Smoothing (k = 1):
   - Unigram : (C(w_i) + 1) / (M + V)
   - Bigram  : (C(w_{n-1}, w_n) + 1) / (C(w_{n-1}) + V)
   - Trigram : (C(w_{n-2}, w_{n-1}, w_n) + 1) / (C(w_{n-2}, w_{n-1}) + V)

3. Add-k / Lidstone Smoothing (default k = 0.01 atau k = 0.1):
   - Unigram : (C(w_i) + k) / (M + k * V)
   - Bigram  : (C(w_{n-1}, w_n) + k) / (C(w_{n-1}) + k * V)
   - Trigram : (C(w_{n-2}, w_{n-1}, w_n) + k) / (C(w_{n-2}, w_{n-1}) + k * V)
"""

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

from ngram_indexer import DEFAULT_INDEX_PATH, load_ngram_index
from preprocess import preprocess_text


class NgramLanguageModel:
    """Language Model berbasis unigram, bigram, dan trigram dari indeks korpus."""

    def __init__(self, index_data: Dict, backoff_alpha: float = 0.4) -> None:
        self.index_data = index_data
        self.backoff_alpha = backoff_alpha

        counts = index_data.get("corpus_counts", {})
        self.unigrams: Dict[str, int] = counts.get("unigrams", {})
        self.bigrams: Dict[str, int] = counts.get("bigrams", {})
        self.trigrams: Dict[str, int] = counts.get("trigrams", {})
        self.metadata: Dict = index_data.get("metadata", {})

        # M = total token di korpus, V = jumlah kosakata unik (vocabulary size)
        self.total_tokens: int = self.metadata.get("total_tokens", sum(self.unigrams.values()))
        self.vocab_size: int = self.metadata.get("vocabulary_size", len(self.unigrams))

        # Struktur lookup cepat (sejalan dengan defaultdict di NLP_practiceSession26_week05.pdf)
        self._bigram_lookup: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
        self._trigram_lookup: Dict[Tuple[str, str], List[Tuple[str, int]]] = defaultdict(list)
        self._build_lookups()

    @classmethod
    def from_index_file(
        cls,
        index_path: Path = DEFAULT_INDEX_PATH,
        backoff_alpha: float = 0.4,
    ) -> "NgramLanguageModel":
        """Memuat Language Model langsung dari berkas JSON indeks."""
        return cls(load_ngram_index(index_path), backoff_alpha=backoff_alpha)

    def _build_lookups(self) -> None:
        for bg_key, count in self.bigrams.items():
            parts = bg_key.split(" ")
            if len(parts) == 2:
                w1, w2 = parts
                self._bigram_lookup[w1].append((w2, count))

        for tg_key, count in self.trigrams.items():
            parts = tg_key.split(" ")
            if len(parts) == 3:
                w1, w2, w3 = parts
                self._trigram_lookup[(w1, w2)].append((w3, count))

    def _effective_k(self, smoothing: str, k: float) -> float:
        if smoothing == "mle":
            return 0.0
        if smoothing == "laplace":
            return 1.0
        return max(0.0, float(k))

    def unigram_probability(
        self, w1: str, smoothing: str = "add_k", k: float = 0.01
    ) -> float:
        """Menghitung P(w1) dengan MLE, Laplace, atau Add-k smoothing."""
        k_val = self._effective_k(smoothing, k)
        c_w1 = self.unigrams.get(w1, 0)
        denom = self.total_tokens + k_val * self.vocab_size
        return (c_w1 + k_val) / denom if denom > 0 else 0.0

    def bigram_probability(
        self, w1: str, w2: str, smoothing: str = "add_k", k: float = 0.01
    ) -> float:
        """Menghitung P(w2 | w1) = (C(w1, w2) + k) / (C(w1) + k * V)."""
        k_val = self._effective_k(smoothing, k)
        c_w1 = self.unigrams.get(w1, 0)
        c_w1_w2 = self.bigrams.get(f"{w1} {w2}", 0)
        denom = c_w1 + k_val * self.vocab_size
        return (c_w1_w2 + k_val) / denom if denom > 0 else 0.0

    def trigram_probability(
        self, w1: str, w2: str, w3: str, smoothing: str = "add_k", k: float = 0.01
    ) -> float:
        """Menghitung P(w3 | w1, w2) = (C(w1, w2, w3) + k) / (C(w1, w2) + k * V)."""
        k_val = self._effective_k(smoothing, k)
        c_w1_w2 = self.bigrams.get(f"{w1} {w2}", 0)
        c_w1_w2_w3 = self.trigrams.get(f"{w1} {w2} {w3}", 0)
        denom = c_w1_w2 + k_val * self.vocab_size
        return (c_w1_w2_w3 + k_val) / denom if denom > 0 else 0.0

    def sequence_probability(
        self, query: str, order: int = 2, smoothing: str = "add_k", k: float = 0.01
    ) -> float:
        """Menghitung probabilitas rangkaian kata P(w1, w2, ..., wm) dengan Markov Assumption."""
        tokens = preprocess_text(query)
        if not tokens:
            return 0.0

        prob = self.unigram_probability(tokens[0], smoothing=smoothing, k=k)
        for i in range(1, len(tokens)):
            if order >= 3 and i >= 2:
                prob *= self.trigram_probability(
                    tokens[i - 2], tokens[i - 1], tokens[i], smoothing=smoothing, k=k
                )
            elif order >= 2:
                prob *= self.bigram_probability(
                    tokens[i - 1], tokens[i], smoothing=smoothing, k=k
                )
            else:
                prob *= self.unigram_probability(tokens[i], smoothing=smoothing, k=k)
        return prob

    def predict_next_words(
        self,
        query: str,
        top_k: int = 5,
        smoothing: str = "add_k",
        k: float = 0.01,
    ) -> List[Dict]:
        """Memprediksi kata berikutnya yang paling mungkin muncul setelah kueri.

        Args:
            query: Kueri masukan pengguna (1 kata, 2 kata, atau lebih).
            top_k: Jumlah maksimum saran kata dengan probabilitas tertinggi.
            smoothing: Metode smoothing ('add_k', 'laplace', atau 'mle').
            k: Nilai parameter k untuk Add-k / Lidstone smoothing (default 0.01).

        Returns:
            Daftar dictionary berisi prediksi kata, kueri lengkap, probabilitas,
            frekuensi kemunculan, model, dan metode smoothing yang digunakan.
        """
        tokens = preprocess_text(query)
        if not tokens:
            return []

        k_val = self._effective_k(smoothing, k)
        smoothing_label = (
            "MLE"
            if smoothing == "mle"
            else "Laplace (k=1)"
            if smoothing == "laplace"
            else f"Add-k (k={k_val:g})"
        )

        base_query = " ".join(tokens)
        candidates: Dict[str, Dict] = {}

        # Kasus 1: Kueri >= 2 kata -> gunakan Trigram terlebih dahulu
        if len(tokens) >= 2:
            w1, w2 = tokens[-2], tokens[-1]
            context_count = self.bigrams.get(f"{w1} {w2}", 0)
            if context_count > 0:
                for w3, tri_count in self._trigram_lookup.get((w1, w2), []):
                    prob = self.trigram_probability(w1, w2, w3, smoothing=smoothing, k=k_val)
                    candidates[w3] = {
                        "word": w3,
                        "full_query": f"{base_query} {w3}",
                        "probability": round(prob, 6),
                        "raw_probability": prob,
                        "ngram_count": tri_count,
                        "context_count": context_count,
                        "context": f"{w1} {w2}",
                        "model": "trigram",
                        "smoothing": smoothing_label,
                    }

            # Backoff ke Bigram jika kandidat trigram kurang dari top_k
            if len(candidates) < top_k:
                last_word = tokens[-1]
                uni_count = self.unigrams.get(last_word, 0)
                if uni_count > 0:
                    for w_next, bi_count in self._bigram_lookup.get(last_word, []):
                        if w_next in candidates:
                            continue
                        raw_prob = self.bigram_probability(
                            last_word, w_next, smoothing=smoothing, k=k_val
                        )
                        score = self.backoff_alpha * raw_prob
                        candidates[w_next] = {
                            "word": w_next,
                            "full_query": f"{base_query} {w_next}",
                            "probability": round(score, 6),
                            "raw_probability": raw_prob,
                            "ngram_count": bi_count,
                            "context_count": uni_count,
                            "context": last_word,
                            "model": "bigram (backoff)",
                            "smoothing": smoothing_label,
                        }

        # Kasus 2: Kueri 1 kata -> gunakan Bigram
        else:
            w1 = tokens[-1]
            uni_count = self.unigrams.get(w1, 0)
            if uni_count > 0:
                for w2, bi_count in self._bigram_lookup.get(w1, []):
                    prob = self.bigram_probability(w1, w2, smoothing=smoothing, k=k_val)
                    candidates[w2] = {
                        "word": w2,
                        "full_query": f"{base_query} {w2}",
                        "probability": round(prob, 6),
                        "raw_probability": prob,
                        "ngram_count": bi_count,
                        "context_count": uni_count,
                        "context": w1,
                        "model": "bigram",
                        "smoothing": smoothing_label,
                    }

        ranked = sorted(
            candidates.values(),
            key=lambda item: (-item["probability"], -item["ngram_count"], item["word"]),
        )
        return ranked[:top_k]
