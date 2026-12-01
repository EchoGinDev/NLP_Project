"""Modul praproses teks untuk Tugas B: Prediksi Kueri & Mesin Pencari.

Referensi modul kuliah:
- NLP26_week02_text_preprocessing.pdf
- NLP_practiceSession26_week05.pdf (Bab 2: Praproses dokumen teks)
- NLP_practiceSession26_week11.pdf (Bab 2.4, 2.5, & 4.6)

Tersedia dua pipeline praproses:
1. preprocess_text()       -> untuk Language Model / N-gram (lowercase, hapus tanda baca,
                              tokenisasi — tanpa stopword removal/stemming agar urutan kata alami terjaga).
2. preprocess_for_search() -> untuk Mesin Pencari Leksikal Tugas II (normalisasi, tokenisasi,
                              penghilangan stopword Bahasa Indonesia, dan stemming Sastrawi jika terpasang).
"""

import re
import string
from typing import List, Set

import nltk
from nltk.tokenize import RegexpTokenizer

# Tokenizer NLTK berbasis RegEx (NLP_practiceSession26_week05.pdf hal. 10)
_TOKENIZER = RegexpTokenizer(r"\b[a-z0-9]+\b")
_PUNCTUATION_TABLE = str.maketrans("", "", string.punctuation)

# Daftar stopword Bahasa Indonesia fallback jika nltk.corpus.stopwords belum diunduh
_FALLBACK_ID_STOPWORDS: Set[str] = {
    "ada", "adalah", "adanya", "adapun", "agak", "agar", "akan", "akankah", "akhir",
    "akhirnya", "aku", "amat", "anda", "antar", "antara", "antaranya", "apa", "apaan",
    "apabila", "apakah", "apalagi", "apatah", "atau", "ataukah", "ataupun", "bagai",
    "bagaikan", "bagaimana", "bagaimanakah", "bagaimanapun", "bagi", "bagian", "bahkan",
    "bahwa", "bahwasanya", "baik", "banyak", "baru", "bawah", "beberapa", "begini",
    "begitu", "begitulah", "belum", "benar", "berada", "berapa", "berikut", "berikutnya",
    "bersama", "besar", "bila", "bilakah", "bisa", "boleh", "bukan", "bukankah",
    "bukanlah", "cara", "cukup", "cuma", "dahulu", "dalam", "dan", "dapat", "dari",
    "daripada", "datang", "dekat", "demi", "demikian", "demikianlah", "dengan", "depan",
    "di", "dia", "diantara", "dibuat", "diberi", "diberikan", "digunakan", "dilakukan",
    "dimana", "diri", "dirinya", "disini", "dua", "dulu", "empat", "enggak", "entah",
    "guna", "gunakan", "hal", "hampir", "hanya", "hanyalah", "harus", "hendak", "hingga",
    "ia", "ialah", "ibu", "ikut", "ingat", "ingin", "ini", "inikah", "inilah", "itu",
    "itukah", "itulah", "jadi", "jangan", "jauh", "jika", "jikalau", "juga", "jumlah",
    "justru", "kalau", "kali", "kami", "kamu", "kan", "kapan", "karena", "kata", "ke",
    "kecil", "kedua", "keluar", "kembali", "kemudian", "kenapa", "kepada", "ketika",
    "khususnya", "kini", "kira", "kita", "kok", "kurang", "lagi", "lain", "lainnya",
    "lalu", "lama", "lebih", "lewat", "lima", "luar", "macam", "maka", "makin", "malah",
    "mampu", "mana", "masa", "masih", "masing", "mau", "maupun", "melainkan", "melakukan",
    "melalui", "melihat", "memang", "memberi", "memberikan", "membuat", "memiliki",
    "mempunyai", "menjadi", "menuju", "menurut", "mereka", "merupakan", "meski",
    "meskipun", "minta", "misal", "misalnya", "mula", "mulai", "mungkin", "nah", "naik",
    "namun", "nanti", "nya", "oleh", "orang", "pada", "padahal", "paling", "panjang",
    "para", "pasti", "per", "perlu", "pernah", "pertama", "pula", "pun", "punya",
    "rasa", "rata", "rupanya", "saat", "saja", "saling", "sama", "sambil", "sampai",
    "sana", "sangat", "satu", "saya", "sebab", "sebagai", "sebagaimana", "sebagian",
    "sebaiknya", "sebelum", "sebelumnya", "sebenarnya", "sebesar", "sebuah", "secara",
    "sedang", "sedangkan", "sedikit", "segala", "segera", "sehingga", "sejak", "sejauh",
    "sekali", "sekalian", "sekaligus", "sekalipun", "sekarang", "sekitar", "selain",
    "selalu", "selama", "seluruh", "semakin", "sementara", "sempat", "semua", "semula",
    "sendiri", "seolah", "seorang", "sepanjang", "seperti", "sering", "serta", "sesuai",
    "sesuatu", "setelah", "setempat", "setiap", "siapa", "sini", "situ", "suatu",
    "sudah", "supaya", "tadi", "tahu", "tahun", "tak", "tambah", "tampak", "tanpa",
    "tanya", "tapi", "telah", "tempat", "tengah", "tentang", "tentu", "tentunya",
    "tepat", "terakhir", "terdapat", "terhadap", "terjadi", "terlalu", "terlebih",
    "termasuk", "ternyata", "tersebut", "tertentu", "terus", "terutama", "tetap",
    "tetapi", "tiap", "tidak", "tidakkah", "tidaklah", "tiga", "tinggi", "toh", "turut",
    "umum", "umumnya", "untuk", "usai", "utama", "waktu", "walau", "walaupun", "ya",
    "yaitu", "yakni", "yang",
}

_ID_STOPWORDS: Set[str] | None = None
_SASTRAWI_STEMMER = None
_SASTRAWI_CHECKED = False


def get_indonesian_stopwords() -> Set[str]:
    """Mengambil daftar stopword Bahasa Indonesia dari NLTK (atau fallback lokal)."""
    global _ID_STOPWORDS
    if _ID_STOPWORDS is not None:
        return _ID_STOPWORDS
    try:
        from nltk.corpus import stopwords

        _ID_STOPWORDS = set(stopwords.words("indonesian"))
    except LookupError:
        _ID_STOPWORDS = set(_FALLBACK_ID_STOPWORDS)
    return _ID_STOPWORDS


def _get_sastrawi_stemmer():
    """Menginisialisasi stemmer Sastrawi jika pustaka PySastrawi/Sastrawi terpasang."""
    global _SASTRAWI_STEMMER, _SASTRAWI_CHECKED
    if not _SASTRAWI_CHECKED:
        _SASTRAWI_CHECKED = True
        try:
            from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

            _SASTRAWI_STEMMER = StemmerFactory().create_stemmer()
        except ImportError:
            _SASTRAWI_STEMMER = None
    return _SASTRAWI_STEMMER


def to_lowercase(text: str) -> str:
    """Case folding: mengubah seluruh huruf menjadi huruf kecil."""
    return text.lower()


def remove_punctuation(text: str) -> str:
    """Menghilangkan tanda baca menggunakan str.translate dan RegEx."""
    # Ganti tanda hubung/slash dengan spasi dulu agar kata majemuk tidak menempel
    cleaned = re.sub(r"[-/–—]", " ", text)
    cleaned = cleaned.translate(_PUNCTUATION_TABLE)
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    return cleaned


def split_sentences(text: str) -> List[str]:
    """Memecah dokumen menjadi kalimat sebelum tokenisasi n-gram.

    Merujuk NLP_practiceSession26_week05.pdf hal. 15: n-gram idealnya dibentuk
    per kalimat agar tidak menggabungkan akhir kalimat dengan awal kalimat berikutnya.
    """
    if not text or not text.strip():
        return []
    try:
        sentences = nltk.sent_tokenize(text)
    except LookupError:
        sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [s.strip() for s in sentences if s and s.strip()]


def tokenize(text: str) -> List[str]:
    """Memecah teks menjadi daftar token kata menggunakan NLTK RegexpTokenizer."""
    return _TOKENIZER.tokenize(text)


def preprocess_text(text: str) -> List[str]:
    """Praproses seperlunya untuk Language Model (Tugas B):
    lowercase -> penghilangan tanda baca -> tokenisasi.
    """
    if not text:
        return []
    lowered = to_lowercase(text)
    cleaned = remove_punctuation(lowered)
    return tokenize(cleaned)


def preprocess_for_search(text: str, use_stemming: bool = True) -> List[str]:
    """Praproses lengkap untuk Mesin Pencari Leksikal (Tugas II):
    lowercase -> hapus tanda baca -> tokenisasi -> hapus stopword Indonesia -> stemming Sastrawi.
    """
    tokens = preprocess_text(text)
    if not tokens:
        return []

    stop_words = get_indonesian_stopwords()
    filtered = [tok for tok in tokens if tok not in stop_words and len(tok) > 1]

    if use_stemming:
        stemmer = _get_sastrawi_stemmer()
        if stemmer is not None:
            stemmed_text = stemmer.stem(" ".join(filtered))
            return tokenize(stemmed_text)

    return filtered
