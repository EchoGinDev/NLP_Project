# Modul Dokumentasi Teknis & Panduan Belajar Proyek
## Sistem Prediksi Kueri Berbasis Model Bahasa N-gram Terintegrasi dengan Mesin Pencari Leksikal

**Mata Kuliah:** Pengolahan Bahasa Natural (IT6073) — Prodi Informatika, FTI UKDW  
**Anggota Kelompok:**
1. Andriano Kurniawan Ladjeba (71230992)
2. Richard Vanuella (71241159)
3. Anselmus Chriesto Damar Hoedyono (71241160)

---

## 1. Gambaran Umum Proyek

Sistem ini merupakan aplikasi desktop berbasis **Python (Tkinter)** yang dikembangkan untuk memenuhi Tugas Pemrograman Akhir (Tugas B) sekaligus integrasi Mesin Pencari Leksikal Tugas II (**target bonus +5%**). Aplikasi menggabungkan dua subsistem utama yang saling melengkapi:
1. **<mark>Prediksi Kueri (Query Completion)</mark>**: memprediksi kata selanjutnya secara *real-time* dari 1 atau 2 kata yang diketik pengguna memakai **<mark>Language Model N-gram</mark>** (*Unigram, Bigram, Trigram*) dengan **<mark>Add-k (Lidstone) Smoothing ($k = 0{,}01$)</mark>**.
2. **<mark>Mesin Pencari Leksikal (Vector Space Model)</mark>**: mencari dan meranking dokumen jurnal ilmiah (`.pdf`/`.txt`) pada folder `corpus/` memakai **<mark>TF-IDF dan Cosine Similarity</mark>**, dilengkapi fitur klik judul untuk membuka berkas PDF asli, grafik batang statistik N-gram, serta **<mark>pengindeksan format CSV secara incremental</mark>** dengan penanganan berkas rusak (*error handling*).

> **Catatan Tambahan — Konsistensi Genre & Topik Korpus:**  
> Seluruh korpus menggunakan satu genre seragam (artikel jurnal ilmiah berbahasa Indonesia) dalam 3 topik bidang Informatika: **Cloud Computing**, **Artificial Intelligence**, dan **Data Engineering**. Keseragaman genre menjaga pola kalimat tetap konsisten sehingga frekuensi bigram/trigram lebih tinggi dan prediksi kueri lebih akurat.

---

## 2. Arsitektur Sistem dan Struktur Berkas

Sistem dipisahkan menjadi **<mark>dua fase utama</mark>**: **Fase Pengindeksan (*Offline / Incremental*)** untuk membangun 3 berkas `.csv`, dan **Fase Interaksi Pengguna (*Online*)** yang melayani prediksi kueri, pencarian dokumen, pembukaan PDF, dan visualisasi grafik pada antarmuka Tkinter.

| Direktori / Berkas | Deskripsi dan Peran Teknis |
|---|---|
| `corpus/` | Koleksi dokumen sumber berformat `.pdf` dan `.txt` dalam 3 topik Informatika. |
| `index/ngram_index.csv` | **<mark>Indeks total korpus</mark>** (`tipe,ngram,count`) berisi frekuensi seluruh unigram, bigram, dan trigram. |
| `index/dokumen_ngram_index.csv` | **<mark>Indeks per artikel</mark>** (`dokumen,tipe,ngram,count`) untuk memeriksa distribusi kata tiap dokumen di Excel. |
| `index/corpus_cache.csv` | **<mark>Cache teks bersih & cuplikan</mark>** (`nama,isi,bersih`) agar aplikasi cepat saat dibuka dan saat pencarian TF-IDF. |
| `index/ngram_index.csv.state.json` | Menyimpan *signature* ukuran dan waktu ubah (`mtime_ns`) berkas untuk mendukung *incremental refresh*. |
| `ngram_model.py` | Modul inti: ekstraksi PDF/TXT, *error handling*, praproses, indeks CSV *single-pass* & *incremental*, dan *Language Model*. |
| `search_engine.py` | Modul mesin pencari leksikal berbasis `TfidfVectorizer` dan `cosine_similarity` (`scikit-learn`). |
| `main.py` | Berkas utama (*entry point*) antarmuka desktop Tkinter modern, klik buka PDF, chart N-gram, dan *Refresh Indeks* asinkron. |

---

## 3. Alur Kerja Program dan Penjelasan Kode Langkah demi Langkah

### Langkah 1 — Inisialisasi dan Pemuatan Indeks CSV (`main.py` → `load_index()` & `load_corpus()`)

Saat `python main.py` dijalankan, program langsung memuat data dari `index/ngram_index.csv` dan `index/corpus_cache.csv` sebelum menampilkan jendela desktop. Apabila berkas CSV belum ada, `load_index()` otomatis memanggil `build_index()`.

```python
def load_index(index_file=INDEX_FILE, doc_index_file=DOC_INDEX_FILE):
    if not os.path.exists(index_file):
        return build_index(CORPUS_DIR, index_file, doc_index_file)
    uni, bi, tri = {}, {}, {}
    with open(index_file, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            tipe, count = row["tipe"], int(row["count"])
            if tipe == "unigram": uni[row["ngram"]] = count
            elif tipe == "bigram": bi[row["ngram"]] = count
            elif tipe == "trigram": tri[row["ngram"]] = count
```

- **Poin Inti:** Data CSV dipetakan ke tiga **<mark>struktur data dictionary (`uni`, `bi`, `tri`)</mark>** dengan kunci berupa frasa n-gram dan nilai berupa integer frekuensi. Pemilihan `dict` memberikan **<mark>kompleksitas pencarian konstan $O(1)$</mark>** saat mengambil `count` konteks, jauh lebih cepat daripada pencarian linear pada `list` ($O(n)$).
- Selain itu, `load_index()` membandingkan daftar nama berkas di `corpus_cache.csv` dengan isi direktori `corpus/` guna menghitung jumlah dokumen valid (`jumlah_dokumen`) serta jumlah dokumen yang gagal dibaca (`jumlah_dokumen_tidak_terbaca`).

> **Catatan Tambahan — Mengapa Startup Hanya ~10 Detik?**  
> Tanpa cache CSV, membaca ulang 54 berkas PDF dengan `pypdf` memakan waktu ~90–100 detik setiap kali aplikasi dibuka. Dengan membaca langsung dari CSV, seluruh indeks dan korpus dimuat dalam hitungan detik saja.

---

### Langkah 2 — Ekstraksi PDF/TXT dan *Error Handling* Berkas Rusak (`read_file_text()` & `read_document_text()`)

Ketika indeks dibangun atau diperbarui, setiap berkas di `corpus/` diekstrak menjadi teks mentah menggunakan `pypdf.PdfReader` (untuk `.pdf`) atau pembacaan teks standar UTF-8 (untuk `.txt`).

```python
def read_file_text(path):
    if path.lower().endswith(".pdf"):
        reader = PdfReader(path)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

def read_document_text(path):
    try:
        return read_file_text(path)
    except (OSError, PdfReadError, ValueError) as err:
        if not path.lower().endswith(".pdf"): raise
        logging.warning("PDF dilewati karena gagal dibaca (%s): %s", path, err)
        return None
```

- **Poin Inti:** `page.extract_text() or ""` mencegah error penggabungan string ketika terdapat halaman PDF kosong atau berisi gambar saja. Sementara `read_document_text()` menerapkan **<mark>exception handling (`PdfReadError`, `OSError`, `ValueError`)</mark>** sehingga jika ada berkas korup (diuji menggunakan `corrupt_test.pdf`), sistem mencatat *warning*, mengembalikan `None`, lalu tetap melanjutkan pengindeksan berkas valid lainnya tanpa *crash*.

> **Catatan Tambahan — Log Peringatan `pypdf`:**  
> Baris `logging.getLogger("pypdf").setLevel(logging.ERROR)` sengaja dipasang di awal `ngram_model.py` agar pesan peringatan teknis internal dari struktur PDF tidak membanjiri terminal saat proses indeks berjalan.

---

### Langkah 3 — Praproses Teks (`preprocess()`)

Teks hasil ekstraksi dokumen maupun kueri masukan pengguna diproses melalui fungsi `preprocess()` yang sama agar token korpus dan token kueri selalu konsisten.

```python
tokenizer = RegexpTokenizer(r"\b[a-z0-9]+\b")

def preprocess(text):
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return tokenizer.tokenize(text)
```

- **Poin Inti:** Pipeline terdiri atas 3 tahap baku: **<mark>Case Folding (`lower()`)</mark>** agar `"Cloud"` dan `"cloud"` dianggap sama, **<mark>Penghapusan Tanda Baca (`str.translate()`)</mark>**, serta **<mark>Tokenisasi NLTK (`RegexpTokenizer`)</mark>** yang hanya mempertahankan kata alfanumerik (`a-z`, `0-9`).

> **Catatan Tambahan — Alasan Tanpa Stopword Removal & Stemming:**  
> Pada *Language Model* N-gram, kata penghubung seperti *"dalam"*, *"pada"*, atau *"terhadap"* sangat penting untuk membentuk saran kueri yang alami (misalnya `"cloud computing dalam"`). Jika *stopword* dihapus atau dilakukan *stemming*, frasa prediksi akan terputus dan terasa tidak natural.

---

### Langkah 4 — Pengindeksan CSV *Single-Pass* & *Incremental Refresh* (`build_index()`, `index_is_current()`, `refresh_index()`)

Pada `build_index()`, setiap berkas PDF hanya diekstrak **<mark>satu kali (*single-pass*)</mark>**. Daftar token yang dihasilkan langsung dipakai untuk membentuk **unigram** (`FreqDist(tokens)`), **bigram** (`ngrams(tokens, 2)`), dan **trigram** (`ngrams(tokens, 3)`) per dokumen maupun total korpus, sekaligus menyusun baris `corpus_cache.csv`.

```python
def _source_signatures(corpus_dir):
    return {
        nama_file: {
            "size": os.stat(os.path.join(corpus_dir, nama_file)).st_size,
            "mtime_ns": os.stat(os.path.join(corpus_dir, nama_file)).st_mtime_ns,
        }
        for nama_file in sorted(os.listdir(corpus_dir))
        if nama_file.lower().endswith((".txt", ".pdf"))
    }
```

- **Poin Inti:** Sistem menyimpan **<mark>tanda tangan berkas (*signature*)</mark>** berupa ukuran (`st_size`) dan waktu modifikasi (`st_mtime_ns`) ke berkas state `.state.json`. Saat tombol **Refresh Indeks** ditekan:
  - Jika `index_is_current()` bernilai `True` (tidak ada file berubah), proses langsung selesai dalam **<mark>kurang dari 1 detik</mark>**.
  - Jika hanya 1–2 file ditambah/diubah/dihapus, `refresh_index()` melakukan **<mark>incremental indexing</mark>**—hanya mengekstrak file yang berubah saja lalu memperbarui 3 file CSV.

> **Catatan Tambahan — Penulisan Atomik (`os.replace`):**  
> Penyimpanan berkas state dan CSV menggunakan file sementara (`.tmp`) lalu diganti dengan `os.replace()`. Cara ini mencegah berkas indeks rusak setengah tertulis apabila program tiba-tiba ditutup di tengah proses.

---

### Langkah 5 — Prediksi Kata Berikutnya dengan Language Model (`predict_next_word()`)

Setiap kali pengguna menekan/melepas tombol papan ketik (`<KeyRelease>`), `main.py` memanggil `predict_next_word()`.

```python
if len(tokens) >= 2:
    konteks = f"{tokens[-2]} {tokens[-1]}"
    count_konteks = bi.get(konteks, 0)
    if count_konteks > 0:
        for phrase, count in tri.items():
            if phrase.startswith(konteks + " "):
                next_word = phrase.split(" ")[-1]
                prob = (count + k) / (count_konteks + k * vocab_size)
                kandidat.append((f"{base_query} {next_word}", prob, "trigram"))
if not kandidat:  # Fallback ke Bigram P(w2 | w1)
    konteks = tokens[-1]
    count_konteks = uni.get(konteks, 0)
    ...
kandidat.sort(key=lambda x: x[1], reverse=True)
return kandidat[:top_k]
```

- **Poin Inti:** Menggunakan **<mark>strategi berjenjang Trigram → Bigram Fallback</mark>**. Jika kueri $\ge 2$ kata, sistem mengambil 2 kata terakhir $(w_1, w_2)$ untuk mencari lanjutan $w_3$ pada kamus Trigram. Jika kueri 1 kata atau tidak ditemukan pada Trigram, sistem otomatis mundur (*fallback*) ke Bigram memakai kata terakhir $w_1$.
- **Rumus <mark>Add-k (Lidstone) Smoothing ($k = 0{,}01$)</mark>:**
  $$P_{\text{add-}k}(w_2 \mid w_1) = \frac{C(w_1, w_2) + k}{C(w_1) + k \cdot |V|}, \qquad P_{\text{add-}k}(w_3 \mid w_1, w_2) = \frac{C(w_1, w_2, w_3) + k}{C(w_1, w_2) + k \cdot |V|}$$
- **Contoh Perhitungan ($|V| = 17.398$, $k = 0{,}01$):**  
  Jika $C(\text{"cloud computing"}) = 612$ dan $C(\text{"cloud computing dalam"}) = 54$, maka:
  $$P(\text{dalam} \mid \text{cloud computing}) = \frac{54 + 0{,}01}{612 + (0{,}01 \times 17398)} = \frac{54{,}01}{785{,}98} \approx 0{,}0687$$

> **Catatan Tambahan — Mengapa Memilih $k = 0{,}01$?**  
> Estimasi MLE ($k = 0$) rentan menghasilkan *zero probability*, sedangkan *Laplace Smoothing* ($k = 1$) menambahkan beban $1 \times |V| = 17.398$ di penyebut sehingga terlalu mengecilkan probabilitas frasa yang sebenarnya sering muncul. Nilai $k = 0{,}01$ (mengacu modul praktikum Minggu 5) menjaga keseimbangan terbaik.

---

### Langkah 6 — Mesin Pencari Leksikal TF-IDF & Cosine Similarity (`search_documents()`)

Saat pengguna mengklik saran di `Listbox` atau menekan **Enter / Cari Dokumen**, `search_documents()` pada `search_engine.py` menghitung relevansi seluruh dokumen terhadap kueri.

```python
def search_documents(query, dokumen, top_k=5):
    query_bersih = " ".join(preprocess(query))
    vectorizer = TfidfVectorizer()
    tfidf_dokumen = vectorizer.fit_transform([d["bersih"] for d in dokumen])
    tfidf_kueri = vectorizer.transform([query_bersih])
    skor_list = cosine_similarity(tfidf_kueri, tfidf_dokumen)[0]
    hasil = [(doc["nama"], float(skor), doc["isi"].replace("\n", " ")[:180])
             for doc, skor in zip(dokumen, skor_list) if skor > 0]
    hasil.sort(key=lambda x: x[1], reverse=True)
    return hasil[:top_k]
```

- **Poin Inti:** `TfidfVectorizer` memberi **<mark>bobot tinggi pada kata spesifik</mark>** (jarang muncul di banyak dokumen tetapi sering muncul di dokumen tertentu) dan bobot rendah pada kata umum. Selanjutnya **<mark>Cosine Similarity</mark>** mengukur kesamaan sudut vektor kueri $\vec{q}$ dan dokumen $\vec{d}$ pada rentang $[0, 1]$:
  $$\text{IDF}(t) = \ln\!\left(\frac{1 + N}{1 + \text{df}(t)}\right) + 1, \qquad \text{Cosine}(\vec{q}, \vec{d}) = \frac{\vec{q} \cdot \vec{d}}{\|\vec{q}\| \, \|\vec{d}\|}$$

> **Catatan Tambahan — Normalisasi Panjang Dokumen:**  
> Karena `Cosine Similarity` membagi hasil perkalian titik dengan panjang vektor ($\|\vec{q}\| \cdot \|\vec{d}\|$), jurnal PDF yang panjang (15 halaman) tidak otomatis menang atas jurnal yang pendek (5 halaman) hanya karena jumlah katanya lebih banyak.

---

### Langkah 7 — Antarmuka Desktop Tkinter Modern, Buka PDF, Chart N-gram & *Background Thread* (`main.py`)

Modul `main.py` mengikat seluruh mesin NLP ke antarmuka desktop yang modern dan responsif:
1. **<mark>Pembukaan PDF Langsung (`buka_dokumen` & `klik_hasil_dokumen`)</mark>**: setiap judul hasil pencarian diberi tag unik di `dokumen_link_map`. Saat diklik, `buka_dokumen()` memvalidasi nama berkas (mencegah *path traversal* melalui pemeriksaan `os.path.basename(nama_file) != nama_file`) lalu membukanya via `os.startfile(path)`.
2. **<mark>Grafik Statistik N-gram (`tampilkan_chart`)</mark>**: membuka jendela `tk.Toplevel` berisi `tk.Canvas` yang menggambar diagram batang perbandingan jumlah **Unigram**, **Bigram**, dan **Trigram** unik secara dinamis.
3. **<mark>Refresh Indeks Asinkron (`refresh_indeks`)</mark>**: mengeksekusi `refresh_index()` di `threading.Thread(..., daemon=True)` dan memperbarui teks tombol melalui `root.after(0, ...)` agar UI Tkinter tidak pernah *Not Responding*/*freeze*.

> **Catatan Tambahan — Keamanan Thread di Tkinter:**  
> Widget Tkinter tidak *thread-safe* (tidak boleh diubah langsung dari *background thread*). Penggunaan `root.after(0, ...)` memastikan seluruh pembaruan teks tombol dan pop-up dijalankan kembali di *main UI thread* secara aman.

---

## 4. Ringkasan Pertanyaan Evaluasi Teknis (Fokus Bagian Indeksing)

1. **Mengapa indeks disimpan dalam format `.csv`?** Format tabular memudahkan pemeriksaan manual frekuensi n-gram per artikel (`dokumen_ngram_index.csv`) dan total korpus (`ngram_index.csv`) menggunakan Microsoft Excel.
2. **Mengapa praproses indeksing tidak menghapus *stopword* dan *stemming*?** *Language Model* membutuhkan urutan kata alami bahasa Indonesia agar frasa saran kueri tetap bermakna secara sintaksis.
3. **Bagaimana penanganan berkas PDF yang rusak?** `read_document_text()` menangkap `PdfReadError` dan mengembalikan `None`, sehingga berkas rusak (`corrupt_test.pdf`) dilewati aman tanpa menghentikan proses indeks.
4. **Mengapa *Refresh Indeks* cepat saat korpus tidak berubah?** Berkat pengecekan *signature* (`index_is_current()`) dan *incremental refresh* (`refresh_index()`), hanya berkas yang ditambah, diubah, atau dihapus yang diproses ulang.
5. **Mengapa memilih *Add-k Smoothing* ($k = 0{,}01$)?** Mengatasi *zero probability* pada korpus terbatas tanpa menggeser bobot probabilitas secara berlebihan seperti *Laplace* ($k = 1$).
