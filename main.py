"""Main file aplikasi desktop modern (Tkinter) untuk Tugas B NLP:
Prediksi Kueri (Language Model N-gram) + Mesin Pencari Leksikal (TF-IDF).
"""

import ctypes
import os
import threading
import tkinter as tk
from tkinter import messagebox, scrolledtext

from ngram_model import (
    CORPUS_DIR,
    index_is_current,
    load_index,
    predict_next_word,
    refresh_index,
)
from search_engine import load_corpus, search_documents

# Biar teks Tkinter di Windows tampil tajam (ngk buram di layar High-DPI)
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except Exception:
    pass

# Palet warna modern (Navy + Royal Blue + Soft Slate)
BG = "#F1F5F9"
CARD = "#FFFFFF"
NAVY = "#0F172A"
PRIMARY = "#2563EB"
PRIMARY_HOVER = "#1D4ED8"
SECONDARY = "#E2E8F0"
SECONDARY_HOVER = "#CBD5E1"
TEXT = "#1E293B"
MUTED = "#64748B"
BORDER = "#CBD5E1"
SELECT_BG = "#DBEAFE"
SELECT_FG = "#1E3A8A"
GREEN = "#15803D"

PLACEHOLDER = "Ketik 1 atau 2 kata kueri (misal: cloud computing, analisis sentimen)..."

# Muat indeks CSV & korpus saat aplikasi dibuka
print("Memuat indeks CSV dan korpus...")
index_data = load_index()
dokumen_korpus = load_corpus()
prediksi_terakhir = []
dokumen_link_map = {}
placeholder_aktif = True


# Buat update tulisan info jumlah dokumen, unigram, bigram, sama trigram di bagian header
def update_info():
    valid = index_data["jumlah_dokumen"]
    rusak = index_data.get("jumlah_dokumen_tidak_terbaca", 0)
    total = valid + rusak

    dokumen_text = f"{valid} Dokumen"
    if rusak:
        dokumen_text = f"{valid} dari {total} Dokumen"

    info_label.config(
        text=(
            f"{dokumen_text}   •   "
            f"{len(index_data['unigram']):,} Unigram   •   "
            f"{len(index_data['bigram']):,} Bigram   •   "
            f"{len(index_data['trigram']):,} Trigram"
        )
    )


# Buat ambil teks kueri yg beneran diketik (abaikan kalau masih teks placeholder)
def get_kueri():
    if placeholder_aktif:
        return ""
    return entry_kueri.get().strip()


# Buat hilangin placeholder pas kotak kueri diklik
def on_focus_in(_event=None):
    global placeholder_aktif
    input_border.config(bg=PRIMARY)
    if placeholder_aktif:
        entry_kueri.delete(0, tk.END)
        entry_kueri.config(fg=TEXT)
        placeholder_aktif = False


# Buat balikin placeholder kalau kotak kueri kosong pas fokus pindah
def on_focus_out(_event=None):
    global placeholder_aktif
    input_border.config(bg=BORDER)
    if not entry_kueri.get().strip():
        placeholder_aktif = True
        entry_kueri.delete(0, tk.END)
        entry_kueri.insert(0, PLACEHOLDER)
        entry_kueri.config(fg=MUTED)


# Jalan otomatis tiap kali ngetik di kotak kueri, buat munculin saran kata selanjutnya
def update_prediksi(_event=None):
    global prediksi_terakhir
    kueri = get_kueri()
    list_prediksi.delete(0, tk.END)
    prediksi_terakhir = predict_next_word(kueri, index_data, top_k=5)

    if not kueri:
        pred_badge.config(text="Ketik kueri untuk melihat saran")
        return

    if not prediksi_terakhir:
        pred_badge.config(text="0 saran")
        list_prediksi.insert(tk.END, "  Tidak ada prediksi kata berikutnya di korpus.")
        return

    pred_badge.config(text=f"Top-{len(prediksi_terakhir)} kandidat")
    for i, (saran, prob, model) in enumerate(prediksi_terakhir, start=1):
        list_prediksi.insert(tk.END, f"  {i}.  {saran:<38}  P = {prob:.4f}   [{model}]")


# Kalau salah satu saran diklik, langsung masukin ke kotak kueri terus cari dokumennya
def pilih_prediksi(_event=None):
    global placeholder_aktif
    pilihan = list_prediksi.curselection()
    if not pilihan or pilihan[0] >= len(prediksi_terakhir):
        return
    saran = prediksi_terakhir[pilihan[0]][0]
    placeholder_aktif = False
    entry_kueri.config(fg=TEXT)
    entry_kueri.delete(0, tk.END)
    entry_kueri.insert(0, saran)
    update_prediksi()
    cari_dokumen()


def buka_dokumen(nama_file):
    if (
        os.path.basename(nama_file) != nama_file
        or not nama_file.lower().endswith((".pdf", ".txt"))
    ):
        messagebox.showerror("Gagal Membuka Dokumen", "Nama atau format dokumen tidak valid.")
        return

    path = os.path.abspath(os.path.join(CORPUS_DIR, nama_file))
    if not os.path.isfile(path):
        messagebox.showerror(
            "Dokumen Tidak Ditemukan",
            f"Dokumen '{nama_file}' tidak ditemukan di folder korpus.",
        )
        return

    try:
        os.startfile(path)
    except OSError as err:
        messagebox.showerror("Gagal Membuka Dokumen", str(err))


def klik_hasil_dokumen(event):
    for tag in hasil_box.tag_names(f"@{event.x},{event.y}"):
        if tag in dokumen_link_map:
            buka_dokumen(dokumen_link_map[tag])
            return "break"


def hover_hasil_dokumen(event):
    tags = hasil_box.tag_names(f"@{event.x},{event.y}")
    hasil_box.config(
        cursor="hand2" if any(tag in dokumen_link_map for tag in tags) else "arrow"
    )


# Buat ngejalanin pencarian dokumen berdasarkan kueri yg diketik, lalu tampilin hasilnya di kotak bawah
def cari_dokumen(_event=None):
    kueri = get_kueri()
    hasil_box.config(state=tk.NORMAL)
    hasil_box.config(cursor="arrow")
    dokumen_link_map.clear()
    for tag in hasil_box.tag_names():
        if tag.startswith("dokumen_link_"):
            hasil_box.tag_delete(tag)
    hasil_box.delete("1.0", tk.END)

    if not kueri:
        hasil_badge.config(text="")
        hasil_box.insert(tk.END, "Masukkan kueri terlebih dahulu untuk mulai mencari dokumen.", "muted")
        hasil_box.config(state=tk.DISABLED)
        return

    hasil = search_documents(kueri, dokumen_korpus, top_k=5)
    if not hasil:
        hasil_badge.config(text="0 dokumen")
        hasil_box.insert(tk.END, f"Tidak ada dokumen yang cocok untuk kueri: '{kueri}'", "muted")
    else:
        hasil_badge.config(text=f"{len(hasil)} dokumen teratas")
        for i, (nama, skor, cuplikan) in enumerate(hasil, start=1):
            link_tag = f"dokumen_link_{i}"
            hasil_box.tag_configure(
                link_tag,
                font=("Segoe UI", 11, "bold"),
                foreground=PRIMARY_HOVER,
                underline=True,
            )
            dokumen_link_map[link_tag] = nama
            hasil_box.insert(tk.END, f"{i}. {nama}", ("judul", link_tag))
            hasil_box.insert(tk.END, f"   [Skor Cosine: {skor:.4f}]\n", "skor")
            hasil_box.insert(tk.END, f"{cuplikan}...\n", "cuplikan")
            if i < len(hasil):
                hasil_box.insert(tk.END, "─" * 78 + "\n", "garis")

    hasil_box.config(state=tk.DISABLED)


def tampilkan_chart():
    chart_window = tk.Toplevel(root)
    chart_window.title("Statistik N-gram")
    chart_window.geometry("720x460")
    chart_window.minsize(560, 360)
    chart_window.configure(bg=BG)

    tk.Label(
        chart_window,
        text="Jumlah N-gram Unik",
        font=("Segoe UI", 14, "bold"),
        bg=BG,
        fg=NAVY,
    ).pack(anchor="w", padx=20, pady=(18, 2))
    tk.Label(
        chart_window,
        text=f"Berdasarkan {index_data['jumlah_dokumen']} dokumen",
        font=("Segoe UI", 9),
        bg=BG,
        fg=MUTED,
    ).pack(anchor="w", padx=20, pady=(0, 12))

    chart = tk.Canvas(
        chart_window,
        bg=CARD,
        highlightbackground=BORDER,
        highlightthickness=1,
    )
    chart.pack(fill=tk.BOTH, expand=True, padx=20, pady=(0, 20))

    data = (
        ("Unigram", len(index_data["unigram"]), PRIMARY),
        ("Bigram", len(index_data["bigram"]), "#0EA5E9"),
        ("Trigram", len(index_data["trigram"]), "#8B5CF6"),
    )

    def gambar_chart(_event=None):
        lebar = chart.winfo_width()
        tinggi = chart.winfo_height()
        if lebar < 100 or tinggi < 100:
            return

        chart.delete("all")
        kiri, kanan, atas, bawah = 78, 24, 28, 54
        area_tinggi = tinggi - atas - bawah
        nilai_maks = max((nilai for _, nilai, _ in data), default=0) or 1

        for langkah in range(5):
            nilai = nilai_maks * langkah / 4
            y = tinggi - bawah - area_tinggi * langkah / 4
            chart.create_line(kiri, y, lebar - kanan, y, fill=BORDER)
            chart.create_text(
                kiri - 10,
                y,
                text=f"{nilai:,.0f}",
                anchor="e",
                fill=MUTED,
                font=("Segoe UI", 8),
            )

        jarak = (lebar - kiri - kanan) / len(data)
        lebar_batang = min(90, jarak * 0.52)
        for posisi, (nama, nilai, warna) in enumerate(data):
            tengah = kiri + jarak * (posisi + 0.5)
            tinggi_batang = area_tinggi * nilai / nilai_maks
            atas_batang = tinggi - bawah - tinggi_batang
            chart.create_rectangle(
                tengah - lebar_batang / 2,
                atas_batang,
                tengah + lebar_batang / 2,
                tinggi - bawah,
                fill=warna,
                outline="",
            )
            chart.create_text(
                tengah,
                max(atas + 10, atas_batang - 12),
                text=f"{nilai:,}",
                fill=NAVY,
                font=("Segoe UI", 9, "bold"),
            )
            chart.create_text(
                tengah,
                tinggi - bawah + 22,
                text=nama,
                fill=TEXT,
                font=("Segoe UI", 9),
            )

    chart.bind("<Configure>", gambar_chart)


# Buat bikin ulang index CSV di background thread biar UI ngk freeze + tampil progres
def refresh_indeks():
    btn_refresh.config(state=tk.DISABLED, text="Memulai...")

    def _kerja():
        global index_data, dokumen_korpus
        try:
            def _progres(sekarang, total):
                root.after(0, lambda: btn_refresh.config(text=f"Memproses {sekarang}/{total}..."))

            if index_is_current():
                new_index = index_data
            else:
                new_index = refresh_index(on_progress=_progres)
            new_corpus = load_corpus()

            def _selesai():
                global index_data, dokumen_korpus
                index_data = new_index
                dokumen_korpus = new_corpus
                tidak_terbaca = index_data["jumlah_dokumen_tidak_terbaca"]
                update_info()
                update_prediksi()
                btn_refresh.config(state=tk.NORMAL, text="Refresh Indeks")
                messagebox.showinfo(
                    "Selesai",
                    f"""Indeks CSV berhasil diperbarui ({index_data['jumlah_dokumen']} dokumen valid).
{tidak_terbaca} dokumen tidak terbaca karena format tidak sesuai atau file rusak.""",
                )

            root.after(0, _selesai)
        except Exception as err:
            root.after(
                0,
                lambda: (
                    btn_refresh.config(state=tk.NORMAL, text="Refresh Indeks"),
                    messagebox.showerror("Gagal Refresh Indeks", str(err)),
                ),
            )

    threading.Thread(target=_kerja, daemon=True).start()


# --- Setup Jendela Utama (Tkinter Modern) ---
root = tk.Tk()
root.title("Prediksi Kueri & Mesin Pencari — Tugas B NLP")
root.geometry("840x660")
root.minsize(720, 560)
root.configure(bg=BG)

# Header Banner
header = tk.Frame(root, bg=NAVY, padx=24, pady=18)
header.pack(fill=tk.X)

header_actions = tk.Frame(header, bg=NAVY)
header_actions.pack(side=tk.RIGHT, anchor="center", padx=(12, 0))

header_left = tk.Frame(header, bg=NAVY)
header_left.pack(side=tk.LEFT, fill=tk.X, expand=True)

tk.Label(
    header_left,
    text="Prediksi Kueri & Mesin Pencari",
    font=("Segoe UI", 17, "bold"),
    bg=NAVY,
    fg="#FFFFFF",
).pack(anchor="w")

info_label = tk.Label(
    header_left,
    text="",
    font=("Segoe UI", 10),
    bg=NAVY,
    fg="#93C5FD",
)
info_label.pack(anchor="w", pady=(3, 0))

btn_refresh = tk.Button(
    header_actions,
    text="Refresh Indeks",
    font=("Segoe UI", 10, "bold"),
    bg="#1E293B",
    fg="#E2E8F0",
    activebackground="#334155",
    activeforeground="#FFFFFF",
    relief=tk.FLAT,
    padx=14,
    pady=7,
    width=16,
    cursor="hand2",
    command=refresh_indeks,
)
btn_chart = tk.Button(
    header_actions,
    text="Statistik Chart",
    font=("Segoe UI", 10, "bold"),
    bg="#1E293B",
    fg="#E2E8F0",
    activebackground="#334155",
    activeforeground="#FFFFFF",
    relief=tk.FLAT,
    padx=14,
    pady=7,
    width=16,
    cursor="hand2",
    command=tampilkan_chart,
)
btn_chart.pack(side=tk.LEFT)
btn_refresh.pack(side=tk.LEFT, padx=(10, 0))

# Accent strip biru tipis di bawah header
tk.Frame(root, bg=PRIMARY, height=3).pack(fill=tk.X)

# Kontainer konten utama
content = tk.Frame(root, bg=BG, padx=24, pady=18)
content.pack(fill=tk.BOTH, expand=True)

# --- Bagian Input Kueri ---
search_row = tk.Frame(content, bg=BG)
search_row.pack(fill=tk.X, pady=(0, 14))

input_border = tk.Frame(search_row, bg=BORDER, padx=2, pady=2)
input_border.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 10))

entry_kueri = tk.Entry(
    input_border,
    font=("Segoe UI", 11),
    bg=CARD,
    fg=MUTED,
    relief=tk.FLAT,
    insertbackground=PRIMARY,
)
entry_kueri.pack(fill=tk.X, ipady=8, ipadx=10)
entry_kueri.insert(0, PLACEHOLDER)
entry_kueri.bind("<FocusIn>", on_focus_in)
entry_kueri.bind("<FocusOut>", on_focus_out)
entry_kueri.bind("<KeyRelease>", update_prediksi)
entry_kueri.bind("<Return>", cari_dokumen)

btn_cari = tk.Button(
    search_row,
    text="Cari Dokumen",
    font=("Segoe UI", 10, "bold"),
    bg=PRIMARY,
    fg="#FFFFFF",
    activebackground=PRIMARY_HOVER,
    activeforeground="#FFFFFF",
    relief=tk.FLAT,
    padx=20,
    pady=9,
    cursor="hand2",
    command=cari_dokumen,
)
btn_cari.pack(side=tk.RIGHT)
btn_cari.bind("<Enter>", lambda _e: btn_cari.config(bg=PRIMARY_HOVER))
btn_cari.bind("<Leave>", lambda _e: btn_cari.config(bg=PRIMARY))

# --- Kartu Saran Prediksi ---
pred_card = tk.Frame(content, bg=CARD, highlightbackground=BORDER, highlightthickness=1, padx=14, pady=12)
pred_card.pack(fill=tk.X, pady=(0, 14))

pred_head = tk.Frame(pred_card, bg=CARD)
pred_head.pack(fill=tk.X, pady=(0, 6))

tk.Label(
    pred_head,
    text="Saran Prediksi Kata Berikutnya (Language Model N-gram)",
    font=("Segoe UI", 10, "bold"),
    bg=CARD,
    fg=NAVY,
).pack(side=tk.LEFT)

pred_badge = tk.Label(
    pred_head,
    text="Ketik kueri untuk melihat saran",
    font=("Segoe UI", 9),
    bg=CARD,
    fg=MUTED,
)
pred_badge.pack(side=tk.RIGHT)

list_prediksi = tk.Listbox(
    pred_card,
    height=5,
    font=("Consolas", 10),
    bg=CARD,
    fg=TEXT,
    selectbackground=SELECT_BG,
    selectforeground=SELECT_FG,
    relief=tk.FLAT,
    highlightthickness=0,
    activestyle="none",
    cursor="hand2",
)
list_prediksi.pack(fill=tk.X)
list_prediksi.bind("<<ListboxSelect>>", pilih_prediksi)

# --- Kartu Hasil Pencarian ---
hasil_card = tk.Frame(content, bg=CARD, highlightbackground=BORDER, highlightthickness=1, padx=14, pady=12)
hasil_card.pack(fill=tk.BOTH, expand=True)

hasil_head = tk.Frame(hasil_card, bg=CARD)
hasil_head.pack(fill=tk.X, pady=(0, 6))

tk.Label(
    hasil_head,
    text="Hasil Mesin Pencari Leksikal (TF-IDF + Cosine Similarity)",
    font=("Segoe UI", 10, "bold"),
    bg=CARD,
    fg=NAVY,
).pack(side=tk.LEFT)

hasil_badge = tk.Label(
    hasil_head,
    text="",
    font=("Segoe UI", 9, "bold"),
    bg=CARD,
    fg=GREEN,
)
hasil_badge.pack(side=tk.RIGHT)

hasil_box = scrolledtext.ScrolledText(
    hasil_card,
    wrap=tk.WORD,
    font=("Segoe UI", 10),
    bg=CARD,
    fg=TEXT,
    relief=tk.FLAT,
    highlightthickness=0,
    padx=4,
    pady=4,
    state=tk.DISABLED,
)
hasil_box.pack(fill=tk.BOTH, expand=True)

# Tag warna biar tampilan hasil pencarian rapi & enak dibaca
hasil_box.tag_configure("judul", font=("Segoe UI", 11, "bold"), foreground=PRIMARY_HOVER)
hasil_box.tag_configure("skor", font=("Segoe UI", 9, "bold"), foreground=GREEN)
hasil_box.tag_configure("cuplikan", font=("Segoe UI", 10), foreground="#334155", spacing3=4)
hasil_box.tag_configure("garis", foreground="#E2E8F0", spacing1=2, spacing3=6)
hasil_box.tag_configure("muted", font=("Segoe UI", 10, "italic"), foreground=MUTED)
hasil_box.bind("<Button-1>", klik_hasil_dokumen)
hasil_box.bind("<Motion>", hover_hasil_dokumen)
hasil_box.bind("<Leave>", lambda _event: hasil_box.config(cursor="arrow"))

# Pesan awal di kotak hasil
hasil_box.config(state=tk.NORMAL)
hasil_box.insert(
    tk.END,
    "Mulai ketik 1 atau 2 kata di kotak pencarian di atas untuk melihat prediksi kata berikutnya,\n"
    "lalu klik salah satu saran atau tekan Enter untuk melihat ranking dokumen relevan.",
    "muted",
)
hasil_box.config(state=tk.DISABLED)

update_info()

if __name__ == "__main__":
    root.mainloop()
