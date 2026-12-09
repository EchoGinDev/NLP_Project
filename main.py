"""Main file aplikasi desktop sederhana (Tkinter) untuk Tugas B NLP:
Prediksi Kueri (Language Model N-gram) + Mesin Pencari Leksikal (TF-IDF).
"""

import tkinter as tk
from tkinter import messagebox, scrolledtext

from ngram_model import build_index, load_index, predict_next_word
from search_engine import load_corpus, search_documents

# Muat indeks & korpus saat aplikasi dibuka
print("Memuat indeks dan korpus...")
index_data = load_index()
dokumen_korpus = load_corpus()
prediksi_terakhir = []


# Buat update tulisan info jumlah dokumen, unigram, bigram, sama trigram di bagian atas
def update_info():
    info_label.config(
        text=(
            f"Dokumen: {index_data['jumlah_dokumen']} | "
            f"Unigram: {len(index_data['unigram'])} | "
            f"Bigram: {len(index_data['bigram'])} | "
            f"Trigram: {len(index_data['trigram'])}"
        )
    )


# Jalan otomatis tiap kali ngetik di kotak kueri, buat munculin saran kata selanjutnya
def update_prediksi(_event=None):
    global prediksi_terakhir
    kueri = entry_kueri.get().strip()
    list_prediksi.delete(0, tk.END)
    prediksi_terakhir = predict_next_word(kueri, index_data, top_k=5)

    for saran, prob, model in prediksi_terakhir:
        list_prediksi.insert(tk.END, f"{saran}   (P={prob:.4f}, {model})")


# Kalau salah satu saran diklik, langsung masukin ke kotak kueri terus cari dokumennya
def pilih_prediksi(_event=None):
    pilihan = list_prediksi.curselection()
    if not pilihan:
        return
    saran = prediksi_terakhir[pilihan[0]][0]
    entry_kueri.delete(0, tk.END)
    entry_kueri.insert(0, saran)
    update_prediksi()
    cari_dokumen()


# Buat ngejalanin pencarian dokumen berdasarkan kueri yg diketik, lalu tampilin hasilnya di kotak bawah
def cari_dokumen(_event=None):
    kueri = entry_kueri.get().strip()
    hasil_box.config(state=tk.NORMAL)
    hasil_box.delete("1.0", tk.END)

    if not kueri:
        hasil_box.insert(tk.END, "Masukkan kueri terlebih dahulu.")
        hasil_box.config(state=tk.DISABLED)
        return

    hasil = search_documents(kueri, dokumen_korpus, top_k=5)
    if not hasil:
        hasil_box.insert(tk.END, f"Tidak ada dokumen yang cocok untuk: '{kueri}'")
    else:
        for i, (nama, skor, cuplikan) in enumerate(hasil, start=1):
            hasil_box.insert(tk.END, f"{i}. {nama} (Skor Cosine: {skor:.4f})\n")
            hasil_box.insert(tk.END, f"   {cuplikan}...\n\n")

    hasil_box.config(state=tk.DISABLED)


# Buat bikin ulang index sama muat ulang korpus kalau baru nambahin file di folder corpus
def refresh_indeks():
    global index_data, dokumen_korpus
    index_data = build_index()
    dokumen_korpus = load_corpus(force_rebuild=True)
    update_info()
    update_prediksi()
    messagebox.showinfo("Selesai", f"Indeks diperbarui ({index_data['jumlah_dokumen']} dokumen).")


# --- Antarmuka Desktop (Tkinter) ---
root = tk.Tk()
root.title("Prediksi Kueri & Mesin Pencari - Tugas B NLP")
root.geometry("680x540")

tk.Label(root, text="Prediksi Kueri & Mesin Pencari", font=("Arial", 14, "bold")).pack(pady=(12, 2))
info_label = tk.Label(root, text="", fg="gray")
info_label.pack(pady=(0, 8))

frame_input = tk.Frame(root)
frame_input.pack(fill=tk.X, padx=16)

entry_kueri = tk.Entry(frame_input, font=("Arial", 11))
entry_kueri.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
entry_kueri.bind("<KeyRelease>", update_prediksi)
entry_kueri.bind("<Return>", cari_dokumen)
entry_kueri.focus()

tk.Button(frame_input, text="Cari", width=10, command=cari_dokumen).pack(side=tk.LEFT, padx=(0, 6))
tk.Button(frame_input, text="Refresh Indeks", command=refresh_indeks).pack(side=tk.LEFT)

tk.Label(root, text="Saran Prediksi Kata Berikutnya (klik untuk pilih):", anchor="w").pack(
    fill=tk.X, padx=16, pady=(12, 2)
)
list_prediksi = tk.Listbox(root, height=6, font=("Consolas", 10))
list_prediksi.pack(fill=tk.X, padx=16)
list_prediksi.bind("<<ListboxSelect>>", pilih_prediksi)

tk.Label(root, text="Hasil Mesin Pencari Leksikal (TF-IDF + Cosine Similarity):", anchor="w").pack(
    fill=tk.X, padx=16, pady=(12, 2)
)
hasil_box = scrolledtext.ScrolledText(root, wrap=tk.WORD, font=("Arial", 10), state=tk.DISABLED)
hasil_box.pack(fill=tk.BOTH, expand=True, padx=16, pady=(0, 14))

update_info()

if __name__ == "__main__":
    root.mainloop()
