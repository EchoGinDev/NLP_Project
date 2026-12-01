"""Template antarmuka Web (HTML/CSS/JS) disimpan dalam berkas .py
agar seluruh berkas kode program memenuhi ketentuan format .py.
"""

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="id">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Prediksi Kueri &amp; Mesin Pencari — Tugas B NLP</title>
  <style>
    :root {
      --bg: #f5f7fb;
      --card: #ffffff;
      --text: #1e293b;
      --muted: #64748b;
      --primary: #2563eb;
      --primary-hover: #1d4ed8;
      --border: #e2e8f0;
      --trigram-bg: #dbeafe;
      --trigram-fg: #1e40af;
      --bigram-bg: #dcfce7;
      --bigram-fg: #166534;
      --backoff-bg: #fef3c7;
      --backoff-fg: #92400e;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    .container {
      max-width: 860px;
      margin: 0 auto;
      padding: 36px 20px 64px;
    }
    header {
      text-align: center;
      margin-bottom: 28px;
    }
    header h1 {
      margin: 0 0 6px;
      font-size: 1.85rem;
      letter-spacing: -0.02em;
    }
    header p {
      margin: 0;
      color: var(--muted);
      font-size: 0.96rem;
    }
    .stats-bar {
      display: flex;
      flex-wrap: wrap;
      justify-content: center;
      gap: 10px;
      margin: 18px 0 26px;
    }
    .stat-pill {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 6px 14px;
      font-size: 0.84rem;
      color: var(--muted);
    }
    .stat-pill strong { color: var(--text); }
    .search-wrapper {
      position: relative;
      margin-bottom: 24px;
    }
    .search-box {
      display: flex;
      gap: 10px;
      background: var(--card);
      border: 2px solid var(--border);
      border-radius: 14px;
      padding: 8px 10px;
      box-shadow: 0 6px 20px rgba(15, 23, 42, 0.05);
      transition: border-color 0.15s ease;
    }
    .search-box:focus-within {
      border-color: var(--primary);
    }
    .search-box input {
      flex: 1;
      border: none;
      outline: none;
      font-size: 1.05rem;
      padding: 8px 10px;
      background: transparent;
      color: var(--text);
    }
    .btn {
      border: none;
      border-radius: 10px;
      padding: 10px 18px;
      font-size: 0.94rem;
      font-weight: 600;
      cursor: pointer;
      transition: background 0.15s ease;
    }
    .btn-primary {
      background: var(--primary);
      color: #fff;
    }
    .btn-primary:hover { background: var(--primary-hover); }
    .btn-secondary {
      background: var(--card);
      color: var(--text);
      border: 1px solid var(--border);
      font-size: 0.84rem;
      padding: 6px 12px;
      border-radius: 999px;
    }
    .btn-secondary:hover { background: #f1f5f9; }
    .controls-row {
      display: flex;
      justify-content: flex-end;
      align-items: center;
      gap: 8px;
      margin-bottom: 10px;
      font-size: 0.85rem;
      color: var(--muted);
    }
    .controls-row select {
      border: 1px solid var(--border);
      background: var(--card);
      color: var(--text);
      border-radius: 8px;
      padding: 5px 10px;
      font-size: 0.84rem;
      outline: none;
    }
    .suggestions {
      position: absolute;
      top: calc(100% + 6px);
      left: 0;
      right: 0;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      box-shadow: 0 12px 30px rgba(15, 23, 42, 0.12);
      z-index: 20;
      overflow: hidden;
      display: none;
    }
    .suggestions.open { display: block; }
    .suggestions-header {
      padding: 8px 14px;
      font-size: 0.78rem;
      color: var(--muted);
      background: #f8fafc;
      border-bottom: 1px solid var(--border);
      display: flex;
      justify-content: space-between;
    }
    .suggestion-item {
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 11px 14px;
      cursor: pointer;
      border-bottom: 1px solid #f1f5f9;
      gap: 12px;
    }
    .suggestion-item:last-child { border-bottom: none; }
    .suggestion-item:hover,
    .suggestion-item.active {
      background: #eff6ff;
    }
    .suggestion-query {
      font-size: 0.98rem;
    }
    .suggestion-query .predicted {
      font-weight: 700;
      color: var(--primary);
    }
    .suggestion-meta {
      display: flex;
      align-items: center;
      gap: 8px;
      font-size: 0.8rem;
      color: var(--muted);
      white-space: nowrap;
    }
    .badge {
      padding: 2px 8px;
      border-radius: 999px;
      font-weight: 600;
      font-size: 0.74rem;
    }
    .badge-trigram { background: var(--trigram-bg); color: var(--trigram-fg); }
    .badge-bigram { background: var(--bigram-bg); color: var(--bigram-fg); }
    .badge-backoff { background: var(--backoff-bg); color: var(--backoff-fg); }
    .section-title {
      font-size: 0.95rem;
      font-weight: 600;
      color: var(--muted);
      margin: 0 0 12px;
    }
    .results-list {
      display: flex;
      flex-direction: column;
      gap: 12px;
    }
    .result-card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px 18px;
      box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
    }
    .result-top {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      gap: 12px;
      margin-bottom: 6px;
    }
    .result-title {
      font-weight: 700;
      color: var(--primary);
      font-size: 1.02rem;
    }
    .result-score {
      font-size: 0.82rem;
      color: var(--muted);
      background: #f1f5f9;
      padding: 2px 8px;
      border-radius: 6px;
    }
    .result-snippet {
      margin: 0 0 8px;
      font-size: 0.93rem;
      color: #334155;
    }
    .result-terms {
      font-size: 0.8rem;
      color: var(--muted);
    }
    mark {
      background: #fef08a;
      padding: 0 2px;
      border-radius: 3px;
    }
    .empty-state {
      text-align: center;
      color: var(--muted);
      background: var(--card);
      border: 1px dashed var(--border);
      border-radius: 12px;
      padding: 28px 18px;
      font-size: 0.94rem;
    }
    .toast {
      position: fixed;
      bottom: 20px;
      right: 20px;
      background: #0f172a;
      color: #fff;
      padding: 10px 16px;
      border-radius: 10px;
      font-size: 0.88rem;
      display: none;
      box-shadow: 0 8px 24px rgba(0, 0, 0, 0.2);
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>Prediksi Kueri &amp; Mesin Pencari</h1>
      <p>Language Model N-gram (Unigram, Bigram, Trigram) + Pencarian Leksikal TF-IDF</p>
      <div class="stats-bar" id="statsBar">
        <span class="stat-pill">Dokumen: <strong id="statDocs">-</strong></span>
        <span class="stat-pill">Unigram: <strong id="statUni">-</strong></span>
        <span class="stat-pill">Bigram: <strong id="statBi">-</strong></span>
        <span class="stat-pill">Trigram: <strong id="statTri">-</strong></span>
        <button class="btn btn-secondary" id="rebuildBtn" type="button">Bangun Ulang Indeks</button>
      </div>
    </header>

    <div class="search-wrapper">
      <div class="controls-row">
        <label for="smoothingSelect">Smoothing Language Model:</label>
        <select id="smoothingSelect">
          <option value="add_k:0.01" selected>Add-k / Lidstone (k = 0.01)</option>
          <option value="add_k:0.1">Add-k / Lidstone (k = 0.1)</option>
          <option value="laplace:1">Laplace / Add-One (k = 1)</option>
          <option value="mle:0">MLE (Tanpa Smoothing)</option>
        </select>
      </div>

      <form class="search-box" id="searchForm" autocomplete="off">
        <input
          type="text"
          id="queryInput"
          placeholder="Ketik 1 atau 2 kata kueri, misal: 'mesin' atau 'pengolahan bahasa'..."
          autofocus
        />
        <button class="btn btn-primary" type="submit">Cari</button>
      </form>

      <div class="suggestions" id="suggestionsBox">
        <div class="suggestions-header">
          <span>Saran Prediksi Kata Berikutnya (Language Model)</span>
          <span id="suggestionCount"></span>
        </div>
        <div id="suggestionsList"></div>
      </div>
    </div>

    <div id="resultsSection">
      <div class="empty-state">
        Mulai ketik <strong>1 atau 2 kata</strong> di kotak pencarian untuk melihat prediksi kata berikutnya berdasarkan probabilitas Language Model, lalu tekan <strong>Enter</strong> atau klik <strong>Cari</strong> untuk melihat dokumen relevan.
      </div>
    </div>
  </div>

  <div class="toast" id="toast"></div>

  <script>
    const queryInput = document.getElementById("queryInput");
    const searchForm = document.getElementById("searchForm");
    const suggestionsBox = document.getElementById("suggestionsBox");
    const suggestionsList = document.getElementById("suggestionsList");
    const suggestionCount = document.getElementById("suggestionCount");
    const resultsSection = document.getElementById("resultsSection");
    const rebuildBtn = document.getElementById("rebuildBtn");
    const smoothingSelect = document.getElementById("smoothingSelect");
    const toast = document.getElementById("toast");

    let currentPredictions = [];
    let activeIndex = -1;
    let debounceTimer = null;

    function showToast(msg) {
      toast.textContent = msg;
      toast.style.display = "block";
      setTimeout(() => { toast.style.display = "none"; }, 3000);
    }

    function escapeHtml(str) {
      return str
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }

    function highlightTerms(text, terms) {
      let safe = escapeHtml(text);
      terms.forEach(term => {
        if (!term) return;
        const regex = new RegExp(`\\b(${term.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")})\\b`, "gi");
        safe = safe.replace(regex, "<mark>$1</mark>");
      });
      return safe;
    }

    async function loadStats() {
      const res = await fetch("/api/stats");
      const data = await res.json();
      document.getElementById("statDocs").textContent = data.total_documents ?? 0;
      document.getElementById("statUni").textContent = data.vocabulary_size ?? 0;
      document.getElementById("statBi").textContent = data.unique_bigrams ?? 0;
      document.getElementById("statTri").textContent = data.unique_trigrams ?? 0;
    }

    function renderSuggestions(predictions) {
      currentPredictions = predictions;
      activeIndex = -1;

      if (!predictions.length) {
        suggestionsBox.classList.remove("open");
        suggestionsList.innerHTML = "";
        return;
      }

      suggestionCount.textContent = `${predictions.length} kandidat teratas`;
      suggestionsList.innerHTML = predictions.map((item, idx) => {
        const badgeClass =
          item.model === "trigram"
            ? "badge-trigram"
            : item.model === "bigram"
            ? "badge-bigram"
            : "badge-backoff";
        const basePart = escapeHtml(item.full_query.slice(0, item.full_query.length - item.word.length));
        const predWord = escapeHtml(item.word);
        return `
          <div class="suggestion-item" data-index="${idx}">
            <div class="suggestion-query">${basePart}<span class="predicted">${predWord}</span></div>
            <div class="suggestion-meta">
              <span class="badge ${badgeClass}">${escapeHtml(item.model)}</span>
              <span>P = ${item.probability.toFixed(4)} (${item.ngram_count}/${item.context_count})</span>
            </div>
          </div>
        `;
      }).join("");

      suggestionsBox.classList.add("open");

      suggestionsList.querySelectorAll(".suggestion-item").forEach(el => {
        el.addEventListener("mousedown", (e) => {
          e.preventDefault();
          const idx = Number(el.dataset.index);
          selectPrediction(idx);
        });
      });
    }

    function selectPrediction(idx) {
      const chosen = currentPredictions[idx];
      if (!chosen) return;
      queryInput.value = chosen.full_query;
      queryInput.focus();
      fetchPredictions(chosen.full_query);
      runSearch(chosen.full_query);
    }

    async function fetchPredictions(q) {
      if (!q.trim()) {
        renderSuggestions([]);
        return;
      }
      const [smoothing, kVal] = smoothingSelect.value.split(":");
      try {
        const res = await fetch(
          `/api/predict?q=${encodeURIComponent(q)}&top_k=5&smoothing=${encodeURIComponent(smoothing)}&k=${encodeURIComponent(kVal)}`
        );
        const data = await res.json();
        renderSuggestions(data.predictions || []);
      } catch (err) {
        renderSuggestions([]);
      }
    }

    async function runSearch(q) {
      const trimmed = q.trim();
      if (!trimmed) return;
      suggestionsBox.classList.remove("open");

      const res = await fetch(`/api/search?q=${encodeURIComponent(trimmed)}&top_k=10`);
      const data = await res.json();
      const results = data.results || [];

      if (!results.length) {
        resultsSection.innerHTML = `
          <div class="empty-state">
            Tidak ditemukan dokumen yang cocok dengan kueri <strong>"${escapeHtml(trimmed)}"</strong>.
          </div>
        `;
        return;
      }

      resultsSection.innerHTML = `
        <p class="section-title">Menampilkan ${results.length} dokumen relevan untuk "${escapeHtml(trimmed)}"</p>
        <div class="results-list">
          ${results.map(doc => `
            <article class="result-card">
              <div class="result-top">
                <div class="result-title">${escapeHtml(doc.filename)}</div>
                <div class="result-score">Skor TF-IDF: ${doc.score.toFixed(4)}</div>
              </div>
              <p class="result-snippet">${highlightTerms(doc.snippet, doc.matched_terms)}</p>
              <div class="result-terms">
                Kata cocok: <strong>${escapeHtml(doc.matched_terms.join(", "))}</strong> &middot; Total token: ${doc.token_count}
              </div>
            </article>
          `).join("")}
        </div>
      `;
    }

    queryInput.addEventListener("input", () => {
      clearTimeout(debounceTimer);
      debounceTimer = setTimeout(() => fetchPredictions(queryInput.value), 120);
    });

    smoothingSelect.addEventListener("change", () => {
      if (queryInput.value.trim()) {
        fetchPredictions(queryInput.value);
      }
    });

    queryInput.addEventListener("keydown", (e) => {
      if (!suggestionsBox.classList.contains("open") || !currentPredictions.length) return;
      const items = suggestionsList.querySelectorAll(".suggestion-item");
      if (e.key === "ArrowDown") {
        e.preventDefault();
        activeIndex = (activeIndex + 1) % items.length;
        items.forEach((el, i) => el.classList.toggle("active", i === activeIndex));
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        activeIndex = (activeIndex - 1 + items.length) % items.length;
        items.forEach((el, i) => el.classList.toggle("active", i === activeIndex));
      } else if (e.key === "Enter" && activeIndex >= 0) {
        e.preventDefault();
        selectPrediction(activeIndex);
      } else if (e.key === "Escape") {
        suggestionsBox.classList.remove("open");
      }
    });

    document.addEventListener("click", (e) => {
      if (!e.target.closest(".search-wrapper")) {
        suggestionsBox.classList.remove("open");
      }
    });

    searchForm.addEventListener("submit", (e) => {
      e.preventDefault();
      runSearch(queryInput.value);
    });

    rebuildBtn.addEventListener("click", async () => {
      rebuildBtn.disabled = true;
      rebuildBtn.textContent = "Membangun indeks...";
      try {
        const res = await fetch("/api/rebuild", { method: "POST" });
        const data = await res.json();
        if (res.ok) {
          await loadStats();
          showToast(`Indeks diperbarui (${data.ngram.total_documents} dokumen).`);
        } else {
          showToast(data.error || "Gagal membangun ulang indeks.");
        }
      } finally {
        rebuildBtn.disabled = false;
        rebuildBtn.textContent = "Bangun Ulang Indeks";
      }
    });

    loadStats();
  </script>
</body>
</html>
"""
