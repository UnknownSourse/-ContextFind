"use strict";

const VIEW_META = {
  dashboard: {
    title: "Dashboard",
    subtitle: "Search across your local document knowledge base by meaning.",
  },
  upload: {
    title: "Upload Documents",
    subtitle: "Add PDF, Word (.docx), and Text (.txt) files to your local semantic index.",
  },
  search: {
    title: "Semantic Search",
    subtitle: "Query your documents using natural language rather than exact keywords.",
  },
  documents: {
    title: "My Documents",
    subtitle: "Inspect indexing status, manage files, and trigger incremental re-indexing.",
  },
  history: {
    title: "Search History",
    subtitle: "Review and repeat recent semantic queries stored locally.",
  },
  settings: {
    title: "Settings",
    subtitle: "Customize retrieval top-K, similarity threshold, chunking, and theme.",
  },
};

const state = {
  currentView: "dashboard",
  settings: {
    top_k: 5,
    min_similarity: 0.2,
    chunk_size: 300,
    chunk_overlap: 50,
  },
  documents: [],
  history: [],
  modalText: "",
};

// ---------------------------------------------------------------------------
// Utilities
// ---------------------------------------------------------------------------

function formatBytes(bytes) {
  if (!bytes || bytes <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  const idx = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
  const val = bytes / Math.pow(1024, idx);
  return `${val.toFixed(idx === 0 ? 0 : 1)} ${units[idx]}`;
}

function formatDate(isoString) {
  if (!isoString) return "—";
  const dt = new Date(isoString);
  if (Number.isNaN(dt.getTime())) return isoString;
  return dt.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function showToast(message, type = "info") {
  const container = document.getElementById("toastContainer");
  const toast = document.createElement("div");
  toast.className = `toast ${type}`;
  toast.textContent = message;
  container.appendChild(toast);
  setTimeout(() => {
    toast.remove();
  }, 4200);
}

async function apiFetch(url, options = {}) {
  const response = await fetch(url, options);
  const contentType = response.headers.get("content-type") || "";
  const data = contentType.includes("application/json")
    ? await response.json()
    : { error: await response.text() };

  if (!response.ok) {
    const err = new Error(data.error || `Request failed (${response.status})`);
    err.data = data;
    err.status = response.status;
    throw err;
  }
  return data;
}

/**
 * Safely render text with highlighted terms inside a target DOM element
 * without ever interpreting document text as HTML.
 */
function renderHighlightedText(container, text, terms) {
  container.textContent = "";
  if (!text) return;

  const cleanTerms = (terms || [])
    .filter((t) => typeof t === "string" && t.trim().length > 0)
    .map((t) => t.trim());

  if (cleanTerms.length === 0) {
    container.textContent = text;
    return;
  }

  const escaped = cleanTerms.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  const regex = new RegExp(`(${escaped.join("|")})`, "gi");
  const parts = text.split(regex);
  const termSet = new Set(cleanTerms.map((t) => t.toLowerCase()));

  for (const part of parts) {
    if (!part) continue;
    if (termSet.has(part.toLowerCase())) {
      const mark = document.createElement("mark");
      mark.textContent = part;
      container.appendChild(mark);
    } else {
      container.appendChild(document.createTextNode(part));
    }
  }
}

// ---------------------------------------------------------------------------
// Navigation & Theme
// ---------------------------------------------------------------------------

function switchView(viewName) {
  if (!VIEW_META[viewName]) return;
  state.currentView = viewName;

  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === viewName);
  });
  document.querySelectorAll(".view-section").forEach((sec) => {
    sec.classList.toggle("active", sec.id === `view-${viewName}`);
  });

  document.getElementById("pageTitle").textContent = VIEW_META[viewName].title;
  document.getElementById("pageSubtitle").textContent = VIEW_META[viewName].subtitle;

  closeMobileSidebar();

  if (viewName === "documents") loadDocuments();
  if (viewName === "history") loadHistory();
  if (viewName === "settings") loadSettings();
}

function openMobileSidebar() {
  document.getElementById("sidebar").classList.add("open");
  document.getElementById("sidebarOverlay").classList.add("active");
}

function closeMobileSidebar() {
  document.getElementById("sidebar").classList.remove("open");
  document.getElementById("sidebarOverlay").classList.remove("active");
}

function initTheme() {
  const saved = localStorage.getItem("contextfind_theme") || "light";
  applyTheme(saved);
}

function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem("contextfind_theme", theme);
  const label = document.getElementById("themeToggleLabel");
  if (label) {
    label.textContent = theme === "dark" ? "Light Mode" : "Dark Mode";
  }
}

function toggleTheme() {
  const current = document.documentElement.getAttribute("data-theme") || "light";
  applyTheme(current === "dark" ? "light" : "dark");
}

// ---------------------------------------------------------------------------
// Stats, Settings, Health
// ---------------------------------------------------------------------------

async function loadStats() {
  try {
    const stats = await apiFetch("/api/stats");
    document.getElementById("statTotalDocs").textContent = stats.total_documents ?? 0;
    document.getElementById("statTotalPassages").textContent = stats.total_passages ?? 0;
    document.getElementById("statTotalSearches").textContent = stats.total_searches ?? 0;
    document.getElementById("navDocCount").textContent = stats.total_documents ?? 0;

    const lastDocEl = document.getElementById("statLastDoc");
    if (stats.last_indexed_document) {
      lastDocEl.textContent = stats.last_indexed_document.filename;
      lastDocEl.title = stats.last_indexed_document.filename;
    } else {
      lastDocEl.textContent = "None yet";
      lastDocEl.title = "";
    }

    const dot = document.getElementById("modelStatusDot");
    dot.classList.toggle("loading", !stats.model_loaded);
    document.getElementById("modelNameLabel").textContent = stats.model_name || "all-MiniLM-L6-v2";
  } catch (err) {
    console.error("Failed to load stats:", err);
  }
}

async function loadSettings() {
  try {
    const settings = await apiFetch("/api/settings");
    state.settings = settings;

    document.getElementById("dashTopKInput").value = settings.top_k;
    document.getElementById("dashMinSimInput").value = settings.min_similarity;
    document.getElementById("searchTopKInput").value = settings.top_k;
    document.getElementById("searchMinSimInput").value = settings.min_similarity;

    document.getElementById("settingTopK").value = settings.top_k;
    document.getElementById("settingMinSim").value = settings.min_similarity;
    document.getElementById("settingMinSimLabel").textContent = Number(settings.min_similarity).toFixed(2);
    document.getElementById("settingChunkSize").value = settings.chunk_size;
    document.getElementById("settingChunkOverlap").value = settings.chunk_overlap;
  } catch (err) {
    showToast(`Failed to load settings: ${err.message}`, "error");
  }
}

async function saveSettings(reindexAfter = false) {
  const payload = {
    top_k: Number(document.getElementById("settingTopK").value),
    min_similarity: Number(document.getElementById("settingMinSim").value),
    chunk_size: Number(document.getElementById("settingChunkSize").value),
    chunk_overlap: Number(document.getElementById("settingChunkOverlap").value),
  };

  try {
    const updated = await apiFetch("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    state.settings = updated;
    document.getElementById("dashTopKInput").value = updated.top_k;
    document.getElementById("dashMinSimInput").value = updated.min_similarity;
    document.getElementById("searchTopKInput").value = updated.top_k;
    document.getElementById("searchMinSimInput").value = updated.min_similarity;

    showToast("Settings saved successfully.", "success");

    if (reindexAfter) {
      await runReindex({ force: false });
    }
  } catch (err) {
    showToast(err.message, "error");
  }
}

// ---------------------------------------------------------------------------
// Document Upload
// ---------------------------------------------------------------------------

function renderUploadStatusList(containerId, items) {
  const container = document.getElementById(containerId);
  container.textContent = "";
  for (const item of items) {
    const row = document.createElement("div");
    row.className = "upload-status-item";

    const meta = document.createElement("div");
    meta.className = "upload-file-meta";

    const nameEl = document.createElement("span");
    nameEl.className = "upload-file-name";
    nameEl.textContent = item.filename;

    const subEl = document.createElement("span");
    subEl.className = "upload-file-sub";
    subEl.textContent = `${formatBytes(item.file_size)} · ${item.message}`;

    meta.appendChild(nameEl);
    meta.appendChild(subEl);

    const badge = document.createElement("span");
    badge.className = `status-pill status-${item.status}`;
    badge.textContent = item.status.toUpperCase();

    row.appendChild(meta);
    row.appendChild(badge);
    container.appendChild(row);
  }
}

async function handleFileUpload(fileList, targetContainerId) {
  const files = Array.from(fileList || []);
  if (files.length === 0) return;

  if (targetContainerId === "mainUploadStatusList") {
    document.getElementById("uploadQueueSection").classList.remove("hidden");
  }

  const pendingItems = files.map((file) => ({
    filename: file.name,
    file_size: file.size,
    status: "processing",
    message: "Extracting text & generating embeddings...",
  }));
  renderUploadStatusList(targetContainerId, pendingItems);

  const formData = new FormData();
  for (const file of files) {
    formData.append("files", file);
  }

  try {
    const response = await fetch("/api/upload", {
      method: "POST",
      body: formData,
    });
    const data = await response.json();
    const results = data.results || [];

    if (results.length > 0) {
      renderUploadStatusList(targetContainerId, results);
    }

    if (!response.ok) {
      showToast(data.error || "Upload failed.", "error");
    } else {
      const { indexed = 0, duplicate = 0, error = 0 } = data.summary || {};
      const parts = [];
      if (indexed > 0) parts.push(`${indexed} indexed`);
      if (duplicate > 0) parts.push(`${duplicate} duplicate`);
      if (error > 0) parts.push(`${error} failed`);
      showToast(`Upload complete: ${parts.join(", ")}.`, error > 0 ? "warning" : "success");
    }

    await Promise.all([loadStats(), loadDocuments()]);
  } catch (err) {
    renderUploadStatusList(
      targetContainerId,
      files.map((f) => ({
        filename: f.name,
        file_size: f.size,
        status: "error",
        message: err.message,
      }))
    );
    showToast(`Upload error: ${err.message}`, "error");
  }
}

function setupDropZone(zoneId, inputId, statusListId) {
  const zone = document.getElementById(zoneId);
  const input = document.getElementById(inputId);

  zone.addEventListener("click", (e) => {
    if (e.target.id === "browseFilesBtn") return;
    input.click();
  });

  zone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      input.click();
    }
  });

  zone.addEventListener("dragover", (e) => {
    e.preventDefault();
    zone.classList.add("drag-over");
  });

  zone.addEventListener("dragleave", () => {
    zone.classList.remove("drag-over");
  });

  zone.addEventListener("drop", (e) => {
    e.preventDefault();
    zone.classList.remove("drag-over");
    if (e.dataTransfer && e.dataTransfer.files.length > 0) {
      handleFileUpload(e.dataTransfer.files, statusListId);
    }
  });

  input.addEventListener("change", () => {
    if (input.files && input.files.length > 0) {
      handleFileUpload(input.files, statusListId);
      input.value = "";
    }
  });
}

// ---------------------------------------------------------------------------
// Semantic Search & Result Rendering
// ---------------------------------------------------------------------------

function buildResultCard(result) {
  const card = document.createElement("article");
  card.className = "result-card";

  // Top bar
  const top = document.createElement("div");
  top.className = "result-card-top";

  const docInfo = document.createElement("div");
  docInfo.className = "result-doc-info";

  const filenameEl = document.createElement("span");
  filenameEl.className = "result-filename";
  filenameEl.textContent = result.filename;
  docInfo.appendChild(filenameEl);

  const typeBadge = document.createElement("span");
  typeBadge.className = "meta-pill";
  typeBadge.textContent = (result.file_type || "").toUpperCase();
  docInfo.appendChild(typeBadge);

  if (result.page_number !== null && result.page_number !== undefined) {
    const pageBadge = document.createElement("span");
    pageBadge.className = "meta-pill";
    pageBadge.textContent = `Page ${result.page_number}`;
    docInfo.appendChild(pageBadge);
  }

  const passageBadge = document.createElement("span");
  passageBadge.className = "meta-pill";
  passageBadge.textContent = `Passage #${result.passage_number}`;
  docInfo.appendChild(passageBadge);

  const simBadge = document.createElement("span");
  simBadge.className = `similarity-badge ${result.similarity_percent >= 55 ? "high" : ""}`;
  simBadge.textContent = `${result.similarity_percent.toFixed(1)}% match`;
  simBadge.title = `Cosine similarity: ${result.similarity}`;

  top.appendChild(docInfo);
  top.appendChild(simBadge);
  card.appendChild(top);

  // Passage content
  const passageEl = document.createElement("p");
  passageEl.className = "result-passage-text";
  let expanded = false;
  renderHighlightedText(passageEl, result.snippet, result.highlight_terms);
  card.appendChild(passageEl);

  // Footer
  const footer = document.createElement("div");
  footer.className = "result-card-footer";

  const wordInfo = document.createElement("span");
  wordInfo.className = "muted-text";
  wordInfo.textContent = `${result.word_count} words · Score ${result.similarity.toFixed(3)}`;

  const actions = document.createElement("div");
  actions.className = "result-actions";

  if (result.is_truncated) {
    const toggleBtn = document.createElement("button");
    toggleBtn.type = "button";
    toggleBtn.className = "btn btn-secondary btn-sm";
    toggleBtn.textContent = "View Full Passage";
    toggleBtn.addEventListener("click", () => {
      expanded = !expanded;
      renderHighlightedText(
        passageEl,
        expanded ? result.text : result.snippet,
        result.highlight_terms
      );
      toggleBtn.textContent = expanded ? "Show Less" : "View Full Passage";
    });
    actions.appendChild(toggleBtn);
  } else {
    const modalBtn = document.createElement("button");
    modalBtn.type = "button";
    modalBtn.className = "btn btn-secondary btn-sm";
    modalBtn.textContent = "View Full Passage";
    modalBtn.addEventListener("click", () => openPassageModal(result));
    actions.appendChild(modalBtn);
  }

  if (result.is_truncated) {
    const modalBtn = document.createElement("button");
    modalBtn.type = "button";
    modalBtn.className = "btn btn-ghost btn-sm";
    modalBtn.textContent = "Expand Modal";
    modalBtn.addEventListener("click", () => openPassageModal(result));
    actions.appendChild(modalBtn);
  }

  footer.appendChild(wordInfo);
  footer.appendChild(actions);
  card.appendChild(footer);

  return card;
}

function renderSearchResults(targetPrefix, data) {
  const section = document.getElementById(`${targetPrefix}ResultsSection`);
  const titleEl = document.getElementById(`${targetPrefix}ResultsTitle`);
  const metaEl = document.getElementById(`${targetPrefix}ResultsMeta`);
  const listEl = document.getElementById(`${targetPrefix}ResultsList`);

  section.classList.remove("hidden");
  titleEl.textContent = `Results for "${data.query}"`;
  metaEl.textContent = `Found ${data.result_count} relevant passage(s) across ${data.total_indexed_passages} indexed passage(s) (min similarity ${(data.min_similarity * 100).toFixed(0)}%).`;

  listEl.textContent = "";
  if (!data.results || data.results.length === 0) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    const h4 = document.createElement("h4");
    h4.textContent = "No matching passages found";
    const p = document.createElement("p");
    p.textContent =
      data.total_indexed_passages === 0
        ? "Upload and index some documents first to start searching."
        : "Try rephrasing your query or lowering the minimum similarity threshold.";
    empty.appendChild(h4);
    empty.appendChild(p);
    listEl.appendChild(empty);
    return;
  }

  for (const res of data.results) {
    listEl.appendChild(buildResultCard(res));
  }
}

async function performSearch(query, source = "dashboard") {
  const cleaned = (query || "").trim();
  if (!cleaned) {
    showToast("Please enter a search query.", "warning");
    return;
  }

  const topKInput = document.getElementById(
    source === "search" ? "searchTopKInput" : "dashTopKInput"
  );
  const minSimInput = document.getElementById(
    source === "search" ? "searchMinSimInput" : "dashMinSimInput"
  );

  // Keep both search bars synchronized
  document.getElementById("dashboardSearchInput").value = cleaned;
  document.getElementById("mainSearchInput").value = cleaned;

  const topK = Number(topKInput.value) || state.settings.top_k;
  const minSimilarity = Number(minSimInput.value);

  try {
    const data = await apiFetch("/api/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query: cleaned,
        top_k: topK,
        min_similarity: Number.isNaN(minSimilarity) ? state.settings.min_similarity : minSimilarity,
      }),
    });

    renderSearchResults("dashboard", data);
    renderSearchResults("main", data);

    await Promise.all([loadStats(), loadHistory()]);
  } catch (err) {
    showToast(err.message, "error");
  }
}

// ---------------------------------------------------------------------------
// Passage Modal & Confirm Modal
// ---------------------------------------------------------------------------

function openPassageModal(result) {
  document.getElementById("modalTitle").textContent = result.filename;
  const pageText =
    result.page_number !== null && result.page_number !== undefined
      ? `Page ${result.page_number} · `
      : "";
  document.getElementById("modalMeta").textContent =
    `${pageText}Passage #${result.passage_number} · ${result.similarity_percent.toFixed(1)}% match`;

  const body = document.getElementById("modalBody");
  renderHighlightedText(body, result.text, result.highlight_terms);
  state.modalText = result.text;

  document.getElementById("passageModal").classList.remove("hidden");
}

function closePassageModal() {
  document.getElementById("passageModal").classList.add("hidden");
}

let confirmResolver = null;

function askConfirmation(title, message, confirmLabel = "Confirm") {
  return new Promise((resolve) => {
    confirmResolver = resolve;
    document.getElementById("confirmTitle").textContent = title;
    document.getElementById("confirmMessage").textContent = message;
    document.getElementById("confirmOkBtn").textContent = confirmLabel;
    document.getElementById("confirmModal").classList.remove("hidden");
  });
}

function closeConfirmModal(result) {
  document.getElementById("confirmModal").classList.add("hidden");
  if (confirmResolver) {
    confirmResolver(result);
    confirmResolver = null;
  }
}

// ---------------------------------------------------------------------------
// Document Management
// ---------------------------------------------------------------------------

async function loadDocuments() {
  try {
    const data = await apiFetch("/api/documents");
    state.documents = data.documents || [];

    const summaryEl = document.getElementById("documentsSummaryText");
    summaryEl.textContent = `${data.total_documents} document(s) · ${data.total_passages} indexed passage(s)`;

    const tbody = document.getElementById("documentsTableBody");
    tbody.textContent = "";

    if (state.documents.length === 0) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 7;
      td.className = "empty-table-cell";
      td.textContent = "No documents uploaded yet. Go to Upload Documents to add PDF, DOCX, or TXT files.";
      tr.appendChild(td);
      tbody.appendChild(tr);
      return;
    }

    for (const doc of state.documents) {
      const tr = document.createElement("tr");

      // Filename + error hint
      const tdName = document.createElement("td");
      const titleDiv = document.createElement("div");
      titleDiv.className = "doc-title-cell";
      titleDiv.textContent = doc.filename;
      tdName.appendChild(titleDiv);
      if (doc.error_message) {
        const errDiv = document.createElement("div");
        errDiv.className = "doc-error-hint";
        errDiv.textContent = doc.error_message;
        tdName.appendChild(errDiv);
      }

      // Type
      const tdType = document.createElement("td");
      const typeSpan = document.createElement("span");
      typeSpan.className = "meta-pill";
      typeSpan.textContent = (doc.file_type || "").toUpperCase();
      tdType.appendChild(typeSpan);

      // Size
      const tdSize = document.createElement("td");
      tdSize.textContent = formatBytes(doc.file_size);

      // Passages
      const tdPassages = document.createElement("td");
      tdPassages.textContent =
        doc.page_count !== null && doc.page_count !== undefined
          ? `${doc.passage_count} (${doc.page_count} pg)`
          : `${doc.passage_count}`;

      // Status
      const tdStatus = document.createElement("td");
      const statusSpan = document.createElement("span");
      statusSpan.className = `status-pill status-${doc.status}`;
      statusSpan.textContent = doc.status.toUpperCase();
      tdStatus.appendChild(statusSpan);

      // Indexed At
      const tdDate = document.createElement("td");
      tdDate.textContent = formatDate(doc.indexed_at || doc.uploaded_at);

      // Actions
      const tdActions = document.createElement("td");
      tdActions.className = "text-right";
      const btnGroup = document.createElement("div");
      btnGroup.className = "table-actions";

      const reindexBtn = document.createElement("button");
      reindexBtn.type = "button";
      reindexBtn.className = "btn btn-secondary btn-sm";
      reindexBtn.textContent = "Re-index";
      reindexBtn.addEventListener("click", () =>
        runReindex({ document_id: doc.id, force: true })
      );

      const deleteBtn = document.createElement("button");
      deleteBtn.type = "button";
      deleteBtn.className = "btn btn-danger-outline btn-sm";
      deleteBtn.textContent = "Delete";
      deleteBtn.addEventListener("click", () => handleDeleteDocument(doc));

      btnGroup.appendChild(reindexBtn);
      btnGroup.appendChild(deleteBtn);
      tdActions.appendChild(btnGroup);

      tr.append(tdName, tdType, tdSize, tdPassages, tdStatus, tdDate, tdActions);
      tbody.appendChild(tr);
    }
  } catch (err) {
    showToast(`Failed to load documents: ${err.message}`, "error");
  }
}

async function handleDeleteDocument(doc) {
  const confirmed = await askConfirmation(
    "Delete Document",
    `Delete "${doc.filename}" and remove all ${doc.passage_count} indexed passage embeddings?`,
    "Delete"
  );
  if (!confirmed) return;

  try {
    const res = await apiFetch(`/api/documents/${doc.id}`, { method: "DELETE" });
    showToast(res.message || "Document deleted.", "success");
    await Promise.all([loadDocuments(), loadStats()]);
  } catch (err) {
    showToast(err.message, "error");
  }
}

async function runReindex(options = {}) {
  try {
    showToast("Re-indexing documents...", "info");
    const res = await apiFetch("/api/reindex", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(options),
    });
    showToast(
      `Re-index finished: ${res.reindexed} updated, ${res.skipped} unchanged, ${res.errors} errors.`,
      res.errors > 0 ? "warning" : "success"
    );
    await Promise.all([loadDocuments(), loadStats()]);
  } catch (err) {
    showToast(`Re-index failed: ${err.message}`, "error");
  }
}

// ---------------------------------------------------------------------------
// Search History
// ---------------------------------------------------------------------------

function buildHistoryItem(entry) {
  const row = document.createElement("div");
  row.className = "history-item";

  const info = document.createElement("div");
  const qEl = document.createElement("div");
  qEl.className = "history-query";
  qEl.textContent = entry.query;

  const metaEl = document.createElement("div");
  metaEl.className = "history-meta";
  const topPct =
    entry.top_score !== null && entry.top_score !== undefined
      ? ` · Top match ${(entry.top_score * 100).toFixed(1)}%`
      : "";
  metaEl.textContent = `${formatDate(entry.created_at)} · ${entry.result_count} result(s)${topPct}`;

  info.appendChild(qEl);
  info.appendChild(metaEl);

  const repeatBtn = document.createElement("button");
  repeatBtn.type = "button";
  repeatBtn.className = "btn btn-secondary btn-sm";
  repeatBtn.textContent = "Repeat Search";
  repeatBtn.addEventListener("click", () => {
    switchView("search");
    performSearch(entry.query, "search");
  });

  row.appendChild(info);
  row.appendChild(repeatBtn);
  return row;
}

async function loadHistory() {
  try {
    const data = await apiFetch("/api/history?limit=50");
    state.history = data.history || [];

    // Full history list
    const fullContainer = document.getElementById("historyListContainer");
    fullContainer.textContent = "";
    if (state.history.length === 0) {
      const empty = document.createElement("div");
      empty.className = "empty-state";
      const h4 = document.createElement("h4");
      h4.textContent = "No search history";
      const p = document.createElement("p");
      p.textContent = "Your recent semantic searches will appear here.";
      empty.appendChild(h4);
      empty.appendChild(p);
      fullContainer.appendChild(empty);
    } else {
      for (const entry of state.history) {
        fullContainer.appendChild(buildHistoryItem(entry));
      }
    }

    // Dashboard recent 5
    const recentContainer = document.getElementById("dashRecentHistory");
    recentContainer.textContent = "";
    const recent = state.history.slice(0, 5);
    if (recent.length === 0) {
      const empty = document.createElement("div");
      empty.className = "empty-inline";
      empty.textContent = "No recent searches yet.";
      recentContainer.appendChild(empty);
    } else {
      for (const entry of recent) {
        recentContainer.appendChild(buildHistoryItem(entry));
      }
    }
  } catch (err) {
    console.error("Failed to load history:", err);
  }
}

async function handleClearHistory() {
  const confirmed = await askConfirmation(
    "Clear Search History",
    "Remove all saved search queries from your local history?",
    "Clear History"
  );
  if (!confirmed) return;

  try {
    const res = await apiFetch("/api/history", { method: "DELETE" });
    showToast(res.message || "Search history cleared.", "success");
    await Promise.all([loadHistory(), loadStats()]);
  } catch (err) {
    showToast(err.message, "error");
  }
}

// ---------------------------------------------------------------------------
// Initialization
// ---------------------------------------------------------------------------

document.addEventListener("DOMContentLoaded", () => {
  initTheme();

  // Sidebar navigation
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });
  document.querySelectorAll("[data-jump-view]").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.jumpView));
  });
  document.getElementById("quickUploadBtn").addEventListener("click", () => switchView("upload"));

  // Mobile sidebar
  document.getElementById("openSidebarBtn").addEventListener("click", openMobileSidebar);
  document.getElementById("closeSidebarBtn").addEventListener("click", closeMobileSidebar);
  document.getElementById("sidebarOverlay").addEventListener("click", closeMobileSidebar);

  // Theme toggle
  document.getElementById("themeToggleBtn").addEventListener("click", toggleTheme);

  // Search forms
  document.getElementById("dashboardSearchForm").addEventListener("submit", (e) => {
    e.preventDefault();
    performSearch(document.getElementById("dashboardSearchInput").value, "dashboard");
  });
  document.getElementById("mainSearchForm").addEventListener("submit", (e) => {
    e.preventDefault();
    performSearch(document.getElementById("mainSearchInput").value, "search");
  });

  // Sample queries
  document.querySelectorAll(".sample-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      const q = chip.dataset.query;
      document.getElementById("dashboardSearchInput").value = q;
      performSearch(q, "dashboard");
    });
  });

  // Drop zones & browse button
  setupDropZone("dashDropZone", "dashFileInput", "dashUploadStatusList");
  setupDropZone("mainDropZone", "mainFileInput", "mainUploadStatusList");
  document.getElementById("browseFilesBtn").addEventListener("click", () => {
    document.getElementById("mainFileInput").click();
  });
  document.getElementById("clearUploadQueueBtn").addEventListener("click", () => {
    document.getElementById("mainUploadStatusList").textContent = "";
    document.getElementById("uploadQueueSection").classList.add("hidden");
  });

  // Documents actions
  document.getElementById("reindexIncrementalBtn").addEventListener("click", () =>
    runReindex({ force: false })
  );
  document.getElementById("reindexForceBtn").addEventListener("click", () =>
    runReindex({ force: true })
  );

  // History actions
  document.getElementById("clearHistoryBtn").addEventListener("click", handleClearHistory);

  // Settings form
  document.getElementById("settingMinSim").addEventListener("input", (e) => {
    document.getElementById("settingMinSimLabel").textContent = Number(e.target.value).toFixed(2);
  });
  document.getElementById("settingsForm").addEventListener("submit", (e) => {
    e.preventDefault();
    saveSettings(false);
  });
  document.getElementById("saveAndReindexBtn").addEventListener("click", () => {
    saveSettings(true);
  });

  // Passage modal
  document.getElementById("closeModalBtn").addEventListener("click", closePassageModal);
  document.getElementById("modalDoneBtn").addEventListener("click", closePassageModal);
  document.getElementById("passageModal").addEventListener("click", (e) => {
    if (e.target.id === "passageModal") closePassageModal();
  });
  document.getElementById("copyPassageBtn").addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(state.modalText);
      showToast("Passage copied to clipboard.", "success");
    } catch {
      showToast("Could not copy to clipboard.", "warning");
    }
  });

  // Confirm modal
  document.getElementById("closeConfirmBtn").addEventListener("click", () => closeConfirmModal(false));
  document.getElementById("confirmCancelBtn").addEventListener("click", () => closeConfirmModal(false));
  document.getElementById("confirmOkBtn").addEventListener("click", () => closeConfirmModal(true));

  // Initial data load
  Promise.all([loadStats(), loadSettings(), loadDocuments(), loadHistory()]);
});
