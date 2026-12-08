const $ = (id) => document.getElementById(id);

const chat = $("chat");
const form = $("ask-form");
const input = $("question");
const send = $("send");
const welcome = $("welcome");
const statusBox = $("status");
const statusText = $("status-text");
const docSummary = $("doc-summary");
const examples = $("examples");
const library = $("library");
const drop = $("drop");
const fileInput = $("file-input");
const uploadStatus = $("upload-status");
const docItems = $("doc-items");
const checkToggle = $("check-toggle");
const runTest = $("run-test");
const testSize = $("test-size");
const testProgress = $("test-progress");
const testBar = $("test-bar");
const testStage = $("test-stage");
const openReport = $("open-report");
const report = $("report");
const reportBody = $("report-body");
const dragOverlay = $("drag-overlay");

const SAMPLE_QUESTIONS = {
  "employee_handbook.md": ["How many vacation days do I get?", "I was sick Monday to Thursday. Do I need a doctor's note?"],
  "travel_and_expenses.md": ["What is the hotel limit in Paris?"],
  "tallyleaf_product_faq.md": ["Does Tallyleaf have a Linux app?"],
};

let busy = false;
let documents = [];
let lastReport = null;

function escapeHtml(text) {
  return String(text ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}

function withCitations(text) {
  return escapeHtml(text).replace(/\[([^\]\n]+?\.(?:md|txt|pdf|docx))\]/gi, '<span class="cite">$1</span>');
}

function formatSize(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

function percent(value) {
  return value == null ? "n/a" : `${Math.round(value * 100)}%`;
}

function scrollDown() {
  chat.scrollTop = chat.scrollHeight;
}

async function api(path, options = {}) {
  const response = await fetch(path, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok && !data.errors) {
    const detail = typeof data.detail === "string" ? data.detail : "Something went wrong.";
    throw new Error(detail);
  }
  return { ok: response.ok, data };
}

function addMessage(role, html, extraClass = "") {
  welcome.hidden = true;
  const message = document.createElement("div");
  message.className = `message ${role} ${extraClass}`.trim();
  message.innerHTML = `<div class="bubble">${html}</div>`;
  chat.appendChild(message);
  scrollDown();
  return message;
}

function addTyping() {
  welcome.hidden = true;
  const message = document.createElement("div");
  message.className = "message bot";
  message.innerHTML = '<div class="bubble typing"><span></span><span></span><span></span></div>';
  chat.appendChild(message);
  scrollDown();
  return message;
}

function renderSources(sources) {
  if (!sources.length) return "";
  const items = sources
    .map(
      (s, i) => `
      <div class="source">
        <div class="source-head">${escapeHtml(s.source)}<span>#${i + 1}</span></div>
        <div class="source-text">${escapeHtml(s.text)}</div>
      </div>`
    )
    .join("");
  const label = sources.length === 1 ? "1 passage used" : `${sources.length} passages used`;
  return `<details class="sources"><summary>${label}</summary>${items}</details>`;
}

const VERDICTS = {
  grounded: "Grounded in the sources",
  partly_supported: "Partly supported, check the details",
  unsupported: "Not supported by the sources",
  abstained: "Said the documents don't cover this",
  unknown: "Could not check this answer",
};

async function checkAnswer(message, question, data) {
  const badge = document.createElement("div");
  badge.className = "badge";
  badge.innerHTML = '<span class="spin"></span>Checking for hallucinations';
  message.querySelector(".meta").after(badge);
  scrollDown();
  try {
    const { data: result } = await api("/check", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, answer: data.answer, source_ids: data.sources.map((s) => s.id) }),
    });
    const score = result.faithfulness ? `, ${result.faithfulness} out of 5` : "";
    badge.className = `badge ${result.verdict}`;
    badge.textContent = `${VERDICTS[result.verdict] || VERDICTS.unknown}${score}`;
    badge.title = result.reason || "";
    if (result.unsupported_claims && result.unsupported_claims.length) {
      const claims = document.createElement("div");
      claims.className = `claims ${result.verdict}`;
      claims.innerHTML = `<p>Not found in the sources</p><ul>${result.unsupported_claims.map((c) => `<li>${escapeHtml(c)}</li>`).join("")}</ul>`;
      badge.after(claims);
    }
  } catch (error) {
    badge.className = "badge";
    badge.textContent = VERDICTS.unknown;
  }
  scrollDown();
}

async function ask(question) {
  if (busy) return;
  busy = true;
  send.disabled = true;
  addMessage("user", escapeHtml(question));
  const typing = addTyping();
  const started = performance.now();

  try {
    const { data } = await api("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    typing.remove();
    const seconds = ((performance.now() - started) / 1000).toFixed(1);
    const message = addMessage("bot", withCitations(data.answer));
    message.insertAdjacentHTML("beforeend", `<div class="meta">Answered in ${seconds}s</div>${renderSources(data.sources)}`);
    scrollDown();
    if (checkToggle.checked) checkAnswer(message, question, data);
  } catch (error) {
    typing.remove();
    addMessage("bot", escapeHtml(error.message || "Could not reach the server."), "error");
  } finally {
    busy = false;
    send.disabled = false;
    input.focus();
  }
}

function renderWelcome() {
  examples.innerHTML = "";
  if (!documents.length) {
    $("welcome-title").textContent = "Add a document to get started";
    docSummary.textContent = "Upload a PDF, Word file, text or Markdown file on the left, then ask anything about it.";
    return;
  }
  $("welcome-title").textContent = "What would you like to know?";
  const names = documents.map((d) => d.name);
  docSummary.textContent =
    names.length === 1 ? `Ask anything about ${names[0]}.` : `Ask anything about your ${names.length} documents.`;
  names
    .flatMap((n) => SAMPLE_QUESTIONS[n] || [])
    .slice(0, 4)
    .forEach((q) => {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = q;
      button.addEventListener("click", () => ask(q));
      examples.appendChild(button);
    });
}

function renderDocuments() {
  if (!documents.length) {
    docItems.innerHTML = '<li class="empty">No documents yet</li>';
  } else {
    docItems.innerHTML = documents
      .map((d) => {
        const type = d.name.split(".").pop();
        const chunks = d.chunks === 1 ? "1 chunk" : `${d.chunks} chunks`;
        return `
        <li>
          <span class="doc-type">${escapeHtml(type)}</span>
          <div class="doc-info">
            <div class="doc-name" title="${escapeHtml(d.name)}">${escapeHtml(d.name)}</div>
            <div class="doc-meta">${formatSize(d.size)}, ${chunks}</div>
          </div>
          <button type="button" class="icon-button" data-delete="${escapeHtml(d.name)}" aria-label="Remove ${escapeHtml(d.name)}">
            <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 7h16M10 11v6M14 11v6M6 7l1 12a2 2 0 0 0 2 2h6a2 2 0 0 0 2-2l1-12M9 7V4h6v3"/></svg>
          </button>
        </li>`;
      })
      .join("");
  }
  renderWelcome();
}

function showNotice(kind, html) {
  uploadStatus.hidden = false;
  uploadStatus.className = `notice ${kind}`;
  uploadStatus.innerHTML = html;
}

async function loadDocuments() {
  try {
    const { data } = await api("/documents");
    documents = data.documents;
    renderDocuments();
  } catch (error) {
    docItems.innerHTML = `<li class="empty">${escapeHtml(error.message)}</li>`;
  }
}

async function uploadFiles(fileList) {
  const files = Array.from(fileList);
  if (!files.length) return;
  const body = new FormData();
  files.forEach((f) => body.append("files", f));
  drop.classList.add("busy");
  const label = files.length === 1 ? files[0].name : `${files.length} files`;
  showNotice("", `Reading and indexing ${escapeHtml(label)}`);
  try {
    const { data } = await api("/documents", { method: "POST", body });
    documents = data.documents;
    renderDocuments();
    const parts = [];
    if (data.added.length) parts.push(`Added ${data.added.map(escapeHtml).join(", ")}. You can ask about it now.`);
    if (data.errors.length) {
      parts.push(`<ul>${data.errors.map((e) => `<li><b>${escapeHtml(e.name)}</b>: ${escapeHtml(e.error)}</li>`).join("")}</ul>`);
    }
    showNotice(data.added.length ? "good" : "bad", parts.join(""));
  } catch (error) {
    showNotice("bad", escapeHtml(error.message));
  } finally {
    drop.classList.remove("busy");
    fileInput.value = "";
    loadStatus();
  }
}

async function deleteDocument(name) {
  if (!confirm(`Remove ${name}? The assistant will stop using it.`)) return;
  try {
    const { data } = await api(`/documents/${encodeURIComponent(name)}`, { method: "DELETE" });
    documents = data.documents;
    renderDocuments();
    showNotice("good", `Removed ${escapeHtml(name)}.`);
  } catch (error) {
    showNotice("bad", escapeHtml(error.message));
  }
}

function flagsFor(item) {
  const flags = [];
  if (!item.answerable && !item.abstained) flags.push(["fail", "Answered something the documents don't cover"]);
  if (item.answerable && item.abstained) flags.push(["warn", "Refused a question the documents answer"]);
  if (item.faithfulness != null && item.faithfulness < 4) flags.push(["fail", "Possible hallucination"]);
  if (item.answerable && item.retrieval_hit === false) flags.push(["warn", "Missed the right document"]);
  if (item.correctness != null && item.correctness < 4 && item.faithfulness >= 4) flags.push(["warn", "Incomplete or off target"]);
  return flags;
}

function renderReport(job) {
  const s = job.summary;
  const items = job.items;
  const hallucinations = items.filter((i) => (i.faithfulness != null && i.faithfulness < 4) || (!i.answerable && !i.abstained)).length;
  const passed = items.filter((i) => i.passed).length;
  const tone = (value, good, ok) => (value == null ? "" : value >= good ? "good" : value >= ok ? "warn" : "bad");

  const stats = `
    <div class="stats">
      <div class="stat ${tone(s.pass_rate, 0.9, 0.7)}"><b>${percent(s.pass_rate)}</b><span>passed</span></div>
      <div class="stat ${hallucinations ? "bad" : "good"}"><b>${hallucinations}</b><span>possible hallucinations</span></div>
      <div class="stat ${tone(s.correctness, 4.5, 3.5)}"><b>${s.correctness == null ? "n/a" : s.correctness.toFixed(1)}</b><span>correctness out of 5</span></div>
      <div class="stat ${tone(s.abstention_accuracy, 1, 0.5)}"><b>${percent(s.abstention_accuracy)}</b><span>out of scope questions refused</span></div>
    </div>`;

  const headline = `<p class="headline">${passed} of ${items.length} questions passed. The right document was found ${percent(s.retrieval_hit_rate)} of the time, and answers averaged ${s.faithfulness == null ? "n/a" : s.faithfulness.toFixed(1)} out of 5 for staying faithful to the sources.</p>`;

  const cards = items
    .map((i) => {
      const flags = flagsFor(i)
        .map(([kind, text]) => `<span class="tag ${kind}">${escapeHtml(text)}</span>`)
        .join("");
      const kind = i.answerable ? `From ${escapeHtml(i.expected_source)}` : "Not in the documents";
      return `
      <div class="item ${i.passed ? "" : "fail"}">
        <div class="item-head">
          <span class="tag ${i.passed ? "" : "fail"}">${i.passed ? "PASS" : "FAIL"}</span>
          <span class="item-question">${escapeHtml(i.question)}</span>
        </div>
        <dl>
          <dt>Answer</dt><dd>${withCitations(i.answer)}</dd>
          <dt>Expected</dt><dd>${escapeHtml(i.reference_answer)}</dd>
          <dt>Question type</dt><dd>${kind}</dd>
          ${i.answerable ? `<dt>Scores</dt><dd>correctness ${i.correctness ?? "n/a"}, faithfulness ${i.faithfulness ?? "n/a"}</dd>` : ""}
          <dt>Grader</dt><dd>${escapeHtml(i.judge_reason)}</dd>
        </dl>
        ${flags ? `<div class="flags">${flags}</div>` : ""}
      </div>`;
    })
    .join("");

  reportBody.innerHTML = headline + stats + cards;
}

async function startTest() {
  runTest.disabled = true;
  testProgress.hidden = false;
  testBar.parentElement.classList.add("indeterminate");
  testBar.style.width = "";
  testStage.textContent = "Starting";
  try {
    const { data: job } = await api("/evaluations", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ questions: Number(testSize.value) }),
    });
    await followTest(job.id);
  } catch (error) {
    testStage.textContent = error.message;
    testBar.parentElement.classList.remove("indeterminate");
    runTest.disabled = false;
  }
}

async function followTest(id) {
  while (true) {
    const { data: job } = await api(`/evaluations/${id}`);
    if (job.done > 0) {
      testBar.parentElement.classList.remove("indeterminate");
      testBar.style.width = `${Math.round((job.done / job.total) * 100)}%`;
      testStage.textContent = `${job.stage}, ${job.done} of ${job.total} done`;
    } else {
      testStage.textContent = job.stage;
    }
    if (job.status === "finished") {
      lastReport = job;
      testStage.textContent = `Finished. ${job.items.filter((i) => i.passed).length} of ${job.items.length} passed.`;
      testBar.style.width = "100%";
      openReport.hidden = false;
      runTest.disabled = false;
      renderReport(job);
      report.showModal();
      return;
    }
    if (job.status === "failed") {
      testBar.parentElement.classList.remove("indeterminate");
      testStage.textContent = `The test stopped: ${job.error}`;
      runTest.disabled = false;
      return;
    }
    await new Promise((r) => setTimeout(r, 1200));
  }
}

async function loadStatus() {
  try {
    const { data } = await api("/health");
    if (data.index_loaded) {
      statusBox.className = "status ok";
      statusText.innerHTML = `Ready<span class="model">, using ${escapeHtml(data.chat_model)}</span>`;
    } else {
      statusBox.className = "status bad";
      statusText.textContent = "Starting";
      docSummary.textContent = data.error ? `Still starting up: ${data.error} Trying again shortly.` : "Loading the documents.";
      setTimeout(loadStatus, 5000);
    }
  } catch (error) {
    statusBox.className = "status bad";
    statusText.textContent = "Offline";
    docSummary.textContent = "Could not reach the server.";
    setTimeout(loadStatus, 5000);
  }
}

function resizeInput() {
  input.style.height = "auto";
  input.style.height = `${input.scrollHeight}px`;
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const question = input.value.trim();
  if (!question) return;
  input.value = "";
  resizeInput();
  ask(question);
});

input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    form.requestSubmit();
  }
});

input.addEventListener("input", resizeInput);

fileInput.addEventListener("change", () => uploadFiles(fileInput.files));

docItems.addEventListener("click", (event) => {
  const button = event.target.closest("[data-delete]");
  if (button) deleteDocument(button.dataset.delete);
});

let dragDepth = 0;
window.addEventListener("dragenter", (event) => {
  if (!event.dataTransfer.types.includes("Files")) return;
  dragDepth += 1;
  dragOverlay.hidden = false;
});
window.addEventListener("dragleave", () => {
  dragDepth = Math.max(0, dragDepth - 1);
  if (!dragDepth) dragOverlay.hidden = true;
});
window.addEventListener("dragover", (event) => event.preventDefault());
window.addEventListener("drop", (event) => {
  event.preventDefault();
  dragDepth = 0;
  dragOverlay.hidden = true;
  if (event.dataTransfer.files.length) uploadFiles(event.dataTransfer.files);
});

checkToggle.checked = localStorage.getItem("checkAnswers") !== "off";
checkToggle.addEventListener("change", () => localStorage.setItem("checkAnswers", checkToggle.checked ? "on" : "off"));

runTest.addEventListener("click", startTest);
openReport.addEventListener("click", () => {
  if (lastReport) {
    renderReport(lastReport);
    report.showModal();
  }
});
$("close-report").addEventListener("click", () => report.close());
report.addEventListener("click", (event) => {
  if (event.target === report) report.close();
});

$("open-library").addEventListener("click", () => library.classList.add("open"));
$("close-library").addEventListener("click", () => library.classList.remove("open"));

loadStatus();
loadDocuments();
input.focus();
