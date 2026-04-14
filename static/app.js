const sessionId = crypto.randomUUID();
const chatLog = document.getElementById("chat-log");
const chatForm = document.getElementById("chat-form");
const messageInput = document.getElementById("message");
const ingestForm = document.getElementById("ingest-form");
const pdfInput = document.getElementById("pdf-files");
const ingestResult = document.getElementById("ingest-result");
const ingestJobs = document.getElementById("ingest-jobs");
let latestJobs = [];
const showTrace = new URLSearchParams(window.location.search).get("debug_trace") === "1";

function appendMessage(role, text, citations = [], trace = null) {
  const wrapper = document.createElement("div");
  wrapper.className = "msg";

  const roleEl = document.createElement("div");
  roleEl.className = "role";
  roleEl.textContent = role;

  const textEl = document.createElement("div");
  textEl.textContent = text;

  wrapper.appendChild(roleEl);
  wrapper.appendChild(textEl);

  if (citations && citations.length) {
    const citationDiv = document.createElement("div");
    citationDiv.className = "citations";
    citationDiv.innerHTML = "<strong>Citations:</strong><br/>";
    citations.forEach((c) => {
      const link = document.createElement("a");
      link.href = `/source/${encodeURIComponent(c.chunk_id)}`;
      link.target = "_blank";
      link.textContent = `${c.source_file} | ${c.page_or_section} | ${c.chunk_id}`;
      citationDiv.appendChild(link);
      citationDiv.appendChild(document.createElement("br"));
    });
    wrapper.appendChild(citationDiv);
  }

  if (showTrace && trace) {
    const traceEl = document.createElement("div");
    traceEl.className = "trace";
    traceEl.textContent = `intent=${trace.intent} route=${trace.route} mode=${trace.mode || "-"}`;
    wrapper.appendChild(traceEl);
  }

  chatLog.appendChild(wrapper);
  chatLog.scrollTop = chatLog.scrollHeight;
}

chatForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const message = messageInput.value.trim();
  if (!message) return;

  appendMessage("You", message);
  messageInput.value = "";

  const resp = await fetch("/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: sessionId, message }),
  });

  if (!resp.ok) {
    const err = await resp.text();
    appendMessage("Agent", `Error: ${err}`);
    return;
  }
  const data = await resp.json();
  appendMessage("Agent", data.answer_text, data.citations || [], data.pipeline_trace || null);
});

ingestForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const files = pdfInput.files;
  if (!files || files.length === 0) {
    ingestResult.textContent = "Chua chon file PDF.";
    return;
  }

  const formData = new FormData();
  Array.from(files).forEach((f) => formData.append("files", f));

  ingestResult.textContent = "Dang submit ingest jobs...";
  const resp = await fetch("/ingest", { method: "POST", body: formData });
  const text = await resp.text();
  ingestResult.textContent = text;
  await refreshIngestJobs(true);
});

function summarizeJob(job) {
  const parts = [
    `file=${job.source_file || "-"}`,
    `status=${job.status || "-"}`,
    `remote=${job.remote_status || "-"}`,
  ];
  if (job.created_at) parts.push(`uploaded_at=${job.created_at}`);
  if (job.updated_at) parts.push(`updated_at=${job.updated_at}`);
  if (job.request_id) parts.push(`request_id=${job.request_id}`);
  if (job.poll_count !== undefined) parts.push(`poll_count=${job.poll_count}`);
  if (job.retry_count !== undefined) parts.push(`retry_count=${job.retry_count}`);
  if (job.next_retry_at) parts.push(`next_retry_at=${job.next_retry_at}`);
  if (job.chunks_indexed) parts.push(`chunks_indexed=${job.chunks_indexed}`);
  if (job.error) parts.push(`error=${job.error}`);
  return parts.join(" | ");
}

function renderIngestJobs(jobs) {
  latestJobs = jobs || [];
  if (!jobs || jobs.length === 0) {
    ingestJobs.textContent = "No jobs yet.";
    return;
  }
  const lines = jobs.map((j) => summarizeJob(j));
  ingestJobs.textContent = lines.join("\n");
}

async function refreshIngestJobs(refresh = true) {
  try {
    const url = refresh ? "/ingest/jobs/refresh" : "/ingest/jobs";
    const method = refresh ? "POST" : "GET";
    const resp = await fetch(url, { method });
    if (!resp.ok) {
      ingestJobs.textContent = `Load jobs failed: HTTP ${resp.status}`;
      return;
    }
    const data = await resp.json();
    renderIngestJobs(data.jobs || []);
  } catch (err) {
    ingestJobs.textContent = `Load jobs failed: ${String(err)}`;
  }
}

setInterval(() => {
  const hasActive = latestJobs.some((j) => {
    const s = String(j.status || "").toLowerCase();
    if (s === "processing" || s === "completed" || s === "waiting_retry") return true;
    const remote = String(j.remote_status || "").toLowerCase();
    const retryableFailed =
      s === "failed" &&
      (remote === "complete" || remote === "completed" || remote === "success" || remote === "succeeded" || remote === "done") &&
      !!j.markdown_path &&
      Number(j.chunks_indexed || 0) === 0;
    return retryableFailed;
  });
  refreshIngestJobs(hasActive);
}, 3000);

refreshIngestJobs(false);
