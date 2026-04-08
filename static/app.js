const sessionId = crypto.randomUUID();
const chatLog = document.getElementById("chat-log");
const chatForm = document.getElementById("chat-form");
const messageInput = document.getElementById("message");
const ingestForm = document.getElementById("ingest-form");
const pdfInput = document.getElementById("pdf-files");
const ingestResult = document.getElementById("ingest-result");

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

  if (trace) {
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

  ingestResult.textContent = "Dang ingest...";
  const resp = await fetch("/ingest", { method: "POST", body: formData });
  const text = await resp.text();
  ingestResult.textContent = text;
});
