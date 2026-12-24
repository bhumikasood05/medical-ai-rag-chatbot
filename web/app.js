/* MedRAG AI — Interactive Healthcare RAG Frontend */

const state = {
  view: 'chat',
  messages: [],
  retrievalMode: 'hybrid',
  topK: 4,
  strictMode: true,
  groqKey: '',
  modelName: 'llama-3.1-8b-instant',
  busy: false,
};

const VIEW_TITLES = {
  chat: 'Clinical Chat',
  lab: 'Search Lab',
  library: 'Knowledge Library',
  arch: 'Architecture',
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function showToast(text) {
  const el = $('#toast');
  el.textContent = text;
  el.hidden = false;
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => (el.hidden = true), 2800);
}

function esc(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function renderMarkdown(raw) {
  let text = esc(raw);
  text = text.replace(/`\[(\d+)\]`/g, '<span class="cite-chip">[$1]</span>');
  text = text.replace(/\[(\d+)\]/g, '<span class="cite-chip">[$1]</span>');
  text = text.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
  text = text.replace(/\*(.+?)\*/g, '<em>$1</em>');

  const lines = text.split('\n');
  let html = '';
  let inList = false;
  for (const line of lines) {
    const t = line.trim();
    if (t.startsWith('- ')) {
      if (!inList) {
        html += '<ul>';
        inList = true;
      }
      html += `<li>${t.slice(2)}</li>`;
    } else {
      if (inList) {
        html += '</ul>';
        inList = false;
      }
      if (t) html += `<p>${t}</p>`;
    }
  }
  if (inList) html += '</ul>';
  return html;
}

function switchView(name) {
  state.view = name;
  $$('.nav-item').forEach((b) => b.classList.toggle('active', b.dataset.view === name));
  $$('.view').forEach((v) => v.classList.toggle('active', v.id === `view-${name}`));
  $('#view-heading').textContent = VIEW_TITLES[name] || 'MedRAG AI';
  if (name === 'library') loadLibrary();
  if (name === 'lab' && !$('#lab-results').innerHTML.trim()) runLabSearch();
}

async function refreshStatus() {
  try {
    const res = await fetch('/api/status');
    const data = await res.json();
    $('#nav-doc-count').textContent = data.doc_count;
    $('#engine-meta-text').textContent = `${data.doc_count} docs · ${data.chunk_count} chunks · ${data.dense_backend}`;
    const llmOn = Boolean(state.groqKey || data.has_env_groq_key);
    $('#mode-badge-text').textContent = llmOn ? `Groq ${state.modelName}` : 'Extractive Demo Mode';
    $('#engine-status-label').textContent =
      state.retrievalMode === 'hybrid'
        ? 'Hybrid RRF Ready'
        : state.retrievalMode === 'semantic'
          ? 'Vector Mode Ready'
          : 'BM25 Mode Ready';
  } catch {
    $('#engine-meta-text').textContent = 'Offline';
  }
}

function buildCitationCards(citations) {
  return citations
    .map((c) => {
      const pct = Math.round(Math.min(1, Math.max(0, c.score)) * 100);
      const bPct = Math.round(Math.min(1, Math.max(0, c.bm25_score)) * 100);
      const vPct = Math.round(Math.min(1, Math.max(0, c.vector_score)) * 100);
      return `
        <div class="cite-card">
          <div class="cite-top">
            <span class="cite-name">[${c.ref_id}] ${esc(c.source)} · p.${c.page}</span>
            <span class="cite-score">${pct}% match</span>
          </div>
          <div class="cite-snippet">${esc(c.snippet)}</div>
          <div class="bar-row">
            <div>
              <div class="bar-label"><span>BM25</span><span>${bPct}%</span></div>
              <div class="bar-track"><div class="bar-fill-bm25" style="width:${bPct}%"></div></div>
            </div>
            <div>
              <div class="bar-label"><span>Vector</span><span>${vPct}%</span></div>
              <div class="bar-track"><div class="bar-fill-vec" style="width:${vPct}%"></div></div>
            </div>
          </div>
        </div>
      `;
    })
    .join('');
}

function renderMessages() {
  const welcome = $('#welcome-state');
  const list = $('#messages-list');
  const hasMsgs = state.messages.length > 0;
  welcome.style.display = hasMsgs ? 'none' : 'block';
  $('#btn-export').disabled = !hasMsgs;

  list.innerHTML = state.messages
    .map((m, idx) => {
      if (m.role === 'user') {
        return `<div class="msg-row user"><div class="msg-bubble-user">${esc(m.content)}</div></div>`;
      }
      if (m.loading) {
        return `
          <div class="msg-row">
            <div class="msg-assistant">
              <div class="msg-assistant-head">
                <div class="assistant-identity">
                  <div class="assistant-avatar">M+</div>
                  <span>MedRAG AI</span>
                </div>
              </div>
              <div class="typing-dots"><span></span><span></span><span></span></div>
            </div>
          </div>
        `;
      }
      const confPct = Math.round((m.confidence || 0) * 100);
      const citations = m.citations || [];
      const srcBtn = citations.length
        ? `<button class="sources-toggle" data-toggle="${idx}">📎 ${citations.length} Verified Source${citations.length === 1 ? '' : 's'}</button>
           <div class="sources-grid ${m.expanded ? '' : 'hidden'}" id="src-grid-${idx}">${buildCitationCards(citations)}</div>`
        : '';
      return `
        <div class="msg-row">
          <div class="msg-assistant">
            <div class="msg-assistant-head">
              <div class="assistant-identity">
                <div class="assistant-avatar">M+</div>
                <span>MedRAG AI</span>
              </div>
              <div class="telemetry-pills">
                <span class="t-pill good" title="Heuristic retrieval relevance score (not a probability of medical correctness)">Relevance ${confPct}%</span>
                <span class="t-pill" title="Total latency (retrieval + generation)">${esc(m.latency_ms)} ms</span>
                <span class="t-pill">${esc(m.model_name)}</span>
              </div>
            </div>
            <div class="msg-body">${renderMarkdown(m.content)}</div>
            ${srcBtn}
          </div>
        </div>
      `;
    })
    .join('');

  list.querySelectorAll('.sources-toggle').forEach((btn) => {
    btn.addEventListener('click', () => {
      const i = Number(btn.dataset.toggle);
      state.messages[i].expanded = !state.messages[i].expanded;
      $(`#src-grid-${i}`).classList.toggle('hidden');
    });
  });

  const scroller = $('#chat-scroll');
  scroller.scrollTop = scroller.scrollHeight;
}

async function sendQuestion(question) {
  const q = question.trim();
  if (!q || state.busy) return;
  if (state.view !== 'chat') switchView('chat');

  state.busy = true;
  state.messages.push({ role: 'user', content: q });
  state.messages.push({ role: 'assistant', loading: true });
  renderMessages();

  try {
    const history = state.messages
      .filter((m) => !m.loading)
      .slice(-6)
      .map((m) => ({ role: m.role, content: m.content }));

    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        question: q,
        history,
        top_k: state.topK,
        retrieval_mode: state.retrievalMode,
        strict_mode: state.strictMode,
        groq_api_key: state.groqKey,
        model_name: state.modelName,
      }),
    });
    const data = await res.json();
    state.messages.pop();
    if (!res.ok) throw new Error(data.error || 'Request failed');

    state.messages.push({
      role: 'assistant',
      content: data.answer,
      citations: data.citations || [],
      confidence: data.confidence,
      latency_ms: data.latency_ms,
      model_name: data.model_name,
      expanded: true,
    });
  } catch (err) {
    state.messages.pop();
    state.messages.push({
      role: 'assistant',
      content: `Sorry, something went wrong: ${err.message}`,
      citations: [],
      confidence: 0,
      latency_ms: 0,
      model_name: 'Error',
    });
  } finally {
    state.busy = false;
    renderMessages();
  }
}

async function runLabSearch() {
  const q = $('#lab-input').value.trim();
  if (!q) return;
  const container = $('#lab-results');
  container.innerHTML = '<div style="color:#64748b;font-size:0.88rem;">Comparing rankings…</div>';
  try {
    const res = await fetch('/api/compare', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query: q, top_k: 4 }),
    });
    const data = await res.json();
    const cols = [
      { key: 'bm25', title: 'BM25 Lexical', barClass: 'bar-fill-bm25' },
      { key: 'semantic', title: `Vector (${data.dense_backend || 'TF-IDF'})`, barClass: 'bar-fill-vec' },
      { key: 'hybrid', title: 'Hybrid RRF Fusion', barClass: 'bar-fill-vec' },
    ];
    container.innerHTML = cols
      .map((col) => {
        const hits = data[col.key] || [];
        const body = hits.length
          ? hits
              .map((h) => {
                const pct = Math.round(h.score * 100);
                return `
                  <div class="lab-hit">
                    <div class="lab-hit-head">
                      <span>#${h.rank} ${esc(h.source)}</span>
                      <span style="color:#0f766e">${pct}%</span>
                    </div>
                    <div class="lab-hit-snippet">${esc(h.snippet)}</div>
                    <div class="bar-track"><div class="${col.barClass}" style="width:${pct}%"></div></div>
                  </div>
                `;
              })
              .join('')
          : '<div style="color:#94a3b8;font-size:0.8rem;">No matching chunks.</div>';
        return `<div class="lab-col"><h4><span>${esc(col.title)}</span></h4>${body}</div>`;
      })
      .join('');
  } catch {
    container.innerHTML = '<div style="color:#ef4444;">Failed to run comparison.</div>';
  }
}

async function loadLibrary() {
  const res = await fetch('/api/topics');
  const data = await res.json();
  const grid = $('#library-grid');
  grid.innerHTML = (data.documents || [])
    .map(
      (d) => `
      <div class="doc-card" data-doc="${esc(d.name)}">
        <span class="doc-type ${d.doc_type === 'pdf' ? 'pdf' : ''}">${esc(d.doc_type)}</span>
        <h4>${esc(d.title)}</h4>
        <p>${esc(d.preview)}</p>
        <div class="doc-meta">${d.pages} page${d.pages === 1 ? '' : 's'} · ${d.chunks} chunk${d.chunks === 1 ? '' : 's'}</div>
      </div>
    `
    )
    .join('');

  grid.querySelectorAll('.doc-card').forEach((card) => {
    card.addEventListener('click', () => {
      const doc = data.documents.find((x) => x.name === card.dataset.doc);
      if (!doc) return;
      $('#doc-modal-title').textContent = `${doc.title} (${doc.name})`;
      $('#doc-modal-content').textContent = doc.full_text;
      $('#doc-modal').hidden = false;
    });
  });
}

async function handleUpload(fileList) {
  if (!fileList || !fileList.length) return;
  const form = new FormData();
  for (const f of fileList) form.append('files', f);
  showToast(`Indexing ${fileList.length} PDF${fileList.length === 1 ? '' : 's'}…`);
  try {
    const res = await fetch('/api/upload', { method: 'POST', body: form });
    const data = await res.json();
    if (data.added && data.added.length) {
      showToast(`Added ${data.added.length} PDF(s) to knowledge base`);
      refreshStatus();
      if (state.view === 'library') loadLibrary();
    } else if (data.errors && data.errors.length) {
      showToast(data.errors[0]);
    }
  } catch {
    showToast('Upload failed — please try a text-based PDF');
  }
}

function exportChat() {
  const lines = ['# MedRAG AI — Consultation Export', ''];
  for (const m of state.messages) {
    if (m.loading) continue;
    lines.push(`## ${m.role === 'user' ? 'Question' : 'MedRAG AI'}`);
    lines.push(m.content, '');
  }
  const blob = new Blob([lines.join('\n')], { type: 'text/markdown' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'medrag_consultation.md';
  a.click();
  URL.revokeObjectURL(a.href);
}

// Wire events
$$('.nav-item').forEach((btn) => btn.addEventListener('click', () => switchView(btn.dataset.view)));
$$('.prompt-card').forEach((btn) => btn.addEventListener('click', () => sendQuestion(btn.dataset.prompt)));

$('#btn-new-chat').addEventListener('click', () => {
  state.messages = [];
  renderMessages();
  switchView('chat');
});
$('#btn-export').addEventListener('click', exportChat);

const chatInput = $('#chat-input');
chatInput.addEventListener('input', () => {
  chatInput.style.height = 'auto';
  chatInput.style.height = `${Math.min(140, chatInput.scrollHeight)}px`;
});
chatInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    $('#chat-form').requestSubmit();
  }
});
$('#chat-form').addEventListener('submit', (e) => {
  e.preventDefault();
  const q = chatInput.value;
  chatInput.value = '';
  chatInput.style.height = 'auto';
  sendQuestion(q);
});

$('#lab-form').addEventListener('submit', (e) => {
  e.preventDefault();
  runLabSearch();
});

const fileInput = $('#hidden-file-input');
$('#btn-upload-quick').addEventListener('click', () => fileInput.click());
$('#btn-attach-inline').addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', () => {
  handleUpload(fileInput.files);
  fileInput.value = '';
});

const dropzone = $('#dropzone');
dropzone.addEventListener('click', () => fileInput.click());
dropzone.addEventListener('dragover', (e) => {
  e.preventDefault();
  dropzone.classList.add('drag');
});
dropzone.addEventListener('dragleave', () => dropzone.classList.remove('drag'));
dropzone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropzone.classList.remove('drag');
  handleUpload(e.dataTransfer.files);
});

// Settings modal
$('#btn-open-settings').addEventListener('click', () => ($('#settings-modal').hidden = false));
$('#btn-close-settings').addEventListener('click', () => ($('#settings-modal').hidden = true));
$('#btn-close-doc').addEventListener('click', () => ($('#doc-modal').hidden = true));
$('#setting-topk').addEventListener('input', (e) => ($('#topk-val').textContent = e.target.value));
$$('#mode-selector button').forEach((btn) =>
  btn.addEventListener('click', () => {
    $$('#mode-selector button').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    state.retrievalMode = btn.dataset.mode;
  })
);
$('#btn-save-settings').addEventListener('click', () => {
  state.topK = Number($('#setting-topk').value);
  state.strictMode = $('#setting-strict').checked;
  state.groqKey = $('#setting-groq-key').value.trim();
  state.modelName = $('#setting-model').value;
  $('#settings-modal').hidden = true;
  refreshStatus();
  showToast('Engine settings saved');
});

$('#btn-copy-resume').addEventListener('click', () => {
  const txt = $$('#resume-bullets li')
    .map((li) => `- ${li.textContent.trim()}`)
    .join('\n');
  navigator.clipboard?.writeText(txt);
  showToast('Resume bullets copied!');
});

refreshStatus();
