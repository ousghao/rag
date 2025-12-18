const API_BASE = 'http://localhost:8000';

const btnHealth = document.getElementById('btn-health');
const btnLoad = document.getElementById('btn-load');
const btnAsk = document.getElementById('btn-ask');
const btnDebug = document.getElementById('btn-debug');
const btnRunDebug = document.getElementById('btn-run-debug');
const debugQuestionEl = document.getElementById('debug-question');
const debugResultsEl = document.getElementById('debug-results');
const statusEl = document.getElementById('status');
const answerEl = document.getElementById('answer');
const sourcesEl = document.getElementById('sources');
const showSourcesChk = document.getElementById('show-sources');

async function checkHealth(){
  try{
    const r = await fetch(`${API_BASE}/health`);
    const j = await r.json();
    statusEl.textContent = JSON.stringify(j);
    return j;
  }catch(e){
    statusEl.textContent = 'Server not reachable: ' + e;
    return null;
  }
}

btnHealth.addEventListener('click', ()=> checkHealth());

btnLoad.addEventListener('click', async ()=>{
  btnLoad.disabled = true;
  btnLoad.textContent = 'Loading model...';
  try{
    const r = await fetch(`${API_BASE}/load_model`, { method: 'POST' });
    const j = await r.json();
    statusEl.textContent = 'Model load: ' + JSON.stringify(j);
  }catch(e){
    statusEl.textContent = 'Load model failed: ' + e;
  }finally{
    btnLoad.disabled = false;
    btnLoad.textContent = 'Load Model';
  }
});

btnAsk.addEventListener('click', async ()=>{
  const q = document.getElementById('question').value.trim();
  if(!q){ alert('Type a question first'); return }
  btnAsk.disabled = true;
  answerEl.textContent = 'Thinking...';
  sourcesEl.innerHTML = '';
  try{
    const r = await fetch(`${API_BASE}/qa`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question: q })
    });
    if(!r.ok){
      const txt = await r.text();
      answerEl.textContent = 'Error: ' + r.status + ' ' + txt;
      return;
    }
    const j = await r.json();
    // display answer: if it's not a string, pretty-print it
    const ans = j.answer;
    if (typeof ans === 'string') {
      answerEl.textContent = ans;
    } else if (ans === null || ans === undefined) {
      answerEl.textContent = '(no answer)';
    } else {
      try {
        answerEl.textContent = JSON.stringify(ans, null, 2);
      } catch (e) {
        answerEl.textContent = String(ans);
      }
    }
    if(showSourcesChk.checked && j.sources && j.sources.length){
      document.getElementById('sources-title').style.display = 'block';
      j.sources.forEach((s, i)=>{
        const d = document.createElement('div');
        d.className = 'source';
        const meta = JSON.stringify(s.metadata || {});
        d.innerHTML = `<strong>Source ${i+1}</strong> ${meta}<pre>${escapeHtml(s.text)}</pre>`;
        sourcesEl.appendChild(d);
      });
    } else {
      document.getElementById('sources-title').style.display = 'none';
    }
  }catch(e){
    answerEl.textContent = 'Request failed: ' + e;
  }finally{
    btnAsk.disabled = false;
  }
});

btnDebug.addEventListener('click', async ()=>{
  // populate debug-question with the current question for convenience
  const q = document.getElementById('question').value.trim();
  debugQuestionEl.value = q;
  debugQuestionEl.focus();
});

btnRunDebug.addEventListener('click', async ()=>{
  const q = debugQuestionEl.value.trim();
  if(!q){ alert('Type a question for retriever'); return }
  debugResultsEl.innerHTML = 'Loading...';
  try{
    const url = `${API_BASE}/debug_retriever?question=` + encodeURIComponent(q);
    const r = await fetch(url);
    if(!r.ok){ debugResultsEl.textContent = 'Error: ' + r.status; return }
    const j = await r.json();
    debugResultsEl.innerHTML = `<div><strong>Found ${j.count} results</strong></div>`;
    j.results.forEach((s, i)=>{
      const d = document.createElement('div');
      d.className = 'source';
      const meta = JSON.stringify(s.metadata || {});
      d.innerHTML = `<strong>Chunk ${i+1}</strong> ${meta}<pre>${escapeHtml(s.text)}</pre>`;
      debugResultsEl.appendChild(d);
    });
  }catch(e){
    debugResultsEl.textContent = 'Request failed: ' + e;
  }
});

function escapeHtml(unsafe) {
  return unsafe
       .replaceAll('&', '&amp;')
       .replaceAll('<', '&lt;')
       .replaceAll('>', '&gt;');
}

// initial health check
checkHealth();
