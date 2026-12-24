// DoorWatch - web page logic

const socket = io({ transports: ['websocket', 'polling'], reconnection: true });
const $ = (id) => document.getElementById(id);
let visits = [];

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text == null ? '' : String(text);
    return div.innerHTML;
}

function setPill(id, text, state) {
    const el = $(id);
    el.textContent = text;
    el.className = `pill ${state}`;
}

async function getJson(url, options) {
    const res = await fetch(url, options);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Request failed');
    return data;
}

// ---------------------------------------------------------------- status
async function loadStatus() {
    try {
        const s = await getJson('/api/status');
        setPill('st-camera', s.camera ? 'Camera ✓' : 'Camera ✗', s.camera ? 'on' : 'bad');
        setPill('st-watch', s.camera_trigger ? `Camera trigger on · ${s.watch.skipped_pct}% frames skipped by motion check` : 'Camera trigger off',
            s.camera_trigger ? 'on' : 'off');
        if (!s.camera_trigger) setPill('st-door', 'Door: camera trigger off', 'off');
        else if (s.at_door) setPill('st-door', `👤 At the door: ${s.at_door.result} (${s.at_door.seconds}s)`, 'warn');
        else setPill('st-door', 'Door clear', 'off');
        setPill('st-button', s.button === 'off' ? 'Button off' : `Button ${s.button}`, s.button === 'off' ? 'off' : 'on');
        setPill('st-pir', s.pir === 'off' ? 'PIR off' : `PIR ${s.pir}`, s.pir === 'off' ? 'off' : 'on');
        setPill('st-vlm', s.vlm ? (s.vlm_waiting ? `Vision model ✓ · describing (${s.vlm_waiting} waiting)` : 'Vision model ✓')
            : 'Vision model off', s.vlm ? 'on' : 'off');
        setPill('st-llm', s.llm ? 'Text model ✓' : 'Text model off', s.llm ? 'on' : 'off');
        setPill('st-alerts', s.alerts ? 'Phone alerts on' : 'Phone alerts off', s.alerts ? 'on' : 'off');
        $('st-models').textContent = `Models: ${s.person_model} · ${s.face_model} · dlib embeddings`
            + (s.vlm ? ' · SmolVLM' : '') + (s.llm ? ' · Qwen2.5' : '');
        const banner = $('package-banner');
        if (s.package) {
            banner.textContent = `📦 A package is waiting at the door (since ${s.package.since.slice(11, 16)}). DoorWatch is watching it.`;
            banner.classList.remove('hidden');
        } else {
            banner.classList.add('hidden');
        }
        renderPeople(s.people);
    } catch (e) {
        console.error('Status failed', e);
    }
}

function renderPeople(people) {
    const list = $('people-list');
    if (!people || people.length === 0) {
        list.innerHTML = '<span class="info-text">No known people yet. Add 3-5 photos per person.</span>';
        return;
    }
    list.innerHTML = people.map(p =>
        `<span class="person-tag">${escapeHtml(p.name)} <small>${p.photos} photo${p.photos === 1 ? '' : 's'}</small></span>`
    ).join('');
}

// --------------------------------------------------------------- visitors
function ordinal(n) {
    const s = ['th', 'st', 'nd', 'rd'], v = n % 100;
    return n + (s[(v - 20) % 10] || s[v] || s[0]);
}

function badges(v) {
    const b = [];
    if (v.rang) b.push('<span class="badge">🔔 rang</span>');
    if (v.delivery === 'yes') b.push('<span class="badge delivery">📦 delivery</span>');
    if (v.delivery === 'checking') b.push('<span class="badge muted">describing...</span>');
    if (v.visitor && v.status !== 'known') b.push(`<span class="badge memory">🔁 ${escapeHtml(v.visitor)} · ${ordinal(Math.max(v.seen, 1))} visit</span>`);
    if (v.loiter) b.push(`<span class="badge warn">⏱️ waited ${v.duration}s</span>`);
    return b.join('');
}

function visitorHtml(v, index) {
    const conf = v.known && v.confidence > 0 ? `<span class="visitor-confidence">${Math.round(v.confidence)}% match</span>` : '';
    const stay = v.duration && !v.loiter ? ` · stayed ${v.duration}s` : '';
    const timing = v.ms_person || v.ms_face
        ? ` · person ${v.ms_person} ms · face ${v.ms_face} ms · recognize ${v.ms_recognize} ms` : '';
    const vlm = v.ms_vlm ? ` · vision model ${(v.ms_vlm / 1000).toFixed(1)} s` : '';
    const pkg = v.package ? `<div class="visitor-desc">📦 Package ${escapeHtml(v.package)}</div>` : '';
    return `
        <div class="visitor-item ${v.status}" data-index="${index}">
            <img class="visitor-thumb" src="/captures/${encodeURIComponent(v.image)}" alt="" loading="lazy">
            <div class="visitor-info">
                <div class="visitor-name">${escapeHtml(v.result)} ${badges(v)}</div>
                ${v.description ? `<div class="visitor-desc">“${escapeHtml(v.description)}”</div>` : ''}
                ${pkg}
                <div class="visitor-time">${escapeHtml(v.time)}</div>
                <div class="visitor-meta">${escapeHtml(v.trigger)}${stay}${timing}${vlm}</div>
            </div>
            ${conf}
        </div>`;
}

function renderVisitors() {
    $('visitor-list').innerHTML = visits.length
        ? visits.map(visitorHtml).join('')
        : '<p class="empty-state">No visitors yet</p>';
}

async function loadVisitors() {
    try {
        visits = await getJson('/api/visitors');
        renderVisitors();
    } catch (e) {
        console.error('Loading visitors failed', e);
    }
}

function upsertVisit(v) {
    const i = visits.findIndex(x => x.id === v.id);
    if (i >= 0) visits[i] = v; else visits.unshift(v);
    renderVisitors();
    if (selected && selected.id === v.id) showSelected(v);
}

// --------------------------------------------------------- unknown visitors
async function loadUnknowns() {
    try {
        const list = await getJson('/api/unknowns');
        const el = $('unknown-list');
        if (!list.length) {
            el.innerHTML = '<p class="empty-state">No unknown visitors yet</p>';
            return;
        }
        el.innerHTML = list.map(u => `
            <div class="unknown-item">
                ${u.thumb ? `<img src="/unknown/${u.thumb.split('/').map(encodeURIComponent).join('/')}" alt="">` : ''}
                <div class="unknown-info">
                    <div class="visitor-name">${escapeHtml(u.id)} <small>${u.visits} visit${u.visits === 1 ? '' : 's'}</small></div>
                    <div class="visitor-time">first ${escapeHtml(u.first.slice(0, 16))} · last ${escapeHtml(u.last.slice(0, 16))}</div>
                    <form class="name-form" data-id="${escapeHtml(u.id)}">
                        <input type="text" maxlength="40" placeholder="Name this person">
                        <button class="btn btn-small" type="submit">Save</button>
                    </form>
                </div>
            </div>`).join('');
    } catch (e) {
        console.error('Unknowns failed', e);
    }
}

$('unknown-list').addEventListener('submit', async (e) => {
    e.preventDefault();
    const form = e.target;
    const name = form.querySelector('input').value.trim();
    if (!name) return;
    try {
        const data = await getJson('/api/name_unknown', {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ id: form.dataset.id, name })
        });
        renderPeople(data.people);
        loadUnknowns();
        loadVisitors();
    } catch (err) {
        alert(err.message);
    }
});

// ------------------------------------------------------- history questions
async function askHistory(question) {
    if (!question) return;
    const box = $('history-answer');
    box.classList.remove('hidden');
    box.innerHTML = `<div class="q">Q: ${escapeHtml(question)}</div><div class="a pending">Thinking... (10-60 s on the Pi)</div>`;
    $('history-btn').disabled = true;
    document.querySelectorAll('#history-chips .chip').forEach(c => { c.disabled = true; });
    try {
        const d = await getJson('/api/ask_history', {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ question })
        });
        const matches = (d.matches || []).map(v => `
            <div class="match" data-id="${escapeHtml(v.id)}">
                <img src="/captures/${encodeURIComponent(v.image)}" alt="">
                <span>${escapeHtml(v.time.slice(5, 16))} · ${escapeHtml(v.result)}${v.description ? ' · ' + escapeHtml(v.description) : ''}</span>
            </div>`).join('');
        box.innerHTML = `<div class="q">Q: ${escapeHtml(question)}</div>
            <div class="a">${escapeHtml(d.answer)}</div>
            <div class="t">${d.visits} visits ${escapeHtml(d.period)} · ${d.model === 'log' ? 'answered directly from the visit log' : d.model ? escapeHtml(d.model) + ' model · ' + d.seconds + ' s' : ''}</div>
            ${matches ? `<div class="matches"><div class="t">Related visits:</div>${matches}</div>` : ''}`;
    } catch (e) {
        box.querySelector('.a').className = 'a error';
        box.querySelector('.a').textContent = e.message;
    }
    $('history-btn').disabled = false;
    document.querySelectorAll('#history-chips .chip').forEach(c => { c.disabled = false; });
}

$('history-form').addEventListener('submit', (e) => {
    e.preventDefault();
    const q = $('history-input').value.trim();
    $('history-input').value = '';
    askHistory(q);
});
document.querySelectorAll('#history-chips .chip').forEach(c => c.addEventListener('click', () => askHistory(c.textContent)));
$('history-answer').addEventListener('click', (e) => {
    const m = e.target.closest('.match');
    if (!m) return;
    const v = visits.find(x => x.id === m.dataset.id);
    if (v) openViewer(v);
});

// ---------------------------------------------------------------- summary
async function loadSummary(ai = false) {
    const btn = ai ? $('btn-summary-ai') : $('btn-summary');
    btn.disabled = true;
    if (ai) { $('summary-ai').classList.remove('hidden'); $('summary-ai').textContent = 'Writing... (10-60 s on the Pi)'; }
    try {
        const s = await getJson('/api/summary' + (ai ? '?ai=1' : ''));
        $('summary-text').textContent = s.text;
        if (ai) $('summary-ai').textContent = s.ai_text ? `✨ ${s.ai_text}` : 'No language model running.';
    } catch (e) {
        $('summary-text').textContent = 'Could not load the summary';
    }
    btn.disabled = false;
}
$('btn-summary').addEventListener('click', () => loadSummary(false));
$('btn-summary-ai').addEventListener('click', () => loadSummary(true));

// ----------------------------------------------------- photo viewer + Q&A
let selected = null;
let asking = false;

function showSelected(v) {
    selected = v;
    $('viewer-img').src = `/captures/${encodeURIComponent(v.image)}`;
    const extra = [];
    if (v.visitor && v.status !== 'known') extra.push(`unknown visitor ${v.visitor}, ${ordinal(Math.max(v.seen, 1))} visit`);
    if (v.delivery === 'yes') extra.push('📦 delivery');
    if (v.package) extra.push(`package ${v.package}`);
    if (v.duration) extra.push(`at the door ${v.duration}s`);
    if (v.rang) extra.push('rang the bell');
    $('viewer-text').textContent = [v.result, v.time, v.trigger, ...extra].join(' · ');
    $('viewer-desc').textContent = v.description ? `“${v.description}”` : '';
}

function openViewer(v) {
    showSelected(v);
    $('ask-history').innerHTML = '';
    $('viewer').classList.remove('hidden');
    checkVlm();
}

$('visitor-list').addEventListener('click', (e) => {
    const item = e.target.closest('.visitor-item');
    if (item) openViewer(visits[Number(item.dataset.index)]);
});
$('viewer-close').addEventListener('click', () => $('viewer').classList.add('hidden'));
$('viewer').addEventListener('click', (e) => { if (e.target === $('viewer')) $('viewer').classList.add('hidden'); });

async function checkVlm() {
    try {
        const s = await getJson('/api/status');
        setPill('vlm-status', s.vlm ? 'Vision model ready' : 'Vision model off', s.vlm ? 'on' : 'bad');
    } catch (e) {
        setPill('vlm-status', 'Vision model off', 'bad');
    }
}

async function askPhoto(question) {
    if (!selected || asking || !question) return;
    const item = document.createElement('div');
    item.className = 'qa';
    item.innerHTML = `<div class="q">Q: ${escapeHtml(question)}</div><div class="a pending">Thinking... (10-60 s on the Pi)</div>`;
    $('ask-history').prepend(item);
    const answer = item.querySelector('.a');
    asking = true;
    $('ask-btn').disabled = true;
    try {
        const d = await getJson('/api/ask', {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ image: selected.image, question })
        });
        answer.className = 'a';
        answer.textContent = d.answer;
        item.insertAdjacentHTML('beforeend', `<div class="t">answered on the Pi in ${d.seconds} s</div>`);
    } catch (e) {
        answer.className = 'a error';
        answer.textContent = e.message;
    }
    asking = false;
    $('ask-btn').disabled = false;
}

$('ask-form').addEventListener('submit', (e) => {
    e.preventDefault();
    const q = $('ask-input').value.trim();
    $('ask-input').value = '';
    askPhoto(q);
});
document.querySelectorAll('#photo-chips .chip').forEach(c => c.addEventListener('click', () => askPhoto(c.textContent)));

// ------------------------------------------------------------- live events
function showOverlay(text, ms = 3000) {
    $('alert-text').textContent = text;
    const overlay = $('alert-overlay');
    overlay.classList.remove('hidden');
    clearTimeout(showOverlay.timer);
    showOverlay.timer = setTimeout(() => overlay.classList.add('hidden'), ms);
}

function beep() {
    try {
        const ctx = new (window.AudioContext || window.webkitAudioContext)();
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.connect(gain);
        gain.connect(ctx.destination);
        osc.frequency.value = 800;
        gain.gain.value = 0.3;
        osc.start();
        osc.stop(ctx.currentTime + 0.2);
    } catch (e) { /* audio not available */ }
}

socket.on('connect', () => { setPill('st-conn', 'Connected', 'on'); loadVisitors(); loadStatus(); loadUnknowns(); loadSummary(); });
socket.on('disconnect', () => setPill('st-conn', 'Disconnected', 'bad'));

socket.on('ring', (d) => {
    showOverlay(d.trigger === 'camera' ? '👀 Someone is at the door... checking'
        : '🔔 Doorbell! checking...', 6000);
    beep();
});
socket.on('visit', (v) => {
    const text = {
        known: `✅ ${v.result} is at the door`,
        unknown: v.seen > 1 ? `⚠️ Unknown visitor ${v.visitor} is back (${ordinal(v.seen)} visit)` : '⚠️ Unknown person at the door',
        person: '👤 Someone is at the door (face not visible)',
        nobody: '🔔 No one in view',
    }[v.status] || v.result;
    showOverlay(text, 4000);
    upsertVisit(v);
    if (v.visitor) loadUnknowns();
    loadSummary();
});
socket.on('visit_update', (v) => { upsertVisit(v); if (v.visitor) loadUnknowns(); });
socket.on('delivery', () => { showOverlay('📦 Looks like a delivery!', 4000); beep(); });
socket.on('loiter', (v) => { showOverlay(`⏱️ ${v.result} is waiting at the door`, 5000); beep(); });
socket.on('package', () => { loadStatus(); loadVisitors(); });
socket.on('summary', (s) => { $('summary-text').textContent = s.text; });
socket.on('refresh', () => { loadVisitors(); loadUnknowns(); loadStatus(); loadSummary(); });

// ------------------------------------------------------- buttons and forms
$('btn-trigger').addEventListener('click', async () => {
    const btn = $('btn-trigger');
    btn.disabled = true;
    try { await fetch('/api/trigger', { method: 'POST' }); } catch (e) { console.error(e); }
    setTimeout(() => { btn.disabled = false; }, 2000);
});

$('btn-rebuild').addEventListener('click', async () => {
    const btn = $('btn-rebuild');
    btn.disabled = true;
    btn.textContent = '⏳ Rebuilding...';
    try {
        const data = await getJson('/api/rebuild', { method: 'POST' });
        renderPeople(data.people);
        showMessage(`Rebuilt ${data.count} face encodings`, 'ok');
    } catch (e) {
        showMessage('Rebuild failed', 'error');
    }
    btn.disabled = false;
    btn.textContent = '🔄 Rebuild from data/known_faces';
});

function showMessage(text, kind) {
    const el = $('form-message');
    el.textContent = text;
    el.className = `form-message ${kind}`;
}

$('btn-camera').addEventListener('click', async () => {
    const name = $('person-name').value.trim();
    if (!name) return showMessage("Type the person's name first", 'error');
    const btn = $('btn-camera');
    btn.disabled = true;
    showMessage('Taking a photo...', 'ok');
    try {
        const data = await getJson('/api/add_from_camera', {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ name })
        });
        const p = data.people.find(x => x.name.toLowerCase() === name.toLowerCase());
        showMessage(`Added! ${p ? p.photos : ''} photo(s) of ${p ? p.name : name} so far`, 'ok');
        renderPeople(data.people);
    } catch (err) {
        showMessage(err.message, 'error');
    }
    btn.disabled = false;
});

$('add-face-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    const name = $('person-name').value.trim();
    const file = $('person-image').files[0];
    if (!name || !file) return showMessage('Type a name and choose a photo (or use Add from camera)', 'error');
    const form = new FormData();
    form.append('name', name);
    form.append('image', file);
    $('btn-add').disabled = true;
    showMessage('Checking the photo...', 'ok');
    try {
        const data = await getJson('/api/add_face', { method: 'POST', body: form });
        showMessage(`Added a photo of ${name}`, 'ok');
        $('person-image').value = '';
        renderPeople(data.people);
    } catch (err) {
        showMessage(err.message, 'error');
    }
    $('btn-add').disabled = false;
});

loadStatus();
setInterval(loadStatus, 3000);
