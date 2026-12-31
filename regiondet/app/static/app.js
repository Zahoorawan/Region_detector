'use strict';
{
const $ = (s, el = document) => el.querySelector(s), $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const pct = x => x > 0 && x < .001 ? '<0.1%' : x > .999 && x < 1 ? '>99.9%' : (x * 100).toFixed(x > 0 && x < .1 ? 1 : 0) + '%';
const png = b => 'data:image/png;base64,' + b;
const BLUE = '#1f5fe0', ORANGE = '#e0590f', CROPS = ['Top left', 'Top right', 'Bottom left', 'Bottom right', 'Centre'];
const state = {ai: {kind: 'photo', run: 0}, edit: {kind: 'photo', run: 0}};
const report = $('#report');
let shown = null;

/* ---- uploading ---- */
function showCard(id, mode) {
  const t = $('#' + id);
  $('.drop', t).hidden = mode !== 'empty'; $('.done', t).hidden = mode === 'empty';
  $('.scan', t).hidden = mode !== 'busy'; $('.see', t).hidden = mode !== 'done'; $('.again', t).hidden = mode !== 'done';
}
function fail(id, msg) { const e = $('.err', $('#' + id)); e.textContent = msg || ''; e.hidden = !msg; }
function setKind(kind) { state.edit.kind = kind; for (const b of $$('#edit .seg button')) b.setAttribute('aria-pressed', b.dataset.v === kind); }
function reset(id) {
  const s = state[id]; s.run++; s.file = s.result = null; $('.file', $('#' + id)).value = '';
  showCard(id, 'empty'); fail(id);
  if (shown === id) { shown = null; report.hidden = true; $('#' + id).classList.remove('on'); }
}
async function post(path, id) {
  const body = new FormData();
  body.append('file', state[id].file); body.append('kind', state[id].kind); body.append('check', id);
  const res = await fetch(path, {method: 'POST', body});
  if (!res.ok) throw Object.assign(new Error('refused'), {status: res.status});
  return res.json();
}
async function check(id, file) {
  if (!file) return;
  reset(id);
  if (file.type && !file.type.startsWith('image/')) return fail(id, 'That file is not a picture. Choose a JPG, PNG or WebP.');
  if (file.size > 15 * 1024 * 1024) return fail(id, 'That picture is larger than 15 MB. Choose a smaller one.');
  const s = state[id], t = $('#' + id), me = s.run;
  s.file = file; if (s.url) URL.revokeObjectURL(s.url); s.url = URL.createObjectURL(file);
  $('.thumb img', t).src = s.url;
  $('.sum strong', t).textContent = 'Checking the photo'; $('.sum span', t).textContent = 'This usually takes a few seconds.';
  showCard(id, 'busy');
  try {
    const r = await post('/predict', id);
    if (me !== s.run) return;
    s.result = r; s.stress = null;
    const p = id === 'ai' ? r.ai_probability : r.edited_probability;
    $('.sum strong', t).textContent = r.headline;
    $('.sum span', t).textContent = p === null ? 'No score' : `${pct(p)} chance it was ${id === 'ai' ? 'made by AI' : 'edited'}`;
    showCard(id, 'done'); open(id);
  } catch (e) {
    if (me !== s.run) return;
    reset(id);
    fail(id, e.status === 400 ? 'This picture could not be read. Try saving it as JPG or PNG.'
      : e.status === 413 ? 'That picture is larger than 15 MB. Choose a smaller one.'
      : e.status ? 'The check failed. Try again, or restart the app.'
      : 'The detector is not answering. Check that the app is still running, then try again.');
  }
}

/* ---- charts (inline SVG, values always written next to the marks) ---- */
const CW = () => innerWidth < 620 ? 350 : 560;      // narrower drawing on phones keeps the text readable
const hbars = (rows, colour) => {              // rows: [name, 0..1 or null]
  const H = 38, L = 142, R = 56, W = CW(), w = W - L - R, h = rows.length * H;
  return `<svg class="chart" viewBox="0 0 ${W} ${h + 26}" role="img" aria-label="${esc(rows.map(r => r[0] + ' ' + (r[1] === null ? 'no score' : pct(r[1]))).join(', '))}">
    ${[0, .5, 1].map(v => `<line x1="${L + v * w}" x2="${L + v * w}" y1="0" y2="${h}" stroke="${v === .5 ? '#7c889d' : '#dbe2ec'}" ${v === .5 ? 'stroke-dasharray="4 4"' : ''}/><text x="${L + v * w}" y="${h + 19}" text-anchor="middle">${v * 100}%</text>`).join('')}
    ${rows.map(([n, v], i) => `<text x="${L - 12}" y="${i * H + 24}" text-anchor="end">${esc(n)}</text>${v === null ? '' : `<path d="${bar(L, i * H + 10, Math.max(3, v * w), 18)}" fill="${colour}"/>`}<text class="v" x="${v === null ? L + 8 : L + Math.max(3, v * w) + 8}" y="${i * H + 24}" ${v > .42 && v < .5 ? 'style="paint-order:stroke;stroke:#fff;stroke-width:5px"' : ''}>${v === null ? 'no score' : pct(v)}</text><rect class="hit" x="0" y="${i * H}" width="${W}" height="${H}" data-tip="${esc(n)}: ${v === null ? 'no score' : pct(v)}"/>`).join('')}</svg>`;
};
const bar = (x, y, w, h) => { const r = Math.min(4, w); return `M${x} ${y}h${w - r}a${r} ${r} 0 0 1 ${r} ${r}v${h - 2 * r}a${r} ${r} 0 0 1 ${-r} ${r}h${r - w}z`; };

function curveChart(v, ref) {
  const W = CW(), H = 250, L = 40, B = 34, T = 8, all = [...v, ...(ref ? [...ref.p5, ...ref.p95] : [])];
  const lo = Math.floor(Math.min(...all)), hi = Math.ceil(Math.max(...all, 0)), n = v.length;
  const x = i => L + i / (n - 1) * (W - L - 8), y = a => T + (hi - a) / (hi - lo || 1) * (H - B - T);
  const line = a => a.map((q, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)} ${y(q).toFixed(1)}`).join('');
  const band = ref ? line(ref.p95) + ref.p5.map((_, i) => { const j = n - 1 - i; return `L${x(j).toFixed(1)} ${y(ref.p5[j]).toFixed(1)}`; }).join('') + 'Z' : '';
  const ticks = []; for (let t = hi; t >= lo; t -= Math.max(1, Math.round((hi - lo) / 5))) ticks.push(t);
  return `<svg class="chart curve" viewBox="0 0 ${W} ${H}" role="img" aria-label="Detail strength from large shapes to fine detail">
    ${ticks.map(t => `<line x1="${L}" x2="${W - 8}" y1="${y(t)}" y2="${y(t)}" stroke="#e4e9f1"/><text x="${L - 8}" y="${y(t) + 4}" text-anchor="end">${t}</text>`).join('')}
    ${ref ? `<path d="${band}" fill="#c3d2ea" opacity=".6"/><path d="${line(ref.p50)}" fill="none" stroke="#7c889d" stroke-width="2" stroke-dasharray="5 4"/>` : ''}
    <path d="${line(v)}" fill="none" stroke="${BLUE}" stroke-width="2.5" stroke-linejoin="round"/>
    <line class="cross" y1="${T}" y2="${H - B}" stroke="#121a2b" stroke-width="1" visibility="hidden"/>
    <text x="${L}" y="${H - 10}">Large shapes</text><text x="${W - 8}" y="${H - 10}" text-anchor="end">Finest detail</text>
    <rect class="hit" style="fill:transparent" x="${L}" y="0" width="${W - L - 8}" height="${H - B}"/></svg>`;
}
function areaBars(areas) {
  const names = {grain: 'Grain', sharpness: 'Sharp detail', compression: 'Compression error'};
  return areas.map((a, i) => a && `<div style="margin-top:${i ? 18 : 0}px"><b>Area ${i + 1}</b><svg class="chart" viewBox="0 0 ${CW()} 168" role="img" aria-label="Area ${i + 1} compared with the part around it">${Object.keys(names).map((k, j) => {
    const {area, around} = a[k], m = Math.max(area, around, .01), y = j * 56;
    const one = (v, dy, c, n) => `<path d="${bar(142, y + dy, Math.max(3, v / m * (CW() - 210)), 15)}" fill="${c}"/><text class="v" x="${142 + Math.max(3, v / m * (CW() - 210)) + 8}" y="${y + dy + 12}">${v.toFixed(1)}</text>`;
    return `<text x="130" y="${y + 30}" text-anchor="end">${names[k]}</text>${one(area, 9, ORANGE)}${one(around, 26, BLUE)}<rect class="hit" x="0" y="${y}" width="${CW()}" height="50" data-tip="${names[k]}: ${area.toFixed(2)} in area ${i + 1}, ${around.toFixed(2)} around it"/>`;
  }).join('')}</svg></div>`).filter(Boolean).join('');
}
function ranges(ms) {
  return `<div class="range">${ms.map(m => {
    if (m.low === undefined) return `<div class="r"><span>${esc(m.name)}</span><span></span><em>${m.value.toFixed(2)}</em><small>${esc(m.note)}</small></div>`;
    const pad = (m.high - m.low) * .35 || .1, lo = Math.min(m.low - pad, m.value), hi = Math.max(m.high + pad, m.value), at = v => (v - lo) / (hi - lo) * 100;
    return `<div class="r" data-tip="${esc(m.name)}: ${m.value.toFixed(2)}. Usual range ${m.low.toFixed(2)} to ${m.high.toFixed(2)}"><span>${esc(m.name)}</span><div class="rail"><b style="left:${at(m.low)}%;width:${at(m.high) - at(m.low)}%"></b><i style="left:clamp(7px,${at(m.value)}%,calc(100% - 7px))"></i></div><em class="${m.usual ? '' : 'odd'}">${m.usual ? 'Usual' : m.value > m.high ? 'Unusually high' : 'Unusually low'}</em><small>${esc(m.note)}</small></div>`;
  }).join('')}</div>`;
}
function gauge(p, colour) {
  const len = Math.PI * 84;
  return `<svg class="gauge" viewBox="0 0 220 128" role="img" aria-label="${p === null ? 'No score' : 'Score ' + pct(p)}"><path d="M26 110a84 84 0 0 1 168 0" fill="none" stroke="#e3e9f2" stroke-width="18" stroke-linecap="round"/>
    ${p ? `<path d="M26 110a84 84 0 0 1 168 0" fill="none" stroke="${colour}" stroke-width="18" stroke-linecap="round" stroke-dasharray="${Math.max(.1, p * len)} 999"/>` : ''}
    <path d="M110 12v28" stroke="#121a2b" stroke-width="2"/><text x="110" y="100" style="font:600 42px 'Segoe UI Variable Display','Segoe UI',sans-serif">${p === null ? 'None' : esc(pct(p))}</text><text x="110" y="122" style="font:13px 'Segoe UI',sans-serif;fill:#55617a">line marks 50%</text></svg>`;
}

/* ---- the report ---- */
const panel = (title, sub, body, decides, cls = '') => `<div class="panel ${cls}">${decides === null ? '' : `<span class="tag ${decides ? 'key1' : ''}">${decides ? 'Decides the result' : 'Background'}</span>`}<h3>${title}</h3><p class="sub">${sub}</p>${body}</div>`;
function fileTable(f) {
  const size = f.bytes > 1e6 ? (f.bytes / 1e6).toFixed(1) + ' MB' : Math.ceil(f.bytes / 1e3) + ' KB';
  const rows = [['AI label', f.ai_label ? 'Found' + (f.ai_tool ? ', names ' + f.ai_tool : '') : 'None'], ['Content Credentials', f.content_credentials ? 'Present (signature not checked)' : 'None'],
    ['Camera', f.camera || 'Not recorded'], ['Date taken', f.taken || 'Not recorded'], ['Software', f.software || 'Not recorded'],
    ['Location', f.has_location ? 'Stored in the file. Remove it before sharing.' : 'None'],
    ['File', `${f.format || 'Unknown'}, ${f.width} x ${f.height}, ${size}`], ...(f.jpeg_quality ? [['JPEG quality', 'About ' + f.jpeg_quality + ' of 100']] : [])];
  return `<table>${rows.map(r => `<tr><th scope="row">${r[0]}</th><td>${esc(r[1])}</td></tr>`).join('')}</table>`;
}
const MARK = {bad: '!', warn: '?', ok: '✓', neutral: 'i'}, TONE = {bad: 'Warning', warn: 'Unsure', ok: 'Good sign', neutral: 'Note'};

function open(id, scroll = true) {
  const s = state[id], r = s.result, ev = r.evidence, ai = id === 'ai', p = ai ? r.ai_probability : r.edited_probability;
  shown = id; for (const k of ['ai', 'edit']) $('#' + k).classList.toggle('on', k === id);
  const tone = {clean: ai && p === null ? '' : 'ok', maybe_ai: 'warn'}[r.verdict] ?? 'bad';
  const other = ai ? 'edit' : 'ai';
  let html = `<h2>${ai ? 'AI check' : 'Edit check'}: the result and why</h2>
  <div class="panel top"><div class="left">
    <div class="bar" ${ai ? 'hidden' : ''}><div class="seg view" role="group" aria-label="View"><button type="button" data-v="heat" aria-pressed="true">Heatmap</button><button type="button" data-v="photo" aria-pressed="false">Original</button></div><label>Strength <input type="range" min="20" max="100" value="80"></label></div>
    <div class="stage"><figure class="pic"><img src="${s.url}" alt="Your photo">${ai ? '' : `<img class="heat" style="opacity:.8" src="${png(r.heat_layer_png_base64)}" alt="Heatmap of the areas that look edited">`}<div class="boxes"></div></figure></div>
    <div class="key" ${ai ? 'hidden' : ''}>Less likely edited <i></i> More likely</div></div>
  <div class="side">${gauge(p, ai ? BLUE : ORANGE)}<p style="text-align:center;margin-top:-12px;font-weight:600">Chance it was ${ai ? 'made by AI' : 'edited'}</p>
    <div class="verdict ${tone}"><h3>${esc(r.headline)}</h3><p>${esc(r.explanation)}</p></div>
    <div class="acts">${ai || s.kind !== 'idcard' ? `<button class="btn main other" type="button">${ai ? 'Now look for edits in it' : 'Now check it for AI'}</button>` : ''}<button class="btn save" type="button">Download report</button>${ai ? '' : '<button class="btn saveheat" type="button">Save heatmap</button>'}</div></div></div>
  <div class="grid">
  <div class="panel wide"><h3>Why this result</h3><ul class="why">${ev.reasons.map(x => `<li><i class="${x.tone}" role="img" aria-label="${TONE[x.tone]}">${MARK[x.tone]}</i><span>${esc(x.text)}</span></li>`).join('')}</ul></div>`;
  if (ai) {
    if (ev.crops) html += panel('Score for each part', 'The model looks at five overlapping parts. The final score is their average.', hbars(ev.crops.map((c, i) => [CROPS[i], c]), BLUE), true);
    html += panel('What the file says', 'Facts stored inside the file. They can be removed or faked. An AI label counts towards the result.', fileTable(ev.file), ev.file.ai_label);
    html += panel('Detail from coarse to fine', `How much detail the picture holds at each size (log scale). ${ev.reference_photos ? `The band covers 90% of ${ev.reference_photos} untouched photos.` : ''}`,
      `<div class="legend"><span><i style="background:${BLUE}"></i>This picture</span>${ev.reference_curve ? '<span><i style="background:#c3d2ea"></i>Usual range</span><span><i style="background:#7c889d;height:3px"></i>Typical photo</span>' : ''}</div>` + curveChart(ev.curve, ev.reference_curve), false);
    html += panel('Frequency pattern', 'The same detail as a picture. Evenly spaced bright dots away from the centre can be a trace of enlarging or AI generation.', `<img class="spec" src="${png(ev.spectrum_png_base64)}" alt="Frequency spectrum of the picture">`, false);
    html += panel('Compared with untouched photos', 'The dot is this picture and the blue-grey bar is the usual range. AI pictures often fall inside it too, so "usual" does not mean real.', ranges(ev.measures), false, 'wide');
  } else {
    const has = ev.areas.some(Boolean);
    if (has) html += panel('Flagged areas against what is around them', 'A pasted or redrawn part often has a different texture. Different content can cause this too. Values are average brightness steps.',
      `<div class="legend"><span><i style="background:${ORANGE}"></i>Flagged area</span><span><i style="background:${BLUE}"></i>Just around it</span></div>` + areaBars(ev.areas), false);
    html += panel('What the file says', 'Facts stored inside the file. They can be removed or faked. An AI label counts towards the result.', fileTable(ev.file), ev.file.ai_label, has ? '' : 'wide');
    html += panel('Grain and compression across the picture', 'Darker means more. Busy parts are naturally darker, so look for a patch whose shade does not fit what it shows.',
      `<div class="maps"><figure><img src="${png(ev.grain_png_base64)}" alt="Grain map"><figcaption><b>Grain.</b> Fine noise in each place.</figcaption></figure><figure><img src="${png(ev.compression_png_base64)}" alt="Compression error map"><figcaption><b>Compression error.</b> What changes when the picture is saved again.</figcaption></figure></div>`, false, 'wide');
  }
  html += panel('Does the answer hold up?', 'Repeats the check after changes that happen when a photo is shared. A score that jumps around is less trustworthy.', `<div class="stress"></div>`, false, 'wide') + '</div>';
  report.className = 'report ' + id; report.innerHTML = html; report.hidden = false;
  if (!ai) $('.boxes', report).innerHTML = r.regions.map((b, i) => `<div class="box${b.y < .07 ? ' low' : ''}" style="left:${b.x * 100}%;top:${b.y * 100}%;width:${b.width * 100}%;height:${b.height * 100}%"><i>${i + 1}</i></div>`).join('');
  drawStress(id);
  const on = (sel, f) => { const b = $(sel, report); if (b) b.onclick = f; };
  on('.other', () => { if (other === 'edit') setKind('photo'); check(other, s.file); $('#' + other).scrollIntoView({block: 'center'}); });
  on('.save', () => save(id)); on('.saveheat', () => download(png(r.heatmap_png_base64), name(s) + '_heatmap.png'));
  on('.view', e => { const v = e.target.dataset.v; if (!v) return; for (const b of $$('.view button', report)) b.setAttribute('aria-pressed', b.dataset.v === v); for (const x of ['.heat', '.boxes', '.key', '.bar label']) $(x, report).hidden = v !== 'heat'; });
  $('input[type=range]', report).oninput = e => { const h = $('.heat', report); if (h) h.style.opacity = e.target.value / 100; };
  if (scroll) report.scrollIntoView({block: 'start'});
}
function drawStress(id) {
  const s = state[id], el = $('.stress', report), p = id === 'ai' ? s.result.ai_probability : s.result.edited_probability;
  if (p === null) { el.textContent = 'Not available, because the check did not run.'; return; }
  if (s.stress) { el.innerHTML = `<div style="max-width:680px">${hbars([['As uploaded', p], ...s.stress.map(x => [x.name, x.score])], id === 'ai' ? BLUE : ORANGE)}</div>`; return; }
  el.innerHTML = `<button class="btn" type="button">Run the 4 extra checks</button>`;
  $('button', el).onclick = async e => {
    const run = s.run; e.target.disabled = true; e.target.textContent = 'Running. This can take about 20 seconds.';
    try { const r = await post('/stress', id); if (run !== s.run) return; s.stress = r.results; if (shown === id) drawStress(id); }
    catch { if (run === s.run && shown === id) { drawStress(id); $('.stress', report).insertAdjacentHTML('beforeend', '<p class="sub">The extra checks failed. Try again.</p>'); } }
  };
}

/* ---- saving ---- */
const name = s => (s.file.name || 'photo').replace(/\.[^.]+$/, '');
function download(url, file) { const a = document.createElement('a'); a.href = url; a.download = file; a.click(); }
function save(id) {      // one web page that opens anywhere and prints well
  const s = state[id], copy = report.cloneNode(true), img = $('.pic img', report), c = document.createElement('canvas');
  c.width = img.naturalWidth; c.height = img.naturalHeight; c.getContext('2d').drawImage(img, 0, 0);
  $('.pic img', copy).src = c.toDataURL('image/jpeg', .9);
  for (const x of $$('button,.bar', copy)) x.remove();
  if (!s.stress) $('.stress', copy).textContent = 'Not run.';
  const html = `<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Report: ${esc(s.file.name || 'photo')}</title><style>${$('style').textContent}</style><body><div class="wrap" style="padding-block:24px"><p>${esc(s.file.name || 'photo')}, checked ${esc(new Date().toLocaleString())}. Useful evidence, not proof.</p>${copy.outerHTML}</div></body></html>`;
  const url = URL.createObjectURL(new Blob([html], {type: 'text/html'}));
  download(url, name(s) + `_${id}_report.html`); setTimeout(() => URL.revokeObjectURL(url), 5000);
}

/* ---- events ---- */
for (const id of ['ai', 'edit']) {
  const t = $('#' + id);
  $('.file', t).onchange = e => check(id, e.target.files[0]);
  $('.again', t).onclick = () => { reset(id); $('.file', t).click(); };
  $('.see', t).onclick = () => open(id);
  $('.exs', t).onclick = async e => {
    const b = e.target.closest('button'); if (!b) return;
    if (id === 'edit') setKind(b.dataset.k);
    try { const blob = await (await fetch('/static/examples/' + b.dataset.f)).blob(); check(id, new File([blob], b.dataset.f, {type: blob.type})); }
    catch { fail(id, 'The example could not be loaded. Check that the app is still running.'); }
  };
  t.addEventListener('dragover', () => t.classList.add('over'));
  t.addEventListener('dragleave', e => { if (!t.contains(e.relatedTarget)) t.classList.remove('over'); });
  t.addEventListener('drop', e => { t.classList.remove('over'); check(id, e.dataTransfer.files[0]); });
}
$('#edit .seg').onclick = e => { const v = e.target.dataset.v; if (!v || v === state.edit.kind) return; setKind(v); if (state.edit.file) check('edit', state.edit.file); };
for (const n of ['dragover', 'drop']) addEventListener(n, e => e.preventDefault());

const tip = $('#tip');
addEventListener('pointermove', e => {
  const curve = e.target.closest?.('.curve .hit'), el = e.target.closest?.('[data-tip]');
  for (const c of $$('.cross')) c.setAttribute('visibility', 'hidden');
  if (curve) {
    const b = curve.getBoundingClientRect(), ev = state.ai.result.evidence, n = ev.curve.length;
    const i = Math.max(0, Math.min(n - 1, Math.round((e.clientX - b.left) / b.width * (n - 1)))), x = $('.cross', curve.parentNode), px = 40 + i / (n - 1) * (+x.parentNode.viewBox.baseVal.width - 48);
    x.setAttribute('x1', px); x.setAttribute('x2', px); x.setAttribute('visibility', 'visible');
    tip.textContent = `This picture ${ev.curve[i].toFixed(1)}` + (ev.reference_curve ? `, typical photo ${ev.reference_curve.p50[i].toFixed(1)}` : '');
  } else if (el) tip.textContent = el.dataset.tip;
  tip.hidden = !(curve || el);
  if (!tip.hidden) { tip.style.left = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8) + 'px'; tip.style.top = Math.min(e.clientY + 16, innerHeight - tip.offsetHeight - 8) + 'px'; }
});
}
