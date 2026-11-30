// PortWatch Lab: the Stats view for one build (lab/#stats/<id>), drawn from GET /api/lab/stats/<id>.
// Plain numbers from testers' reports in the last 30 days, as they typed them; the trial score on the
// build's card is still the number to quote. The charts are inline SVG and CSS, with no chart library.
import { LADDER, LADDER_LABELS, PICTURE_STEPS, FEATURES } from './lab-engine.js';

const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const fmt = (v, digits = 1) => (v == null ? '–' : Number(v).toLocaleString(undefined, { maximumFractionDigits: digits }));
const pct = (n, d) => (d ? `${Math.round((n / d) * 100)}%` : '–');
const plural = (n, one, many = `${one}s`) => `${fmt(n, 0)} ${n === 1 ? one : many}`;
const short = (label) => String(label).replace(/\s*\(.*\)$/, '');
const dayLabel = (day) => new Date(`${day}T00:00:00Z`).toLocaleDateString(undefined, { day: 'numeric', month: 'short', timeZone: 'UTC' });
const hourLabel = (ms) => new Date(ms).toLocaleString(undefined, { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' });
const EVIDENCE = ['No evidence', 'Screenshot', 'Frame-time log', 'Checked by staff'];
const STEP_LABEL = Object.fromEntries(LADDER.map((k) => [k, short(LADDER_LABELS[k])]));
// Data attributes a mark carries for the tooltip: the value leads, the label follows.
const tipAttrs = (value, label) => `data-tv="${esc(value)}" data-tl="${esc(label)}"`;

// ---------- the dialog ----------

const dlg = document.createElement('dialog');
dlg.className = 'lab-stats';
dlg.setAttribute('aria-labelledby', 'ls-title');
dlg.innerHTML = `
  <header class="ls-head">
    <div><p class="ls-kicker">Stats · last 30 days · reports under the 4K rule</p><h2 id="ls-title">Stats</h2></div>
    <button type="button" class="ls-close" aria-label="Close">×</button>
  </header>
  <div class="ls-body" id="ls-body"></div>
  <div class="ls-tip" role="tooltip" hidden></div>`;
document.body.append(dlg);
const body = dlg.querySelector('#ls-body');
const tip = dlg.querySelector('.ls-tip');
let current = null; // { id, data, mode }
let onClosed = null;

dlg.querySelector('.ls-close').addEventListener('click', () => dlg.close());
dlg.addEventListener('click', (ev) => { if (ev.target === dlg) dlg.close(); });
dlg.addEventListener('close', () => { hideTip(); const cb = onClosed; current = null; onClosed = null; cb?.(); });

// Opens the stats for a build. `preferMode` is the build's published RT mode, shown first when it has reports.
export async function openStats(id, { preferMode, onClose } = {}) {
  if (current?.id === id && dlg.open) return;
  current = { id, data: null, mode: null };
  onClosed = onClose || null;
  dlg.querySelector('#ls-title').textContent = 'Stats';
  body.innerHTML = '<p class="muted">Loading…</p>';
  if (!dlg.open) dlg.showModal();
  try {
    const res = await fetch(`../api/lab/stats/${encodeURIComponent(id)}`, { credentials: 'same-origin' });
    const type = res.headers.get('content-type') || '';
    if (!type.includes('application/json')) throw new Error(res.status === 404 ? 'The Lab API isn\'t running here.' : `HTTP ${res.status}`);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    if (current?.id !== id) return;
    const { off, on } = data.modes;
    current.data = data;
    current.mode = preferMode && data.modes[preferMode]?.reports ? preferMode : on.reports > off.reports ? 'on' : 'off';
    dlg.querySelector('#ls-title').textContent = data.build.name;
    render();
  } catch (e) {
    if (current?.id !== id) return;
    body.innerHTML = `<p class="bad">Couldn't load the stats: ${esc(e.message)}</p><p><button type="button" class="btn" id="ls-retry">Try again</button></p>`;
    body.querySelector('#ls-retry').onclick = () => { current = null; openStats(id, { preferMode, onClose: onClosed }); };
  }
}
export const statsOpenFor = () => (dlg.open ? current?.id : null);

export const closeStats = () => { if (dlg.open) dlg.close(); };

// Charts are drawn at the width they have, so their text stays at its real size on a phone.
let lastWidth = 0;
new ResizeObserver(() => {
  const w = body.clientWidth;
  if (current?.data && Math.abs(w - lastWidth) > 24) { lastWidth = w; renderMode(); }
}).observe(body);

function render() {
  const d = current.data;
  const { off, on } = d.modes;
  const hours = (off.hours || 0) + (on.hours || 0);
  body.innerHTML = `
    <p class="small muted ls-intro">What testers reported, as they typed it, before the Lab's own checks. The trial score on the build's card is the number to quote. Flagged reports are left out. Updated every 5 minutes; last at ${esc(new Date(d.at).toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' }))}.</p>
    <div class="ls-tiles">
      <div class="ls-tile"><b>${fmt(d.totals.testers, 0)}</b><span>${d.totals.testers === 1 ? 'tester' : 'testers'}</span></div>
      <div class="ls-tile"><b>${fmt(d.totals.reports, 0)}</b><span>${d.totals.reports === 1 ? 'report' : 'reports'}: ${fmt(off.reports, 0)} RT off, ${fmt(on.reports, 0)} RT on</span></div>
      <div class="ls-tile"><b>${fmt(hours)}</b><span>hours played</span></div>
    </div>
    ${d.totals.reports ? `<div class="ls-filter" role="radiogroup" aria-label="Ray tracing">
      <span class="small muted">Ray tracing</span>
      ${['off', 'on'].map((m) => `<button type="button" role="radio" data-mode="${m}" aria-checked="${current.mode === m}">RT ${m} <small>${fmt(d.modes[m].reports, 0)}</small></button>`).join('')}
      <span class="small muted">The two modes are never mixed, as in the scores.</span>
    </div>
    <div id="ls-mode"></div>
    <section class="ls-section ls-recent">
      <h3>Latest reports <span class="muted small">both modes, no names</span></h3>
      ${recentTable(d.recent)}
    </section>` : '<p class="muted">No reports in the last 30 days yet. Be the first: <a href="#report/' + esc(d.build.id) + '">report a test</a>.</p>'}`;
  body.querySelectorAll('[data-mode]').forEach((b) => b.addEventListener('click', () => {
    current.mode = b.dataset.mode;
    body.querySelectorAll('[data-mode]').forEach((x) => x.setAttribute('aria-checked', String(x === b)));
    renderMode();
  }));
  lastWidth = body.clientWidth;
  renderMode();
}

function renderMode() {
  const box = body.querySelector('#ls-mode');
  if (!box || !current?.data) return;
  hideTip();
  const s = current.data.modes[current.mode];
  const name = `RT ${current.mode}`;
  if (!s.reports) { box.innerHTML = `<p class="muted ls-empty">No ${name} reports yet.</p>`; return; }
  box.innerHTML = `
    ${s.reports < 5 ? `<p class="notice small">Only ${plural(s.reports, 'report')} with ${name} so far: early numbers move a lot.</p>` : ''}
    <div class="ls-grid">
      ${section('How far it gets', `${plural(s.testers, 'tester')}, by the furthest step each reached`, ladderList(s))}
      ${section('Frame rate in the world', fpsCaption(s), s.fps.n ? '<div class="ls-chart" data-chart="hist"></div>' : empty('No frame rates yet: they come from reports that got into the world.'))}
      ${section('Median frame rate by graphics card', 'Up to 12 cards with the most reports', s.fps.byCard.length ? cardBars(s.fps.byCard) : empty('No frame rates yet.'))}
      ${section('Median frame rate by day', 'As builds update, by the day each report was sent', s.fps.daily.length ? '<div class="ls-chart" data-chart="daily"></div>' : empty('No frame rates yet.'))}
      ${section('Crashes', `Over ${plural(s.crashes.sessions, 'session')} and ${fmt(s.hours)} hours`, crashTiles(s.crashes))}
      ${section('Video memory and RAM', 'Used at 1440p upscaled to 4K, and how many ran out', memory(s))}
      ${section('Picture compared with the Series X', `${plural(s.picture.reduce((a, b) => a + b, 0), 'rating')}`, pictureList(s.picture))}
      ${section('What works', 'Each part of the picture, as testers rated it', features(s.features))}
      ${section('Evidence', 'What backs each report up', meterList(EVIDENCE.map((label, i) => ({ label, n: s.evidence[i] })), s.reports, 'reports'))}
      ${section('Versions tested', 'Commits or releases testers named', versions(s.versions))}
    </div>`;
  // The two SVG charts are drawn once their column exists, at its exact width.
  box.querySelectorAll('[data-chart]').forEach((el) => {
    const w = Math.max(240, Math.floor(el.clientWidth));
    el.innerHTML = el.dataset.chart === 'hist' ? histogram(s.fps, w) : dailyLine(s.fps.daily, w);
  });
  wireLine(box);
}

const section = (title, sub, inner) => `<section class="ls-section"><h3>${esc(title)}</h3>${sub ? `<p class="ls-sub">${sub}</p>` : ''}${inner}</section>`;
const empty = (text) => `<p class="muted small ls-empty">${esc(text)}</p>`;
const tableView = (head, rows) => `<details class="ls-table"><summary>Show as a table</summary><div class="ls-scroll"><table><thead><tr>${head.map((h, i) => `<th${i ? ' class="num"' : ''}>${esc(h)}</th>`).join('')}</tr></thead><tbody>${rows.map((r) => `<tr>${r.map((c, i) => `<td${i ? ' class="num"' : ''}>${esc(c)}</td>`).join('')}</tr>`).join('')}</tbody></table></div></details>`;

// ---------- meter lists: a name, a bar on a same-hue track, and the figure ----------

function meterList(rows, total, unit) {
  return `<div class="ls-meters">${rows.map((r) => `
    <div class="ls-meter" ${tipAttrs(`${fmt(r.n, 0)} ${unit} (${pct(r.n, total)})`, r.label)}>
      <span class="ls-name">${esc(r.label)}</span>
      <span class="ls-track"><i style="width:${total ? (r.n / total) * 100 : 0}%"></i></span>
      <span class="ls-val">${pct(r.n, total)} <small>${fmt(r.n, 0)}</small></span>
    </div>`).join('')}</div>`;
}

function ladderList(s) {
  const total = s.ladder.reduce((a, b) => a + b, 0);
  const rows = LADDER.slice(1).map((k, i) => {
    const step = i + 1;
    const atLeast = s.ladder.slice(step).reduce((a, b) => a + b, 0);
    return { label: STEP_LABEL[k], n: atLeast, stopped: s.ladder[step] };
  });
  return `<div class="ls-meters">${rows.map((r) => `
    <div class="ls-meter" ${tipAttrs(`${fmt(r.n, 0)} of ${plural(total, 'tester')} got this far`, `${r.label}: ${fmt(r.stopped, 0)} stopped here`)}>
      <span class="ls-name">${esc(r.label)}</span>
      <span class="ls-track"><i style="width:${total ? (r.n / total) * 100 : 0}%"></i></span>
      <span class="ls-val">${pct(r.n, total)} <small>${fmt(r.n, 0)}</small></span>
    </div>`).join('')}</div>
    ${s.ladder[0] ? `<p class="ls-note">${plural(s.ladder[0], 'tester')} couldn't start it at all.</p>` : ''}`;
}

function pictureList(counts) {
  const total = counts.reduce((a, b) => a + b, 0);
  if (!total) return empty('No ratings yet: they come from reports that got into the world.');
  return meterList(PICTURE_STEPS.map((p, i) => ({ label: p.label, n: counts[i] })).reverse(), total, 'ratings');
}

// ---------- bars: median fps per graphics card ----------

function cardBars(cards) {
  const rows = [...cards].sort((a, b) => b.median - a.median);
  const max = Math.max(...rows.map((r) => r.median), 1);
  return `<div class="ls-meters ls-bars">${rows.map((r) => `
    <div class="ls-meter" ${tipAttrs(`${fmt(r.median)} fps`, `${r.card}, median of ${plural(r.n, 'report')}`)}>
      <span class="ls-name">${esc(r.card)}</span>
      <span class="ls-track"><i style="width:${(r.median / max) * 100}%"></i></span>
      <span class="ls-val">${fmt(r.median)} <small>${fmt(r.n, 0)}</small></span>
    </div>`).join('')}</div>
    <p class="ls-note">Figures: median fps, then the number of reports. Not adjusted for the rest of each PC.</p>`;
}

// ---------- axis helpers ----------

// A clean top for an axis that starts at 0, with gridlines at 0, step and 2 × step.
function niceStep(max, counts = false) {
  const raw = Math.max(max, 1) / 2;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = (counts ? [1, 2, 5, 10] : [1, 2, 2.5, 5, 10]).map((m) => m * mag).find((v) => v >= raw);
  return counts && step < 1 ? 1 : step;
}
const colPath = (x, y, w, h, r = 4) => {
  r = Math.min(r, w / 2, h);
  return `M${x},${y + h}V${y + r}A${r},${r} 0 0 1 ${x + r},${y}H${x + w - r}A${r},${r} 0 0 1 ${x + w},${y + r}V${y + h}Z`;
};

// ---------- histogram: how many reports at each frame rate ----------

function fpsCaption(s) {
  if (!s.fps.n) return '';
  return `Median <b>${fmt(s.fps.median)} fps</b>, middle half ${fmt(s.fps.p25)}–${fmt(s.fps.p75)}${s.fps.low != null ? `, median low ${fmt(s.fps.low)}` : ''} · ${plural(s.fps.n, 'report')}`;
}

function histogram(f, width) {
  const { width: bw, counts } = f.hist;
  const W = width, H = 190, L = 30, R = 16, T = 22, B = 26;
  const pw = W - L - R, ph = H - T - B;
  const step = niceStep(Math.max(...counts), true);
  const top = step * 2;
  const band = pw / counts.length;
  const barW = Math.max(2, Math.min(24, band - 2));
  const y = (v) => T + ph - (v / top) * ph;
  const xOf = (fps) => L + (fps / (bw * counts.length)) * pw;
  const grid = [0, step, top].map((v) => `<line class="ls-gridline" x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}"/><text class="ls-tick" x="${L - 6}" y="${y(v) + 4}" text-anchor="end">${fmt(v)}</text>`).join('');
  const labelEvery = Math.ceil((counts.length + 1) / Math.max(2, Math.floor(pw / 46)));
  const xlabels = counts.map((_, i) => i).concat(counts.length).filter((i) => i % labelEvery === 0)
    .map((i) => `<text class="ls-tick" x="${L + i * band}" y="${H - 8}" text-anchor="middle">${i * bw}</text>`).join('');
  const cols = counts.map((n, i) => {
    const x = L + i * band + (band - barW) / 2;
    const h = (n / top) * ph;
    const range = `${i * bw}–${(i + 1) * bw} fps`;
    return `<g class="ls-hit" tabindex="0" ${tipAttrs(plural(n, 'report'), range)}><rect x="${L + i * band}" y="${T}" width="${band}" height="${ph}" fill="transparent"/>${h > 0 ? `<path class="ls-col" d="${colPath(x, T + ph - h, barW, h)}"/>` : ''}</g>`;
  }).join('');
  const mx = xOf(f.median);
  const median = `<line class="ls-mark" x1="${mx}" x2="${mx}" y1="${T - 4}" y2="${T + ph}"/><text class="ls-mark-label" x="${Math.min(Math.max(mx, L + 40), W - R - 40)}" y="${T - 8}" text-anchor="middle">median ${fmt(f.median)}</text>`;
  const svg = `<svg class="ls-svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-label="Frame rate distribution: median ${fmt(f.median)} fps from ${plural(f.n, 'report')}">
    ${grid}<line class="ls-base" x1="${L}" x2="${W - R}" y1="${T + ph}" y2="${T + ph}"/>${cols}${median}${xlabels}</svg>
    <p class="ls-axisnote">Average fps per report, in steps of ${fmt(bw, 0)}. Bars: number of reports.</p>`;
  return svg + tableView(['Average fps', 'Reports'], counts.map((n, i) => [`${i * bw}–${(i + 1) * bw}`, fmt(n, 0)]));
}

// ---------- line: median fps by day ----------

function dailyLine(days, width) {
  const W = width, H = 190, L = 30, R = 54, T = 16, B = 26;
  const pw = W - L - R, ph = H - T - B;
  const t = days.map((d) => Date.parse(`${d.day}T00:00:00Z`));
  const t0 = Math.min(...t), t1 = Math.max(...t);
  const step = niceStep(Math.max(...days.map((d) => d.median)));
  const top = step * 2;
  const x = (i) => (t1 === t0 ? L + pw / 2 : L + ((t[i] - t0) / (t1 - t0)) * pw);
  const y = (v) => T + ph - (v / top) * ph;
  const grid = [0, step, top].map((v) => `<line class="ls-gridline" x1="${L}" x2="${L + pw}" y1="${y(v)}" y2="${y(v)}"/><text class="ls-tick" x="${L - 6}" y="${y(v) + 4}" text-anchor="end">${fmt(v)}</text>`).join('');
  const line = days.length > 1 ? `<path class="ls-line" d="${days.map((d, i) => `${i ? 'L' : 'M'}${x(i)},${y(d.median)}`).join('')}"/>` : '';
  const dots = days.map((d, i) => `<circle class="ls-dot" tabindex="0" cx="${x(i)}" cy="${y(d.median)}" r="4" data-i="${i}" ${tipAttrs(`${fmt(d.median)} fps`, `${dayLabel(d.day)}, median of ${plural(d.n, 'report')}`)}/>`).join('');
  const last = days[days.length - 1];
  const end = `<text class="ls-end" x="${x(days.length - 1) + 9}" y="${y(last.median) + 4}">${fmt(last.median)} fps</text>`;
  const xl = (days.length > 1 ? [0, days.length - 1] : [0]).map((i) => `<text class="ls-tick" x="${x(i)}" y="${H - 8}" text-anchor="${days.length > 1 ? (i ? 'end' : 'start') : 'middle'}">${esc(dayLabel(days[i].day))}</text>`).join('');
  const svg = `<svg class="ls-svg ls-linechart" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-label="Median frame rate by day, latest ${fmt(last.median)} fps"
      data-xs="${days.map((_, i) => x(i).toFixed(1)).join(',')}" data-top="${T}" data-bottom="${T + ph}">
    ${grid}<line class="ls-base" x1="${L}" x2="${L + pw}" y1="${T + ph}" y2="${T + ph}"/>
    <line class="ls-cross" x1="0" x2="0" y1="${T}" y2="${T + ph}" visibility="hidden"/>
    ${line}${dots}${end}${xl}
    <rect class="ls-overlay" x="${L - 10}" y="${T}" width="${pw + 20}" height="${ph}" fill="transparent"/></svg>`;
  return svg + (days.length === 1 ? '<p class="ls-note">One day of reports so far: the line starts once there are two.</p>' : '')
    + tableView(['Day', 'Median fps', 'Reports'], days.map((d) => [dayLabel(d.day), fmt(d.median), fmt(d.n, 0)]));
}

// The crosshair finds the day: a hairline snaps to the nearest one and the tooltip shows it.
function wireLine(box) {
  box.querySelectorAll('.ls-linechart').forEach((svg) => {
    const xs = svg.dataset.xs.split(',').map(Number);
    const cross = svg.querySelector('.ls-cross');
    const dots = [...svg.querySelectorAll('.ls-dot')];
    const overlay = svg.querySelector('.ls-overlay');
    overlay.addEventListener('pointermove', (ev) => {
      const r = svg.getBoundingClientRect();
      const px = ev.clientX - r.left;
      let best = 0;
      xs.forEach((v, i) => { if (Math.abs(v - px) < Math.abs(xs[best] - px)) best = i; });
      cross.setAttribute('x1', xs[best]); cross.setAttribute('x2', xs[best]); cross.setAttribute('visibility', 'visible');
      dots.forEach((d, i) => d.classList.toggle('is-on', i === best));
      showTip(dots[best], ev.clientX, ev.clientY);
    });
    overlay.addEventListener('pointerleave', () => { cross.setAttribute('visibility', 'hidden'); dots.forEach((d) => d.classList.remove('is-on')); hideTip(); });
  });
}

// ---------- crashes, memory, features, versions ----------

function crashTiles(c) {
  return `<div class="ls-minis">
    <div><b>${c.perHour == null ? '–' : fmt(c.perHour, 2)}</b><span>crashes an hour</span></div>
    <div><b>${pct(c.crashFree, c.sessions)}</b><span>of sessions had no crash</span></div>
    <div><b>${fmt(c.total, 0)}</b><span>crashes in all</span></div>
  </div>`;
}

function memory(s) {
  const v = s.vram, r = s.ram;
  if (!v.answered && !r.answered) return empty('No memory readings yet: they come from reports that got into the world.');
  const line = (m, what) => (m.answered ? `<p class="ls-memline"><b>${m.median != null ? `${fmt(m.median)} GB` : '–'}</b> ${what} used${m.n > 1 ? ` <span class="muted">(middle half ${fmt(m.p25)}–${fmt(m.p75)} GB)</span>` : ''}. Ran out: <b>${fmt(m.out, 0)}</b> of ${fmt(m.answered, 0)}.</p>` : '');
  const caps = v.byCap.length ? `<div class="ls-meters">${v.byCap.map((c) => `
    <div class="ls-meter" ${tipAttrs(`ran out on ${fmt(c.out, 0)} of ${fmt(c.reports, 0)}`, `${fmt(c.gb)} GB cards${c.median != null ? `, the rest used ${fmt(c.median)} GB` : ''}`)}>
      <span class="ls-name">${fmt(c.gb)} GB cards</span>
      <span class="ls-track"><i style="width:${(c.out / c.reports) * 100}%"></i></span>
      <span class="ls-val">${pct(c.out, c.reports)} <small>${fmt(c.out, 0)}/${fmt(c.reports, 0)}</small></span>
    </div>`).join('')}</div><p class="ls-note">Bars: the share of reports, by the card's video memory, that ran out.</p>` : '';
  return line(v, 'video memory') + caps + line(r, 'RAM');
}

function features(f) {
  const rows = FEATURES.map((ft) => ({ label: short(ft.label), c: f[ft.key] || [0, 0, 0] }));
  if (!rows.some((r) => r.c[0] + r.c[1] + r.c[2])) return empty('No ratings yet: they come from reports that got into the world.');
  const names = ['Yes', 'Partly', 'No'];
  const marks = ['✓', '∼', '✕']; // status colours never carry the meaning alone
  return `<p class="ls-legend">${names.map((n, i) => `<span><i class="ls-key ls-k${i}"></i>${marks[i]} ${n}</span>`).join('')}</p>
    <div class="ls-meters ls-feats">${rows.map((r) => {
      const t = r.c[0] + r.c[1] + r.c[2];
      const segs = t ? r.c.map((n, i) => (n ? `<i class="ls-k${i}" style="flex:${n}" ${tipAttrs(`${fmt(n, 0)} ${names[i].toLowerCase()} (${pct(n, t)})`, r.label)}></i>` : '')).join('') : '';
      return `<div class="ls-meter"><span class="ls-name">${esc(r.label)}</span><span class="ls-seg">${segs}</span><span class="ls-val">${t ? `${pct(r.c[0], t)} yes` : '<small>no answers</small>'}</span></div>`;
    }).join('')}</div>
    ${tableView(['Part', 'Yes', 'Partly', 'No'], rows.map((r) => [r.label, ...r.c.map((n) => fmt(n, 0))]))}`;
}

function versions(v) {
  if (!v.shown.length) return empty(v.other ? `${plural(v.other, 'report')} without a recognisable version.` : 'No versions named yet.');
  return `<div class="ls-scroll"><table><thead><tr><th>Version</th><th class="num">Reports</th><th class="num">Testers</th><th class="num">Last</th></tr></thead><tbody>
    ${v.shown.map((x) => `<tr><td><code>${esc(x.v)}</code></td><td class="num">${fmt(x.reports, 0)}</td><td class="num">${fmt(x.testers, 0)}</td><td class="num">${esc(new Date(x.last).toLocaleDateString(undefined, { day: 'numeric', month: 'short' }))}</td></tr>`).join('')}
  </tbody></table></div>${v.other ? `<p class="ls-note">Plus ${plural(v.other, 'report')} with no version, or one only a single tester typed.</p>` : ''}`;
}

function recentTable(rows) {
  if (!rows.length) return empty('None yet.');
  return `<div class="ls-scroll"><table><thead><tr><th>When</th><th>Graphics card</th><th>Processor</th><th class="num">Avg fps</th><th class="num" title="1% low from a frame-time log, or the lowest fps the tester saw">Low fps</th><th>RT</th><th>Got to</th></tr></thead><tbody>
    ${rows.map((r) => `<tr><td>${esc(hourLabel(r.at))}</td><td>${esc(r.gpu || '–')}</td><td>${esc(r.cpu || '–')}</td><td class="num">${fmt(r.fps)}</td><td class="num">${fmt(r.low)}</td><td>${r.rt === 'on' ? 'On' : 'Off'}</td><td>${esc(STEP_LABEL[r.reached] || r.reached)}</td></tr>`).join('')}
  </tbody></table></div><p class="ls-note">Times are rounded down to the hour. Low fps is the 1% low from a frame-time log, or the lowest fps the tester saw.</p>`;
}

// ---------- the tooltip: one for the whole view, on hover and on keyboard focus ----------

function showTip(el, cx, cy) {
  const v = el?.dataset.tv;
  if (!v) return hideTip();
  const b = document.createElement('b'); b.textContent = v;
  const s = document.createElement('span'); s.textContent = el.dataset.tl || '';
  tip.replaceChildren(b, s);
  tip.hidden = false;
  if (cx == null) { const r = el.getBoundingClientRect(); cx = r.left + r.width / 2; cy = r.top; }
  const tw = tip.offsetWidth, th = tip.offsetHeight;
  tip.style.left = `${Math.max(8, Math.min(window.innerWidth - tw - 8, cx - tw / 2))}px`;
  tip.style.top = `${cy - th - 12 < 8 ? cy + 16 : cy - th - 12}px`;
}
function hideTip() { tip.hidden = true; }
dlg.addEventListener('pointermove', (ev) => {
  if (ev.target.closest('.ls-overlay')) return;
  const el = ev.target.closest('[data-tv]');
  if (el) showTip(el, ev.clientX, ev.clientY); else hideTip();
});
dlg.addEventListener('pointerleave', hideTip);
dlg.addEventListener('focusin', (ev) => { const el = ev.target.closest('[data-tv]'); if (el) showTip(el); else hideTip(); });
dlg.addEventListener('scroll', hideTip, true);
