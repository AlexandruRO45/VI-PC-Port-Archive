// Private dashboard, Lab tab: PortWatch Lab testers, reports, open builds and warnings, from
// GET /api/lab/admin/stats with the Lab admin token. Separate from the Supabase sign-in on the Site tab,
// so it works when Supabase doesn't. Runs only on this PC (tools/serve.ps1, localhost:8080); the API
// answers browsers only from localhost:8080 and :8081.
const LAB_API = 'https://portwatch-vi.xyz/api/lab';
const REPO = '4lwayz/portwatch-vi';
const TOKEN_KEY = 'pw-lab-admin-token';
const HISTORY_KEY = 'pw-lab-score-history';
const JUMP = 10; // points between two scoring runs, as in scripts/lab-aggregate.mjs
const NEW_DAYS = 2;
const DAY = 864e5;

const $ = (s, r = document) => r.querySelector(s);
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const fmt = (n, d = 1) => (n == null ? '–' : Number(n).toLocaleString(undefined, { maximumFractionDigits: d }));
const ago = (ms) => {
  if (!ms) return '–';
  const s = (Date.now() - ms) / 1000;
  if (s < 60) return 'just now';
  if (s < 3600) return `${Math.round(s / 60)}m ago`;
  if (s < 86400) return `${Math.round(s / 3600)}h ago`;
  return `${Math.round(s / 86400)}d ago`;
};
const dayLabel = (ms) => new Date(ms).toLocaleDateString(undefined, { day: 'numeric', month: 'short', timeZone: 'UTC' });
const STEPS = { none: "Doesn't start", loads: 'Exe runs', boots: 'First frame', menu: 'Main menu', world: 'In the world', playable: 'Playable' };
const EVIDENCE = ['None', 'Screenshot', 'Log', 'Staff-checked'];
const tip = (value, label) => `data-tv="${esc(value)}" data-tl="${esc(label)}"`;

const panel = $('#panel-lab');
let data = null, loading = false, started = false, timer = null;
const token = () => { try { return localStorage.getItem(TOKEN_KEY) || ''; } catch { return ''; } };

// ---------- token ----------

function showToken() {
  const has = Boolean(token());
  $('#lab-token-state').textContent = has ? 'saved' : 'not set';
  $('#lab-token-box').open = !has;
  $('#lab-token-forget').hidden = !has;
  $('#lab-app').hidden = !has;
}
$('#lab-token-form').addEventListener('submit', (ev) => {
  ev.preventDefault();
  const v = $('#lab-token').value.trim();
  if (!v) return;
  localStorage.setItem(TOKEN_KEY, v);
  $('#lab-token').value = '';
  showToken();
  load();
});
$('#lab-token-forget').addEventListener('click', () => { localStorage.removeItem(TOKEN_KEY); data = null; showToken(); });
$('#lab-refresh').addEventListener('click', () => load());

// ---------- loading ----------

async function load() {
  if (!token() || loading) return;
  loading = true;
  $('#lab-app').classList.add('is-loading'); // the last render stays, dimmed, until the new one is ready
  $('#lab-status').textContent = 'Loading…';
  try {
    const res = await fetch(`${LAB_API}/admin/stats`, { headers: { Authorization: `Bearer ${token()}` }, cache: 'no-store' });
    const body = await res.json().catch(() => ({}));
    if (res.status === 401) { $('#lab-status').textContent = 'The Lab refused this token. Paste LAB_ADMIN_TOKEN again.'; $('#lab-token-box').open = true; return; }
    if (!res.ok) throw new Error(body.error ? `${body.error}${body.detail ? ` (${body.detail})` : ''}` : `HTTP ${res.status}`);
    data = body;
    render();
    $('#lab-status').textContent = `Updated ${new Date(data.at).toLocaleTimeString()}${data.community?.updated ? ` · last scoring run ${ago(Date.parse(data.community.updated))}` : ''}`;
    loadHistory(); // warnings from the score history come from GitHub, after the rest is on screen
  } catch (e) {
    $('#lab-status').textContent = `Couldn't reach the Lab API: ${e.message}`;
  } finally {
    loading = false;
    $('#lab-app').classList.remove('is-loading');
  }
}

// The tab loads when it's first shown, then every 5 minutes while it's open and the window is visible.
function onShown() {
  showToken();
  if (!started) { started = true; load(); }
  clearInterval(timer);
  timer = setInterval(() => { if (!document.hidden && !panel.hidden) load(); }, 5 * 60e3);
}
window.addEventListener('db-tab', (ev) => { if (ev.detail === 'lab') onShown(); else clearInterval(timer); });
if (!panel.hidden) onShown(); else showToken();

// ---------- rendering ----------

function render() {
  const d = data;
  const t = d.testers, r = d.reports;
  $('#lab-tiles').innerHTML = [
    ['Testers', t.total], ['Sent a report', t.reporters], ['PCs saved', t.rigs], ['Reports', r.total],
    ['Flagged reports', r.flagged, r.flagged > 0], ['Untrusted testers', t.untrusted, t.untrusted > 0],
  ].map(([label, v, alert]) => `<div class="db-tile ${alert ? 'is-alert' : ''}"><b>${fmt(v, 0)}</b><small>${label}</small></div>`).join('');
  $('#lab-queue').textContent = d.roleQueue ? `${d.roleQueue} Fluxer role change${d.roleQueue === 1 ? '' : 's'} waiting` : '';
  renderWarnings();
  $('#lab-builds').innerHTML = buildsTable(d.builds.filter((b) => b.status !== 'nominated'))
    + (d.builds.some((b) => b.status === 'nominated') ? `<p class="fine">Waiting for endorsements: ${d.builds.filter((b) => b.status === 'nominated').map((b) => `<b>${esc(b.name)}</b> (${b.endorsements})`).join(', ')}</p>` : '');
  $('#lab-levels').innerHTML = meters(d.levels.map((name, i) => ({ label: name, n: t.byLevel[i] || 0 })), t.total)
    + `<p class="fine">${fmt(t.withRig, 0)} of ${fmt(t.total, 0)} testers saved a PC (${fmt(t.rigs, 0)} PCs). ${t.untrusted ? `${t.untrusted} marked untrusted.` : 'Nobody marked untrusted.'}${t.staff ? ` ${t.staff} staff.` : ''}</p>`;
  drawCharts();
  $('#lab-top').innerHTML = topTable(d.top);
  $('#lab-recent').innerHTML = recentTable(d.recent);
}

// SVG charts are drawn at their card's width, again when the window is resized.
function drawCharts() {
  if (!data) return;
  const d = data;
  const days = lastDays(30);
  const joined = new Map(d.testers.newPerDay.map((x) => [x.day, x.n]));
  $('#lab-joined').innerHTML = columns(days.map((day) => ({ day, values: [joined.get(day) || 0] })), [{ name: 'New testers', cls: 's1' }], width('#lab-joined'));
  // Builds keep their colour by their place in the API's list of every build (oldest testing first), not by rank.
  const order = [...d.builds].sort((a, b) => (a.testingAt || Infinity) - (b.testingAt || Infinity) || a.id.localeCompare(b.id)).map((b) => b.id);
  const reported = order.filter((id) => d.reports.perDay.some((x) => x.build === id));
  const named = reported.slice(0, 7), other = reported.length > 7;
  const series = named.map((id, i) => ({ name: d.builds.find((b) => b.id === id)?.name || id, cls: `s${i + 1}`, id }));
  if (other) series.push({ name: 'Other', cls: 's8', id: '*' });
  const sum = (filter) => days.map((day) => d.reports.perDay.filter((x) => x.day === day && filter(x)).reduce((s, x) => s + x.n, 0));
  const perBuild = series.map((s) => sum((x) => (s.id === '*' ? !named.includes(x.build) : x.build === s.id)));
  $('#lab-perday-build').innerHTML = series.length
    ? columns(days.map((day, i) => ({ day, values: perBuild.map((v) => v[i]) })), series, width('#lab-perday-build'))
    : '<p class="w-muted">No reports in the last 30 days.</p>';
  const rt = [sum((x) => x.rt !== 'on'), sum((x) => x.rt === 'on')];
  $('#lab-perday-rt').innerHTML = d.reports.perDay.length
    ? columns(days.map((day, i) => ({ day, values: [rt[0][i], rt[1][i]] })), [{ name: 'RT off', cls: 's1' }, { name: 'RT on', cls: 's2' }], width('#lab-perday-rt'))
    : '<p class="w-muted">No reports in the last 30 days.</p>';
}
const width = (sel) => Math.max(260, Math.floor($(sel).clientWidth));
let resizeT = null;
window.addEventListener('resize', () => { clearTimeout(resizeT); resizeT = setTimeout(() => { if (!panel.hidden) drawCharts(); }, 150); });

function lastDays(n) {
  const today = Math.floor(Date.now() / DAY) * DAY;
  return Array.from({ length: n }, (_, i) => today - (n - 1 - i) * DAY);
}

function meters(rows, total) {
  return `<div class="db-meters">${rows.map((r) => `<div class="db-meter" ${tip(`${fmt(r.n, 0)} (${total ? Math.round((r.n / total) * 100) : 0}%)`, r.label)}>
    <span>${esc(r.label)}</span><span class="db-track"><i style="width:${total ? (r.n / total) * 100 : 0}%"></i></span><b>${fmt(r.n, 0)}</b></div>`).join('')}</div>`;
}

// Stacked columns, one per day, with a 2px gap between parts. The whole day is the hover target, and its
// tooltip lists every series. A legend sits above whenever there are two or more series.
function columns(points, series, W) {
  const H = 170, L = 28, R = 8, T = 10, B = 22;
  const pw = W - L - R, ph = H - T - B;
  const totals = points.map((p) => p.values.reduce((a, b) => a + b, 0));
  const max = Math.max(1, ...totals);
  const raw = max / 2, mag = 10 ** Math.floor(Math.log10(raw));
  const step = Math.max(1, [1, 2, 5, 10].map((m) => m * mag).find((v) => v >= raw)); // whole numbers: these are counts
  const top = step * 2;
  const band = pw / points.length;
  const bw = Math.max(2, Math.min(24, band - 2));
  const y = (v) => T + ph - (v / top) * ph;
  const grid = [0, step, top].map((v) => `<line class="db-gridline" x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}"/><text class="db-tick" x="${L - 6}" y="${y(v) + 4}" text-anchor="end">${fmt(v)}</text>`).join('');
  const cols = points.map((p, i) => {
    const x = L + i * band + (band - bw) / 2;
    let acc = 0;
    const parts = p.values.map((v, s) => ({ v, s })).filter((q) => q.v > 0);
    const segs = parts.map((q, k) => {
      const y0 = y(acc), y1 = y(acc + q.v);
      acc += q.v;
      const gap = k < parts.length - 1 ? 2 : 0; // the surface gap above every part but the top one
      const h = Math.max(1, y0 - y1 - gap);
      const topPart = k === parts.length - 1;
      return topPart ? `<path class="db-${series[q.s].cls}" d="${roundTop(x, y1, bw, h)}"/>` : `<rect class="db-${series[q.s].cls}" x="${x}" y="${y1 + gap}" width="${bw}" height="${h}"/>`;
    }).join('');
    const label = `${dayLabel(p.day)}: ${series.map((s, k) => `${s.name} ${p.values[k]}`).join(', ')}`;
    return `<g class="db-hit" tabindex="0" ${tip(series.length > 1 ? `${totals[i]} in all` : String(totals[i]), label)}><rect x="${L + i * band}" y="${T}" width="${band}" height="${ph}" fill="transparent"/>${segs}</g>`;
  }).join('');
  const ticks = [0, Math.floor(points.length / 2), points.length - 1].map((i) => `<text class="db-tick" x="${L + i * band + band / 2}" y="${H - 6}" text-anchor="${i === 0 ? 'start' : i === points.length - 1 ? 'end' : 'middle'}">${esc(dayLabel(points[i].day))}</text>`).join('');
  const legend = series.length > 1 ? `<p class="db-legend">${series.map((s) => `<span><i class="db-key db-${s.cls}"></i>${esc(s.name)}</span>`).join('')}</p>` : '';
  const table = `<details class="db-tableview"><summary>Show as a table</summary><div class="db-scroll"><table class="db-table"><thead><tr><th>Day</th>${series.map((s) => `<th class="num">${esc(s.name)}</th>`).join('')}</tr></thead><tbody>${points.filter((p, i) => totals[i]).map((p) => `<tr><td>${esc(dayLabel(p.day))}</td>${p.values.map((v) => `<td class="num">${v}</td>`).join('')}</tr>`).join('') || `<tr><td colspan="${series.length + 1}">Nothing yet</td></tr>`}</tbody></table></div></details>`;
  return `${legend}<svg class="db-svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(series.map((s) => s.name).join(', '))} per day">${grid}<line class="db-base" x1="${L}" x2="${W - R}" y1="${T + ph}" y2="${T + ph}"/>${cols}${ticks}</svg>${table}`;
}
const roundTop = (x, y, w, h, r = 4) => {
  r = Math.min(r, w / 2, h);
  return `M${x},${y + h}V${y + r}A${r},${r} 0 0 1 ${x + r},${y}H${x + w - r}A${r},${r} 0 0 1 ${x + w},${y + r}V${y + h}Z`;
};

function evidenceBar(ev) {
  const total = ev.reduce((a, b) => a + b, 0);
  if (!total) return '<span class="w-muted">–</span>';
  return `<span class="db-seg" ${tip(`${total - ev[0]} of ${total} with evidence`, ev.map((n, i) => `${EVIDENCE[i]} ${n}`).join(' · '))}>${ev.map((n, i) => (n ? `<i class="db-e${i}" style="flex:${n}"></i>` : '')).join('')}</span><small>${total - ev[0]}/${total}</small>`;
}

const badge = (text, cls, title = '') => `<span class="db-tag ${cls}"${title ? ` title="${esc(title)}"` : ''}>${esc(text)}</span>`;
function who(u) {
  const isNew = u.joinedAt && Date.now() - u.joinedAt < NEW_DAYS * DAY;
  return `<b>${esc(u.name)}</b> ${u.untrusted ? badge('⚠ untrusted', 'is-bad') : ''}${u.staff ? badge('staff', 'is-staff') : ''}${isNew ? badge('new', 'is-warn', `Joined the server ${ago(u.joinedAt)}`) : ''}`;
}

function buildsTable(builds) {
  if (!builds.length) return '<p class="w-muted">No builds open for testing.</p>';
  return `<div class="db-scroll"><table class="db-table"><thead><tr><th>Build</th><th class="num">Trial score</th><th class="num">Testers</th><th class="num">Reports</th><th>Evidence</th><th>Last report</th><th class="num">Flagged</th><th class="num">From new accounts</th></tr></thead><tbody>
    ${builds.map((b) => `<tr>
      <td><b>${esc(b.name)}</b> <span class="w-muted">${esc(b.id)}</span> ${b.status === 'held' ? badge('held', 'is-warn') : ''}${b.burst ? badge('⚠ burst', 'is-bad', 'The scoring run flagged many reports from accounts a few days old') : ''}</td>
      <td class="num">${b.score != null ? `${fmt(b.score)}%${b.rt ? ` <small class="w-muted">RT ${esc(b.rt)}</small>` : ''}` : '<span class="w-muted">none yet</span>'}</td>
      <td class="num">${fmt(b.testers, 0)}</td>
      <td class="num">${fmt(b.reports, 0)} <small class="w-muted">${fmt(b.rtOn, 0)} RT on</small></td>
      <td class="db-evcell">${evidenceBar(b.evidence)}</td>
      <td>${esc(ago(b.last))}</td>
      <td class="num">${b.flagged ? `<b class="db-bad">${fmt(b.flagged, 0)}</b>` : '0'}${b.untrusted ? ` <small class="w-muted">+${b.untrusted} untrusted</small>` : ''}</td>
      <td class="num">${b.reports ? `${fmt(b.newAccounts, 0)} <small class="w-muted">${Math.round((b.newAccounts / b.reports) * 100)}%</small>` : '–'}</td>
    </tr>`).join('')}
  </tbody></table></div>
  <p class="fine db-legend">${EVIDENCE.map((e, i) => `<span><i class="db-key db-e${i}"></i>${e}</span>`).join('')}</p>`;
}

function topTable(rows) {
  if (!rows.length) return '<p class="w-muted">No testers yet.</p>';
  return `<div class="db-scroll"><table class="db-table"><thead><tr><th>Tester</th><th>Level</th><th class="num">Points</th><th class="num">Reports</th><th class="num">Flagged</th></tr></thead><tbody>
    ${rows.map((u) => `<tr class="${u.untrusted ? 'is-untrusted' : ''}"><td>${who(u)}</td><td>${esc(data.levels[u.level] || u.level)}</td><td class="num">${fmt(u.points, 0)}</td><td class="num">${fmt(u.reports, 0)}</td><td class="num">${u.flagged ? `<b class="db-bad">${fmt(u.flagged, 0)}</b>` : '0'}</td></tr>`).join('')}
  </tbody></table></div>`;
}

function recentTable(rows) {
  if (!rows.length) return '<p class="w-muted">No reports yet.</p>';
  const name = (id) => data.builds.find((b) => b.id === id)?.name || id;
  return `<div class="db-scroll"><table class="db-table db-recent"><thead><tr><th>When</th><th>Tester</th><th>Build</th><th>RT</th><th>PC</th><th class="num">Avg / low fps</th><th>Got to</th><th>Evidence</th><th class="num">Points</th></tr></thead><tbody>
    ${rows.map((r) => `<tr class="${r.flagged ? 'is-flagged' : r.user.untrusted ? 'is-untrusted' : ''}">
      <td title="${esc(new Date(r.at).toLocaleString())}">${esc(ago(r.at))}</td>
      <td>${who(r.user)}</td>
      <td>${esc(name(r.build))}</td>
      <td>${r.rt === 'on' ? 'On' : 'Off'}</td>
      <td>${esc(r.gpu || '–')}<br><small class="w-muted">${esc(r.cpu || '')}</small></td>
      <td class="num">${fmt(r.fps)} / ${fmt(r.low)}${r.log ? ' <small class="w-muted">log</small>' : ''}</td>
      <td>${esc(STEPS[r.reached] || r.reached || '–')}<br><small class="w-muted">${r.minutes != null ? `${r.minutes} min` : ''}${r.crashes ? `, ${r.crashes} crash${r.crashes === 1 ? '' : 'es'}` : ''}</small></td>
      <td>${esc(EVIDENCE[r.evidence] || r.evidence)}</td>
      <td class="num">${r.flagged ? badge('⚑ flagged', 'is-bad') : fmt(r.points, 0)}</td>
    </tr>${r.note || r.version ? `<tr class="db-noterow ${r.flagged ? 'is-flagged' : r.user.untrusted ? 'is-untrusted' : ''}"><td></td><td colspan="8"><small>${r.version ? `version <code>${esc(r.version)}</code>` : ''}${r.version && r.note ? ' · ' : ''}${r.note ? `“${esc(r.note)}”` : ''}</small></td></tr>` : ''}`).join('')}
  </tbody></table></div>`;
}

// ---------- warnings ----------

let scoreHistory = { warnings: [], error: null, checked: false };
function renderWarnings() {
  if (!data) return;
  const list = [];
  for (const b of data.builds) {
    if (b.burst) list.push({ at: Date.parse(data.community?.updated || '') || data.at, html: `<b>${esc(b.name)}</b>: many of its reports come from accounts a few days old (${fmt(b.newAccounts, 0)} of ${fmt(b.reports, 0)} from accounts under ${NEW_DAYS} days). Check #evidence and the recent reports; <code>!hold ${esc(b.id)}</code> freezes the score.` });
  }
  list.push(...scoreHistory.warnings);
  list.sort((a, b) => b.at - a.at);
  $('#lab-warn-count').textContent = list.length;
  $('#lab-warn-count').classList.toggle('is-zero', !list.length);
  $('#lab-warnings').innerHTML = (list.length ? `<ul class="db-warnings">${list.map((w) => `<li><span class="db-warn-icon" aria-hidden="true">⚠</span><span>${w.html}</span><time>${esc(ago(w.at))}</time></li>`).join('')}</ul>` : '<p class="w-muted">Nothing odd: no score moved 10 points in one run, and no build has a burst of new accounts.</p>')
    + (scoreHistory.error ? `<p class="fine">Couldn't check the score history on GitHub: ${esc(scoreHistory.error)}</p>` : scoreHistory.checked ? '' : '<p class="fine">Checking the score history on GitHub…</p>');
}

// Score jumps: the trial scores of the last scoring runs, from data/community.json's history on GitHub.
// A version is fetched once by its commit and kept in this browser.
async function loadHistory() {
  try {
    const res = await fetch(`https://api.github.com/repos/${REPO}/commits?path=data/community.json&per_page=12`, { headers: { Accept: 'application/vnd.github+json' } });
    if (!res.ok) throw new Error(res.status === 403 ? 'rate limited, try again later' : `HTTP ${res.status}`);
    const commits = (await res.json()).map((c) => ({ sha: c.sha, at: Date.parse(c.commit?.committer?.date || c.commit?.author?.date || '') }));
    let saved = {};
    try { saved = JSON.parse(localStorage.getItem(HISTORY_KEY) || '{}'); } catch { /* start again */ }
    for (const c of commits) {
      if (saved[c.sha]) continue;
      const file = await fetch(`https://raw.githubusercontent.com/${REPO}/${c.sha}/data/community.json`).then((r) => (r.ok ? r.json() : null)).catch(() => null);
      if (file) saved[c.sha] = { at: c.at, scores: Object.fromEntries(Object.entries(file.builds || {}).map(([id, b]) => [id, { name: b.name, score: b.lab?.score ?? null }])) };
    }
    const keep = Object.fromEntries(commits.filter((c) => saved[c.sha]).map((c) => [c.sha, saved[c.sha]]));
    localStorage.setItem(HISTORY_KEY, JSON.stringify(keep));
    const runs = commits.map((c) => keep[c.sha]).filter(Boolean).sort((a, b) => a.at - b.at);
    const warnings = [];
    for (let i = 1; i < runs.length; i++) {
      for (const [id, now] of Object.entries(runs[i].scores)) {
        const before = runs[i - 1].scores[id]?.score;
        if (before == null || now.score == null || Math.abs(now.score - before) < JUMP) continue;
        const delta = Math.round((now.score - before) * 10) / 10;
        warnings.push({ at: runs[i].at, html: `<b>${esc(now.name || id)}</b> moved <b>${delta > 0 ? '+' : ''}${fmt(delta)}</b> points in one run (${fmt(before)}% → ${fmt(now.score)}%). Check #evidence and the recent reports; <code>!hold ${esc(id)}</code> freezes it.` });
      }
    }
    scoreHistory = { warnings, error: null, checked: true };
  } catch (e) {
    scoreHistory = { ...scoreHistory, error: e.message, checked: true };
  }
  renderWarnings();
}

// ---------- tooltip (hover and keyboard focus) ----------

const tipEl = document.createElement('div');
tipEl.className = 'db-tip';
tipEl.setAttribute('role', 'tooltip');
tipEl.hidden = true;
document.body.append(tipEl);
function showTip(el, cx, cy) {
  const b = document.createElement('b'); b.textContent = el.dataset.tv;
  const s = document.createElement('span'); s.textContent = el.dataset.tl || '';
  tipEl.replaceChildren(b, s);
  tipEl.hidden = false;
  if (cx == null) { const r = el.getBoundingClientRect(); cx = r.left + r.width / 2; cy = r.top; }
  tipEl.style.left = `${Math.max(8, Math.min(window.innerWidth - tipEl.offsetWidth - 8, cx - tipEl.offsetWidth / 2))}px`;
  tipEl.style.top = `${cy - tipEl.offsetHeight - 12 < 8 ? cy + 16 : cy - tipEl.offsetHeight - 12}px`;
}
panel.addEventListener('pointermove', (ev) => { const el = ev.target.closest('[data-tv]'); if (el) showTip(el, ev.clientX, ev.clientY); else tipEl.hidden = true; });
panel.addEventListener('pointerleave', () => { tipEl.hidden = true; });
panel.addEventListener('focusin', (ev) => { const el = ev.target.closest('[data-tv]'); if (el) showTip(el); else tipEl.hidden = true; });
panel.addEventListener('focusout', () => { tipEl.hidden = true; });
window.addEventListener('scroll', () => { tipEl.hidden = true; }, { passive: true });
