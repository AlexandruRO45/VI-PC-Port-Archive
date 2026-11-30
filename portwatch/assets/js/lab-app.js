// PortWatch Lab page (lab/index.html): builds being tested, the report form, specs, nominations, profile.
// Talks to functions/api/lab (same site) and reads the trial scores from data/community.json.
import { GPUS, CPUS, parseDxDiag, parseFrameLog } from './lab-hardware.js';
import { LADDER, LADDER_LABELS, PICTURE_STEPS, FEATURES, SETTINGS_RULE, UPSCALERS, LAB_TRACKS, RT_CHOICES, FIDELITY_FULL_FPS, checkReport } from './lab-engine.js';
import { openStats, statsOpenFor, closeStats } from './lab-stats.js';

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const state = { me: null, builds: [], community: null, log: null };

async function getJson(url) {
  const res = await fetch(url, { credentials: 'same-origin', cache: 'no-cache' });
  const type = res.headers.get('content-type') || '';
  if (!type.includes('application/json')) throw new Error(res.status === 404 ? 'The Lab API isn\'t running here.' : `HTTP ${res.status}`);
  const body = await res.json();
  if (!res.ok) throw new Error(body.error || `HTTP ${res.status}`); // e.g. 503 "The Lab is not set up yet."
  return body;
}
async function post(path, body) {
  const res = await fetch(`../api/lab/${path}`, { method: 'POST', credentials: 'same-origin', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  const data = await res.json().catch(() => ({ error: `HTTP ${res.status}` }));
  if (!res.ok) throw Object.assign(new Error(data.error || 'Failed'), { data });
  return data;
}
function flash(html, bad = false) {
  const el = $('#flash');
  el.innerHTML = html;
  el.classList.toggle('danger', bad);
  el.classList.remove('hidden');
  el.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
}

// "It worked": a dialog with a checkmark that draws itself, after a report, a PC or a nomination is saved.
// The first real tester (2026-11-29) missed the banner at the top of the page and took the emptied form
// for lost work. Errors still use the banner. `actions`: [{ label, go }], the first one is the main button.
const doneDlg = document.createElement('dialog');
doneDlg.className = 'lab-done';
doneDlg.setAttribute('aria-labelledby', 'lab-done-title');
document.body.append(doneDlg);
doneDlg.addEventListener('click', (ev) => { if (ev.target === doneDlg) doneDlg.close(); });
function done(title, html, actions = [{ label: 'Done' }]) {
  if (doneDlg.open) doneDlg.close();
  doneDlg.innerHTML = `
    <svg class="done-check" viewBox="0 0 52 52" aria-hidden="true"><circle cx="26" cy="26" r="23"/><path d="M15 27l7.5 7.5L37.5 19"/></svg>
    <h2 id="lab-done-title">${esc(title)}</h2>
    <div class="done-body">${html}</div>
    <div class="done-actions">${actions.map((a, i) => `<button type="button" class="btn${i === 0 ? ' primary' : ''}" data-i="${i}">${esc(a.label)}</button>`).join('')}</div>`;
  doneDlg.querySelectorAll('[data-i]').forEach((b) => b.addEventListener('click', () => { doneDlg.close(); actions[Number(b.dataset.i)].go?.(); }));
  doneDlg.showModal();
  doneDlg.querySelector('.btn.primary')?.focus();
}

// ---------- loading ----------

async function load() {
  const [me, builds, community] = await Promise.all([
    getJson('../api/lab/me').catch((e) => ({ signedIn: false, offline: e.message })),
    getJson('../api/lab/builds').catch(() => ({ builds: [] })),
    getJson(`../data/community.json?ts=${Math.floor(Date.now() / 6e4)}`).catch(() => null),
  ]);
  Object.assign(state, { me, builds: builds.builds || [], endorsementsNeeded: builds.endorsementsNeeded || 5, community });
  const box = $('#signin');
  if (me.offline) { box.innerHTML = `The Lab's server side isn't available here (${esc(me.offline)}). You can still look around.`; box.classList.remove('hidden'); }
  else if (!me.signedIn) { box.innerHTML = `<b>Sign in to report.</b> You need to be in the PortWatch Lab server on Fluxer. <a class="btn primary" href="../api/lab/login?next=${encodeURIComponent('/lab/' + location.hash)}">Log in with Fluxer</a>`; box.classList.remove('hidden'); }
  else {
    box.innerHTML = me.banned != null
      ? `Signed in as <b>${esc(me.user.name)}</b>. <b>You're banned from the PortWatch Lab${me.banned ? ` (${esc(me.banned)})` : ''}</b>, so you can't send reports, PCs, nominations or flags. <button class="btn" id="logout" type="button">Sign out</button>`
      : `Signed in as <b>${esc(me.user.name)}</b>, ${esc(me.user.level.name)}, ${me.user.points} points. <button class="btn" id="logout" type="button">Sign out</button>`;
    box.classList.toggle('danger', me.banned != null);
    box.classList.remove('hidden');
    $('#logout').onclick = async () => { await post('logout', {}); location.reload(); };
  }
  // The sign-in callback sends problems back as #error=<message>.
  const err = location.hash.match(/^#error=(.*)$/)?.[1];
  if (err) { let text = err; try { text = decodeURIComponent(err); } catch { /* keep it raw */ } flash(esc(text), true); }
  renderBuilds(); renderSpecs(); renderReportForm(); renderMe();
  route();
}

// ---------- builds ----------

const pct = (v) => `${Math.round(v * 100)}%`;
function renderBuilds() {
  const c = state.community?.builds || {};
  // Open builds: best trial score first, then builds with no score yet by how many have tested them.
  // Nominations: closest to opening first. Newest first breaks ties (the API's own order).
  const scoreOf = (b) => c[b.id]?.lab?.score ?? -1;
  const trusted = Boolean(state.me?.signedIn && state.me.user.level.level >= 2);
  const flagButton = (b) => ((state.me?.flagged || []).includes(b.id)
    ? '<span class="small muted" style="align-self:center">🚩 You flagged this</span>'
    : `<button class="btn" type="button" data-flag="${esc(b.id)}" data-name="${esc(b.name)}">Flag</button>`);
  const testing = state.builds.filter((b) => b.status === 'testing')
    .sort((a, b) => scoreOf(b) - scoreOf(a) || (b.testers || 0) - (a.testers || 0) || (b.created_at || 0) - (a.created_at || 0));
  const waiting = state.builds.filter((b) => b.status === 'nominated')
    .sort((a, b) => (b.endorsements || 0) - (a.endorsements || 0) || (b.created_at || 0) - (a.created_at || 0));
  const card = (b) => {
    const entry = c[b.id];
    // The scoring run also lists builds that have no reports yet, with only testers: 0, reports: 0 (no
    // `lab`, `gta` or `need`). Those show as "no score yet"; reading `need` on them stopped the whole page.
    const r = entry?.lab ? entry : null;
    const g = r?.gta || {};
    const rows = r ? LAB_TRACKS.map((t) => {
      // Fidelity's bar shows what counts after the frame-rate rule; the text shows what testers saw.
      const v = t.key === 'render' ? r.lab?.tracks?.renderCounted ?? r.lab?.tracks?.render : r.lab?.tracks?.[t.key];
      const text = t.key === 'perf' ? (g.fps != null ? `${g.fps} fps${r.fpsRange ? ` <span class="muted small">(${r.fpsRange[0]}–${r.fpsRange[1]})</span>` : ''}` : `needs ${r.need.perf} more report${r.need.perf === 1 ? '' : 's'}${r.need.cards ? ` on ${r.need.cards} more card${r.need.cards === 1 ? '' : 's'}` : ''}`)
        : t.key === 'render' ? (g.render != null ? `${pct(g.render)}${r.lab?.tracks && r.lab.tracks.renderCounted < r.lab.tracks.render - 0.005 ? ` <span class="muted small">(counts ${pct(r.lab.tracks.renderCounted)} below ${FIDELITY_FULL_FPS} fps)</span>` : ''}` : `needs ${r.need.render} more`)
        : g.vramGb != null || g.ramGb != null ? `${g.vramGb != null ? `${r.memoryAtLeast?.vram ? 'over ' : ''}${g.vramGb} GB video` : ''}${g.ramGb != null ? ` · ${r.memoryAtLeast?.ram ? 'over ' : ''}${g.ramGb} GB RAM` : ''}` : `needs ${r.need.memory} more`;
      return `<tr><td>${esc(t.label)}</td><td style="width:40%"><div class="bar"><i style="width:${(v || 0) * 100}%"></i></div></td><td>${text}</td></tr>`;
    }).join('') : '';
    const reached = r ? (LADDER.slice(1).reverse().find((k) => g[k] >= 1) || 'none') : null;
    return `<div class="card">
      <div style="display:flex;gap:12px;align-items:baseline;flex-wrap:wrap">
        <h3 style="margin:0">${esc(b.name)}</h3>
        ${b.repo ? `<a class="small" href="https://github.com/${esc(b.repo)}" target="_blank" rel="noopener nofollow">github.com/${esc(b.repo)}</a>` : ''}
        <span class="pill" style="margin-left:auto">${r?.lab ? `Trial score ${r.lab.score}%${r.rt ? ` · RT ${r.rt}` : ''}` : 'No score yet'}</span>${entry?.siteScore != null ? `<span class="pill" title="The score on PortWatch's main progress bar, set by hand. It doesn't change while the Lab is on trial.">Main bar ${entry.siteScore}%</span>` : ''}
      </div>
      ${r ? `<p class="small muted">${r.testers} testers, ${r.withEvidence} with evidence · furthest confirmed step: <b>${esc(LADDER_LABELS[reached] || reached)}</b>${r.worksShare ? ` (on ${pct(r.worksShare)} of tested PCs)` : ''}${r.crashesPerHour != null ? ` · ${r.crashesPerHour} crashes an hour` : ''}${r.burst ? ' · <b class="warn">many new accounts: under review</b>' : ''}</p>
        ${r.lab?.playable ? `<table><tbody>${rows}</tbody></table>` : '<p class="small muted">The three tracks start once several testers confirm it\'s Playable.</p>'}` : `<p class="small muted">${b.testers || 0} testers so far. Scores are worked out every hour.</p>`}
      <p style="margin:12px 0 0;display:flex;gap:8px;flex-wrap:wrap"><a class="btn primary" href="#report/${esc(b.id)}">Report a test</a><a class="btn" href="#stats/${esc(b.id)}">Stats</a>${trusted ? flagButton(b) : ''}</p>
    </div>`;
  };
  const waitCard = (b) => `<div class="card"><h3 style="margin:0">${esc(b.name)}</h3>
    <p class="small muted">${b.repo ? `github.com/${esc(b.repo)} · ` : ''}${b.endorsements} endorsement${b.endorsements === 1 ? '' : 's'} so far; opens at ${state.endorsementsNeeded} points</p>
    ${trusted ? `<p style="margin:0;display:flex;gap:8px;flex-wrap:wrap">${(state.me.endorsed || []).includes(b.id)
      ? `<button class="btn" type="button" data-unendorse="${esc(b.id)}">Take back endorsement</button>`
      : `<button class="btn" type="button" data-endorse="${esc(b.id)}">Endorse</button>`}${flagButton(b)}</p>` : '<p class="small muted">Trusted Testers can endorse.</p>'}</div>`;
  $('#builds-list').innerHTML = (testing.length ? testing.map(card).join('') : '<p class="muted">Nothing is open for testing yet.</p>')
    + (waiting.length ? `<h2>Waiting for endorsements</h2>${waiting.map(waitCard).join('')}` : '')
    + (state.community?.updated ? `<p class="small muted">Scores worked out ${new Date(state.community.updated).toLocaleString()} from ${state.community.totals?.reports ?? 0} reports. FPS is put on ${esc(state.community.reference || 'a reference PC')}.</p>` : '');
  $$('[data-endorse]').forEach((btn) => btn.addEventListener('click', async () => {
    try { const r = await post('endorse', { build: btn.dataset.endorse }); flash(r.status === 'testing' ? 'Endorsed. That was the last one needed: the build is now open for testing.' : `Endorsed (${r.points} of ${r.needed} points).`); load(); } catch (e) { flash(esc(e.message), true); }
  }));
  $$('[data-unendorse]').forEach((btn) => btn.addEventListener('click', async () => {
    try { await post('unendorse', { build: btn.dataset.unendorse }); flash('Endorsement taken back.'); load(); } catch (e) { flash(esc(e.message), true); }
  }));
  $$('[data-flag]').forEach((btn) => btn.addEventListener('click', () => openFlag(btn.dataset.flag, btn.dataset.name)));
}

// Flagging a build: why, plus an optional note. It goes to staff, never to the public channels.
const FLAG_CHOICES = {
  fake: 'Fake or a joke', copy: 'A copy of another build', lure: 'Malware or a download lure',
  'not-gta': 'Not a GTA VI build', dead: 'Abandoned or broken repository',
};
const flagDlg = document.createElement('dialog');
flagDlg.className = 'lab-done lab-flag';
flagDlg.setAttribute('aria-labelledby', 'lab-flag-title');
document.body.append(flagDlg);
flagDlg.addEventListener('click', (ev) => { if (ev.target === flagDlg) flagDlg.close(); });
function openFlag(id, name) {
  flagDlg.innerHTML = `<form method="dialog">
    <h2 id="lab-flag-title">Flag ${esc(name)}</h2>
    <p class="small muted">Your flag goes to staff with your name, not to the server. Two flags from Trusted Testers put a build on hold until staff look at it (builds already on PortWatch stay open). Flagging a build you just don't like costs you your level.</p>
    <div class="choices">${Object.entries(FLAG_CHOICES).map(([k, l]) => `<label><input type="radio" name="reason" value="${k}" required> ${esc(l)}</label>`).join('')}</div>
    <label>What did you see? (optional) <textarea name="note" rows="2" maxlength="300"></textarea></label>
    <div class="done-actions"><button class="btn primary" type="submit" value="send">Send to staff</button><button class="btn" type="submit" value="cancel" formnovalidate>Cancel</button></div>
  </form>`;
  const form = flagDlg.querySelector('form');
  form.addEventListener('submit', async (ev) => {
    if (ev.submitter?.value !== 'send') return;
    ev.preventDefault();
    if (!form.reason.value) { form.querySelector('input[name="reason"]').focus(); return; }
    try {
      const r = await post('flag', { build: id, reason: form.reason.value, note: form.note.value });
      flagDlg.close();
      done('Flag sent', r.held ? '<p>That was the second flag: the build is on hold until staff look at it.</p>' : '<p>Staff will look at it. Thanks for keeping the Lab clean.</p>');
      load();
    } catch (e) { flagDlg.close(); flash(esc(e.message), true); }
  });
  flagDlg.showModal();
}

// ---------- specs ----------

function renderSpecs() {
  const f = $('#rig-form');
  const byVendor = ['NVIDIA', 'AMD', 'Intel'].map((v) => `<optgroup label="${v}">${GPUS.filter((g) => g.vendor === v).map((g) => `<option>${esc(g.name)}</option>`).join('')}</optgroup>`).join('');
  f.gpu.innerHTML = `<option value="">Pick one</option>${byVendor}`;
  f.cpu.innerHTML = `<option value="">Pick one</option>${CPUS.map((c) => `<option>${esc(c.name)}</option>`).join('')}`;
  f.ram.innerHTML = '<option value="">Pick one</option>' + [8, 12, 16, 24, 32, 48, 64, 96, 128].map((n) => `<option value="${n}">${n} GB</option>`).join('');
  const rigs = state.me?.rigs || [];
  $('#rigs').innerHTML = rigs.length ? `<div class="grid">${rigs.map((r) => `<div class="stat"><b style="font-size:17px">${esc(r.label)}</b><span>${esc(r.gpu)} (${r.gpu_vram} GB) · ${esc(r.cpu)} · ${r.ram} GB RAM · ${esc(r.os || '')}</span></div>`).join('')}</div>` : '<p class="muted">No PC saved yet.</p>';
  f.dxdiag.onchange = async () => {
    const file = f.dxdiag.files[0];
    if (!file) return;
    const info = parseDxDiag(await file.text());
    if (info.gpu) f.gpu.value = info.gpu;
    if (info.cpu) f.cpu.value = info.cpu;
    if (info.ram) f.ram.value = [8, 12, 16, 24, 32, 48, 64, 96, 128].reduce((a, b) => (Math.abs(b - info.ram) < Math.abs(a - info.ram) ? b : a));
    if (info.os) f.os.value = info.os;
    flash(`Read from DxDiag: ${esc(info.gpuText || 'no card found')}${info.gpu ? ` → ${esc(info.gpu)}` : ' (pick it by hand)'}; ${esc(info.cpuText || 'no processor found')}${info.cpu ? ` → ${esc(info.cpu)}` : ' (pick it by hand)'}; ${info.ram ?? '?'} GB RAM. Check them before saving.`);
  };
  f.onsubmit = async (ev) => {
    ev.preventDefault();
    const pc = { label: f.label.value, gpu: f.gpu.value, cpu: f.cpu.value, ram: Number(f.ram.value), os: f.os.value };
    try {
      await post('rig', pc);
      await load();
      done('PC saved', `<p><b>${esc(pc.label || 'My PC')}</b>: ${esc(pc.gpu)}, ${esc(pc.cpu)}, ${pc.ram} GB RAM</p><p class="muted">You can report tests on this PC now.</p>`,
        [{ label: 'Report a test', go: () => { location.hash = '#report'; } }, { label: 'Done' }]);
    } catch (e) { flash(esc(e.message), true); }
  };
}

// ---------- report form ----------

function renderReportForm() {
  const f = $('#report-form');
  $('#rule-text').textContent = SETTINGS_RULE;
  // Locked until the rule is ticked. Browsers can restore a ticked box on reload, so set it now too.
  f.native1440.onchange = () => { $('#report-body').disabled = !f.native1440.checked; };
  $('#report-body').disabled = !f.native1440.checked;
  // No build is picked for you (unless you came from a build's "Report a test" button): defaulting to the first
  // one sent a VIctory-NVIDIA report in under foxhound on 2026-11-30.
  const open = state.builds.filter((b) => b.status === 'testing');
  f.build.innerHTML = open.length ? `<option value="">Pick the build you tested</option>${open.map((b) => `<option value="${esc(b.id)}">${esc(b.name)}</option>`).join('')}` : '<option value="">Nothing open for testing</option>';
  f.rig.innerHTML = (state.me?.rigs || []).map((r) => `<option value="${r.id}">${esc(r.label)}: ${esc(r.gpu)}, ${esc(r.cpu)}, ${r.ram} GB</option>`).join('') || '<option value="">Add your PC first</option>';
  $('#upscaler').innerHTML = Object.entries(UPSCALERS).map(([k, l]) => `<label><input type="radio" name="upscaler" value="${k}" required> ${esc(l)}</label>`).join('');
  $('#rt').innerHTML = Object.entries(RT_CHOICES).map(([k, l]) => `<label><input type="radio" name="rt" value="${k}" required> <span><b>${k === 'on' ? 'On' : 'Off'}</b>: ${esc(l.replace(/^(On|Off)[.,]? ?/, ''))}</span></label>`).join('');
  $('#reached').innerHTML = LADDER.map((k) => `<label><input type="radio" name="reached" value="${k}" required> ${esc(LADDER_LABELS[k])}</label>`).join('');
  $('#picture').innerHTML = PICTURE_STEPS.map((s) => `<label><input type="radio" name="picture" value="${s.v}"> ${esc(s.label)}</label>`).join('');
  $('#features').innerHTML = FEATURES.map((ft) => `<span>${esc(ft.label)}</span><span class="seg">${[['1', 'Yes'], ['0.5', 'Partly'], ['0', 'No'], ['', 'Not sure']].map(([v, l]) => `<label><input type="radio" name="f_${ft.key}" value="${v}" ${v === '' ? 'checked' : ''}>${l}</label>`).join('')}</span>`).join('');
  const syncWorld = () => { const k = f.reached.value; $('#world-only').classList.toggle('hidden', LADDER.indexOf(k) < LADDER.indexOf('world')); };
  $$('input[name=reached]', f).forEach((r) => r.addEventListener('change', syncWorld));
  syncWorld();
  f.log.onchange = async () => {
    state.log = null;
    const file = f.log.files[0];
    if (!file) { $('#log-out').textContent = ''; return; }
    try {
      const log = parseFrameLog(await file.text(), file.name);
      state.log = log;
      $('#log-out').innerHTML = `Read ${log.frames.toLocaleString()} frames over ${log.seconds} s from <b>${esc(log.app)}</b>: average <b>${log.avg} fps</b>, 1% low ${log.low1} fps.${log.generated > 0.01 ? ' <b class="bad">It shows generated frames: frame generation was on, so this can\'t be used.</b>' : ''}`;
      if (!f.fpsAvg.value) f.fpsAvg.value = log.avg;
      if (!f.fpsLow.value) f.fpsLow.value = log.low1;
    } catch (e) { $('#log-out').innerHTML = `<span class="bad">${esc(e.message)}</span>`; }
  };
  const routeBuild = location.hash.match(/^#report\/([a-z0-9-]+)/)?.[1];
  if (routeBuild) f.build.value = routeBuild;
  f.onsubmit = async (ev) => {
    ev.preventDefault();
    const num = (el) => (el.value === '' ? null : Number(el.value));
    const body = {
      native1440: f.native1440.checked, upscaler: f.upscaler.value || null, frameGen: 'none', rt: f.rt.value || null,
      build: f.build.value, rig: Number(f.rig.value), version: f.version.value,
      reached: f.reached.value, minutes: num(f.minutes), crashes: num(f.crashes),
      fps: { avg: num(f.fpsAvg), low: num(f.fpsLow), max: num(f.fpsMax) },
      vramUsed: num(f.vramUsed), vramOut: f.vramOut.checked, ramUsed: num(f.ramUsed), ramOut: f.ramOut.checked,
      picture: f.picture.value === '' ? null : Number(f.picture.value),
      features: Object.fromEntries(FEATURES.map((ft) => [ft.key, f[`f_${ft.key}`].value === '' ? null : Number(f[`f_${ft.key}`].value)]).filter(([, v]) => v != null)),
      screenshot: f.screenshot.value.trim() || null, note: f.note.value, log: state.log,
    };
    // Same checks as the server, before sending, so mistakes show at once.
    const rig = (state.me?.rigs || []).find((r) => r.id === body.rig);
    const pre = checkReport({ ...body, rig: rig ? { gpu: rig.gpu, gpuVram: rig.gpu_vram, cpu: rig.cpu, ram: rig.ram } : {} });
    if (!body.build) pre.issues.unshift({ t: 'Pick the build you tested.', hard: true });
    $('#report-issues').innerHTML = pre.issues.map((i) => `<li class="${i.hard ? 'hard' : ''}">${esc(i.t)}</li>`).join('');
    if (!body.build || !pre.ok) return;
    try {
      const r = await post('report', body);
      const build = state.builds.find((x) => x.id === body.build);
      const proof = r.evidence >= 2 ? ' · with your frame-time log' : r.evidence ? ' · with your screenshot' : '';
      done(r.replaced ? 'Report updated' : 'Report submitted', `
        <p class="done-points">${r.points > 0 ? `+${r.points} points` : 'Saved'}</p>
        <p><b>${esc(build?.name || body.build)}</b> · RT ${body.rt === 'on' ? 'on' : 'off'}${proof}</p>
        <p class="muted">${r.replaced ? 'It replaces your earlier report for this build, PC and RT mode. ' : ''}You're a ${esc(r.level.name)}. Thanks for testing!</p>
        ${r.warnings.length ? `<ul class="issues">${r.warnings.map((w) => `<li>${esc(w)}</li>`).join('')}</ul>` : ''}`,
        [{ label: 'See the builds', go: () => { location.hash = '#builds'; } }, { label: 'Report another', go: () => { location.hash = '#report'; window.scrollTo({ top: 0 }); } }]);
      f.reset(); state.log = null; $('#report-body').disabled = true; $('#report-issues').innerHTML = '';
      $('#log-out').textContent = '';
      load();
    } catch (e) {
      flash(esc(e.message), true);
      if (e.data?.issues) $('#report-issues').innerHTML = e.data.issues.map((i) => `<li class="${i.hard ? 'hard' : ''}">${esc(i.t)}</li>`).join('');
    }
  };
}

// ---------- nominate and me ----------

$('#nominate-form').onsubmit = async (ev) => {
  ev.preventDefault();
  const f = ev.target;
  try {
    const r = await post('nominate', { repo: f.repo.value, exeName: f.elements.exeName.value, reason: f.reason.value });
    done(r.status === 'testing' ? 'Open for testing' : 'Nomination sent',
      r.status === 'testing' ? '<p>It\'s already on PortWatch, so it\'s open for testing now.</p>' : '<p>It opens for testing once Trusted Testers endorse it.</p>',
      [{ label: 'See the builds', go: () => { location.hash = '#builds'; } }, { label: 'Done' }]);
    f.reset(); load();
  } catch (e) { flash(esc(e.message), true); }
};

function renderMe() {
  const m = state.me;
  if (!m?.signedIn) { $('#me-box').innerHTML = '<p class="muted">Sign in to see your points and level.</p>'; return; }
  const gap = m.next ? `<p>Next: <b>${esc(m.next.next.name)}</b>. You need ${m.next.gap.map(esc).join(', ')}.</p>` : '<p>You\'re at the top level.</p>';
  $('#me-box').innerHTML = `
    <div class="grid">
      <div class="stat"><b>${m.user.points}</b><span>points</span></div>
      <div class="stat"><b>${esc(m.user.level.name)}</b><span>level</span></div>
      <div class="stat"><b>${m.stats.builds}</b><span>builds tested</span></div>
      <div class="stat"><b>${m.stats.evidence}</b><span>reports with evidence</span></div>
    </div>
    ${gap}
    <p class="small muted">Points: 10 a report, +10 with a checked screenshot, +25 with a frame-time log, +5 among a build's first 10 reports, and +10 later if your report lands close to what testers with similar PCs see. Levels also need your reports to hold up against everyone else's, so points alone don't level you up.</p>
    <h2>Your reports</h2>
    ${m.reports.length ? `<table><thead><tr><th>Build</th><th>When</th><th class="num">Points</th><th>Evidence</th></tr></thead><tbody>${m.reports.map((r) => `<tr><td>${esc(r.build_name)}</td><td>${new Date(r.at).toLocaleString()}</td><td class="num">${r.flagged ? '<span class="bad">0 (didn\'t hold up)</span>' : r.points + r.bonus}</td><td>${['None', 'Screenshot', 'Log', 'Checked by staff'][r.evidence]}</td></tr>`).join('')}</tbody></table>` : '<p class="muted">None yet.</p>'}`;
}

// ---------- routing ----------

function route() {
  const name = (location.hash.slice(1).split(/[/=]/)[0] || 'builds').replace('error', 'builds');
  const view = ['builds', 'report', 'specs', 'nominate', 'me'].includes(name) ? name : 'builds';
  $$('.view').forEach((v) => v.classList.toggle('hidden', v.id !== `view-${view}`));
  $$('[data-nav]').forEach((a) => (a.dataset.nav === view ? a.setAttribute('aria-current', 'page') : a.removeAttribute('aria-current')));
  const b = location.hash.match(/^#report\/([a-z0-9-]+)/)?.[1];
  if (b && $('#report-form').build.querySelector(`option[value="${b}"]`)) $('#report-form').build.value = b;
  // #stats/<build> opens that build's stats over the builds list; closing it goes back to #builds.
  const s = location.hash.match(/^#stats\/([a-z0-9-]+)/)?.[1];
  if (!s && statsOpenFor()) closeStats(); // Back, or a link inside the stats, left the stats route
  if (s && statsOpenFor() !== s) {
    openStats(s, {
      preferMode: state.community?.builds?.[s]?.rt,
      onClose: () => { if (location.hash.startsWith('#stats/')) history.replaceState(null, '', `${location.pathname}${location.search}#builds`); },
    });
  }
}
window.addEventListener('hashchange', route);
load();
