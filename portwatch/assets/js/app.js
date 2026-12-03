import { MILESTONES, GROUNDWORK, TRACKS, scoreEffort, byStars } from './scoring.js';
import { LADDER_SHARE, FIDELITY_FULL_FPS, LAB_MIN_TESTERS, LAB_ENOUGH_TESTERS, POINTS, testerPoints, modeTesters, modeMissing, modeCounts, modeToGo, LAB_PART_MARKS, labNotice, labGpus, labSystems, labSystemMark, labRunsOn, LAB_GPU_MIN_REPORTS } from './lab-engine.js';
import { getLiveViewers, trackView } from './backend.js';
import { coverHtml, articlePath, newsTime, byNewest, noticesHtml } from './news-shared.js';
import { fillPinned } from './pinned.js';
import { initI18n, t, tr, tn, locale, getLang } from './i18n.js';

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

// Everything rendered comes from data/tracker.json, part of which is written by an
// automated scout reading untrusted repos, so every string is escaped.
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const REPO_RE = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
// A Lab build whose official code isn't on GitHub has `host/owner/name` as its repo, optionally followed by a page
// such as /releases. 2026-12-02: Darner moved to codefloe.com/TrustNo1/Darner (its GitHub copy is an unofficial
// mirror); 2026-12-03: that's gone, so it links to GTA HUB's mirror,
// git.gtahub.st/github/codefloe.com--TrustNo1--Darner/releases (owner's ask).
const HOST_REPO_RE = /^[a-z0-9-]+(?:\.[a-z0-9-]+)+(?:\/[A-Za-z0-9_.-]+){2,4}$/i;
// A mirror named after its source (GTA HUB's `codefloe.com--TrustNo1--Darner`): its account isn't the author.
const MIRROR_RE = /^[a-z0-9-]+(?:\.[a-z0-9-]+)+--([A-Za-z0-9_.-]+?)--[A-Za-z0-9_.-]+$/i;
const repoHost = (repo) => (HOST_REPO_RE.test(repo || '') ? repo.split('/')[0].toLowerCase() : 'github.com');
// "codefloe.com" → "Codefloe", for the card's link button; a host that goes by another name is named here.
const HOST_NAMES = { 'github.com': 'GitHub', 'git.gtahub.st': 'GTA HUB' };
const hostName = (host) => HOST_NAMES[host] || host.replace(/^(?:git|www)\./, '').replace(/\.[^.]+$/, '').replace(/^./, (c) => c.toUpperCase());
const repoUrl = (repo, branch) => (REPO_RE.test(repo || '') ? `https://github.com/${repo}${branch && branch !== 'main' && branch !== 'master' ? `/tree/${encodeURIComponent(branch)}` : ''}` : '#');
const hostMirror = (repo) => (HOST_REPO_RE.test(repo || '') ? repo.split('/')[2].match(MIRROR_RE) : null);
const owner = (repo) => (HOST_REPO_RE.test(repo || '') ? hostMirror(repo)?.[1] || repo.split('/')[1] : (repo || '').split('/')[0]);
// Forgejo and Gitea hosts (Codefloe, Codeberg) also serve a user's avatar at /<owner>.png. A mirror's account
// isn't the author's, so a mirrored build shows its initials instead.
const avatar = (repo) => (REPO_RE.test(repo || '') ? `https://github.com/${encodeURIComponent(owner(repo))}.png?size=88`
  : HOST_REPO_RE.test(repo || '') && !hostMirror(repo) ? `https://${repoHost(repo)}/${encodeURIComponent(owner(repo))}.png` : '');
// Efforts with no public code have `repo: null`. They may give a local `avatar` image.
const effortAvatar = (e) => (/^assets\/img\/[\w/.-]+$/.test(e.avatar || '') ? e.avatar : avatar(e.repo));
const safeHttp = (u) => (/^https:\/\//.test(u || '') ? u : '#');
const pct = (v) => `${Math.round(v * 10) / 10}`;

// Names from scoring.js, in the page's language when a translation exists.
const msLabel = (key) => tr(`ms.${key}.label`, MILESTONES.find((m) => m.key === key)?.label || key);
const msDesc = (m) => tr(`ms.${m.key}.desc`, m.desc);
const gwLabel = (g) => tr(`gw.${g.key}.label`, g.label);
const gwDesc = (g) => tr(`gw.${g.key}.desc`, g.desc);
const catLabel = (cat) => tr(`cat.${cat}`, cat);
const trackLabel = (tk) => tr(`track.${tk.key}.label`, tk.label);
const trackDesc = (tk) => tr(`track.${tk.key}.desc`, tk.desc);
const stepLabel = (key, step) => tr(`track.${key}.step.${step.v}`, step.label);

function ago(iso) {
  const ms = Date.parse(iso);
  if (!Number.isFinite(ms)) return '';
  const s = (Date.now() - ms) / 1000;
  if (s < 60) return t('time.justNow');
  const m = s / 60;
  if (m < 60) return t('time.minutes', { n: Math.round(m) });
  const h = m / 60;
  if (h < 24) return t('time.hours', { n: Math.round(h) });
  const d = h / 24;
  if (d < 30) return t('time.days', { n: Math.round(d) });
  return new Date(ms).toLocaleDateString(locale(), { day: 'numeric', month: 'short' });
}
const fmtK = (n) => (n == null ? '-' : n >= 1000 ? `${(n / 1000).toFixed(n >= 10000 ? 0 : 1)}k` : `${n}`);

const ICON = {
  nuke: '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="2"/><path d="M17.25 21.09A10.5 10.5 0 0 1 6.75 21.09L10.4 14.77A3.2 3.2 0 0 0 13.6 14.77Z"/><path d="M1.5 12A10.5 10.5 0 0 1 6.75 2.91L10.4 9.23A3.2 3.2 0 0 0 8.8 12Z"/><path d="M17.25 2.91A10.5 10.5 0 0 1 22.5 12L15.2 12A3.2 3.2 0 0 0 13.6 9.23Z"/></svg>',
  code: '<svg viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="m16 18 6-6-6-6M8 6l-6 6 6 6"/></svg>',
  gh: '<svg viewBox="0 0 16 16" aria-hidden="true"><path fill="currentColor" d="M8 0a8 8 0 0 0-2.5 15.6c.4 0 .5-.2.5-.4v-1.5c-2.2.5-2.7-1-2.7-1-.4-.9-.9-1.2-.9-1.2-.7-.5.1-.5.1-.5.8.1 1.2.8 1.2.8.7 1.3 1.9.9 2.4.7 0-.5.3-.9.5-1.1-1.8-.2-3.6-.9-3.6-4 0-.9.3-1.6.8-2.1-.1-.2-.4-1 .1-2.1 0 0 .7-.2 2.2.8a7.5 7.5 0 0 1 4 0c1.5-1 2.2-.8 2.2-.8.4 1.1.2 1.9.1 2.1.5.6.8 1.3.8 2.1 0 3.1-1.9 3.8-3.6 4 .3.3.6.8.6 1.5v2.2c0 .2.1.5.6.4A8 8 0 0 0 8 0Z"/></svg>',
};

// The race's "Runs on" filter (owner, 2026-12-01): one card brand and one system at most, remembered on this
// browser so a visitor picks their PC once.
const RUNS_ON = { gpu: ['AMD', 'NVIDIA'], os: ['Windows', 'Linux'] };
const RUNS_ON_KEY = 'pw-runs-on';
const savedRunsOn = (() => {
  try {
    const s = JSON.parse(localStorage.getItem(RUNS_ON_KEY)) || {};
    return { gpu: RUNS_ON.gpu.includes(s.gpu) ? s.gpu : '', os: RUNS_ON.os.includes(s.os) ? s.os : '' };
  } catch { return { gpu: '', os: '' }; }
})();
const state = { data: null, lab: [], sort: 'score', rt: '', ...savedRunsOn };

// The sponsor placements (sponsor.js) load on their own, after the translations: if a blocker or a network error
// stops the file, or it throws, the rest of the page carries on without them. A static import would take the
// whole page down with it. The deploy stamps only static imports, so this reuses app.js's own ?v= stamp; that
// keeps sponsor.js's import of i18n.js on the same URL, and so on the same, already-loaded translations.
function loadSponsor() {
  import(`./sponsor.js${new URL(import.meta.url).search}`)
    .then((m) => m.renderSponsor({ t, getLang, locale }))
    .catch((err) => console.warn('Sponsor placements skipped:', err));
}

async function main() {
  // The pinned message is optional: it loads alongside and never holds up or breaks the page.
  const pinned = fetch(`data/pinned.json?ts=${Math.floor(Date.now() / 6e4)}`, { cache: 'no-cache' })
    .then((r) => (r.ok ? r.json() : null)).catch(() => null);
  // PortWatch Lab's scores (data/community.json, rewritten about every 15 minutes by the Lab's scoring run) drive the main
  // bar and the race. If the file can't be read, both show "collecting data" and the rest of the page carries on.
  const community = fetch(`data/community.json?ts=${Math.floor(Date.now() / 6e4)}`, { cache: 'no-cache' })
    .then((r) => (r.ok ? r.json() : null)).catch(() => null);
  // Translations load alongside the data; initI18n never throws and falls back to English.
  const [res, c] = await Promise.all([
    fetch(`data/tracker.json?ts=${Math.floor(Date.now() / 6e4)}`, { cache: 'no-cache' }),
    community,
    initI18n(),
  ]);
  loadSponsor();
  const data = await res.json();
  state.data = data;
  for (const e of data.efforts) Object.assign(e, { _s: scoreEffort(e) });
  state.lab = labBuilds(c);

  renderMeta(data);
  renderHeroArt(data.site || {});
  startCountdown(data.exe || {});
  pinned.then((p) => fillPinned($('#pinned'), p, { ago, when: (iso) => new Date(iso).toLocaleString(locale()) }));
  renderOverall(c);
  renderTeamBars(data.teamBars || []);
  renderChanges(data.changes || []);
  renderRace();
  renderNews(data.news || []);
  renderWatchlist(data);
  renderTools(data.tools || []);
  renderMethod();
  bindControls();
  bindFolds();
  observeBars();
  trackView('/').then(watchViewers); // afterwards, so this visitor is in the count
}

/* ---------- Meta & hero ---------- */
function renderMeta(data) {
  $('#nav-updated').textContent = t('nav.updated', { ago: ago(data.updated) });
  $('#nav-updated').title = new Date(data.updated).toLocaleString(locale());
  const sc = data.scout || {};
  $('#scout-status').textContent = sc.lastRun
    ? `${t('footer.scoutRun', { ago: ago(sc.lastRun) })}${sc.lastSummary ? `: ${sc.lastSummary}` : ''}`
    : t('inbox.every');
  window.addEventListener('scroll', () => $('#nav').classList.toggle('is-scrolled', window.scrollY > 8), { passive: true });
}

function renderHeroArt(site) {
  if (!site.heroImage) return;
  const img = new Image();
  img.onload = () => {
    $('#hero-photo').style.backgroundImage = `url("${encodeURI(site.heroImage)}")`;
    $('#top').classList.add('has-photo');
    if (site.heroCredit) $('#art-credit').textContent = site.heroCredit;
  };
  img.src = site.heroImage;
}

/* ---------- Live viewers ----------
   Read on load, then every 5 minutes from visible tabs only: the free backend plan has tight egress, log and
   realtime-connection limits, so don't poll faster or hold a connection open. */
const LIVE_REFRESH_MS = 5 * 60_000;
function watchViewers() {
  const pill = $('#watching');
  let last = 0;
  const refresh = async () => {
    if (document.hidden) return;
    last = Date.now();
    const n = await getLiveViewers();
    pill.hidden = n === null;
    if (n !== null) pill.textContent = t('hero.watching', { n: n.toLocaleString(locale()) });
  };
  refresh();
  setInterval(refresh, LIVE_REFRESH_MS);
  document.addEventListener('visibilitychange', () => { if (Date.now() - last >= LIVE_REFRESH_MS) refresh(); });
}

/* ---------- Countdown ---------- */
function startCountdown(exe) {
  const box = $('#countdown');
  const by = exe.by ? t('cd.dropBy', { by: exe.by }) : t('cd.drop');
  const released = exe.status === 'released' && exe.releasedAt;
  const target = Date.parse(released ? exe.releasedAt : exe.expectedAt || `${exe.expected}T00:00:00Z`);
  const dayFmt = new Intl.DateTimeFormat(locale(), { weekday: 'short', day: 'numeric', month: 'short' });
  const timeFmt = new Intl.DateTimeFormat(locale(), { hour: '2-digit', minute: '2-digit', timeZoneName: 'short' });

  $('#cd-title').textContent = released ? t('cd.released') : by;
  const src = exe.source ? ` · <a href="${esc(safeHttp(exe.source))}" target="_blank" rel="noopener">${esc(t('cd.source'))}</a>` : '';
  if (!Number.isFinite(target)) {
    $('#cd-status').textContent = t('cd.noDate');
    return;
  }
  if (released) {
    box.classList.add('is-released');
    $('#cd-foot').innerHTML = `${esc(t('cd.outSince', { day: dayFmt.format(target), time: timeFmt.format(target) }))}${src}`;
  } else {
    const when = exe.timeAnnounced ? `${dayFmt.format(target)}, ${timeFmt.format(target)}` : t('cd.noTime', { day: dayFmt.format(target) });
    $('#cd-foot').innerHTML = `${esc(t('cd.expected', { when }))}${src}`;
  }

  const pad = (n) => String(n).padStart(2, '0');
  const tick = () => {
    let diff = released ? Date.now() - target : target - Date.now();
    const due = !released && diff <= 0;
    if (due) diff = 0;
    const d = Math.floor(diff / 864e5);
    const h = Math.floor((diff % 864e5) / 36e5);
    const m = Math.floor((diff % 36e5) / 6e4);
    const s = Math.floor((diff % 6e4) / 1e3);
    $('#cd-d').textContent = pad(d);
    $('#cd-h').textContent = pad(h);
    $('#cd-m').textContent = pad(m);
    $('#cd-s').textContent = pad(s);
    box.classList.toggle('is-due', due);
    let status;
    if (released) status = t('cd.sinceRelease');
    else if (!due) status = t('cd.left');
    else {
      const late = (Date.now() - target) / 36e5;
      status = late < 24 ? t('cd.dueNow') : t('cd.overdue', { d: Math.floor(late / 24), h: Math.floor(late % 24) });
    }
    $('#cd-status').textContent = status;
  };
  tick();
  setInterval(tick, 1000);
}

/* ---------- PortWatch Lab: the scores behind the main bar and the race ----------
   Since 2026-11-30 (owner's call: the Lab's trial is over) the headline and the race come from PortWatch Lab:
   data/community.json, rewritten about every 15 minutes by the Lab's scoring run from testers' reports at 1440p upscaled to
   4K with no frame generation. The Lab squeezes the site's ladder into 0-30% (Playable at LADDER_SHARE), then
   frame rate, graphical fidelity and memory use fill the rest. tracker.json's hand-set scores still drive the
   watchlist. The private builds' section under the race was taken down on 2026-12-01 (owner's call). */
const LAB_SCALE = LADDER_SHARE / 50; // the site's ladder puts Playable at 50%
const labAt = (m) => (m.key === 'complete' ? 100 : Math.round(m.at * LAB_SCALE * 10) / 10);
const LAB_TRACK_KEYS = ['perf', 'render', 'memory'];
const LAB_STEPS = ['loads', 'boots', 'menu', 'world', 'playable'];

// modeCounts (lab-engine.js): a ray-tracing mode's score counts once it has LAB_MIN_TESTERS testers and every
// part of it is measured. Builds with no such mode wait in the list under the race, where a report on a build
// short of testers earns the most points.
const LAB_MODES = ['on', 'off'];
// How a report's points fall as a build's testers rise (testerPoints), for the points badges' tooltips.
const labCurve = () => ({ max: POINTS.newBuild, min: LAB_MIN_TESTERS, mid: testerPoints(LAB_ENOUGH_TESTERS), enough: LAB_ENOUGH_TESTERS, floor: POINTS.floor, shot: POINTS.screenshot });
// A known issue staff confirmed with the build's team (LAB_NOTICES), as a yellow note on its card.
const labNoticeHtml = (b) => {
  const n = labNotice(b.id, getLang());
  return n ? `<p class="lab-notice" role="note">${esc(n.text)}</p>` : '';
};

// Open builds only (a build on hold after two flags drops out). `effort` is the tracker entry for the same
// project, when there is one, for its avatar.
function labBuilds(c) {
  // Builds taken off GitHub (tracker.json `nukedBuilds`) leave the race and the bar at once, before the Lab's
  // next scoring run drops them from community.json; renderRace shows them at the bottom instead.
  const nuked = new Set((state.data.nukedBuilds || []).map((n) => n.lab).filter(Boolean));
  return Object.entries(c?.builds || {})
    .filter(([id, b]) => (b.status ?? 'testing') === 'testing' && !nuked.has(id))
    .map(([id, b]) => ({ ...b, id, name: b.name || id, effort: state.data.efforts.find((e) => e.id === b.effortId) || null }));
}

// One build in one ray-tracing mode, with `testers` counting that mode only. community.json's main entry is
// the build's better-scoring mode (`rt`); `modes` has both in full from the 2026-11-30 scoring runs on, and
// only score, testers, fps and fidelity before that (`short`: the card leaves out what it doesn't know).
function modeView(b, mode) {
  const m = b.modes?.[mode];
  if (b.rt === mode) return { ...b, testers: m?.testers ?? b.testers };
  if (!(m?.testers > 0)) return null;
  if (m.lab) return { ...b, ...m, rt: mode };
  const playable = m.score >= LADDER_SHARE;
  return {
    ...b, rt: mode, short: true, testers: m.testers, withEvidence: null, byVendor: {}, burst: false,
    gta: { fps: m.fps, render: m.render }, lab: { score: m.score, reached: playable ? 'playable' : null, playable },
  };
}
const byLabScore = (a, b) => b.lab.score - a.lab.score || b.testers - a.testers;
// The race in one mode ('' = each build in its better mode that counts, modeCounts): ranked builds, and the
// rest waiting, in the Lab page's order: the most points a report earns first, then the best score so far
// (owner, 2026-12-01: the most promising untested builds get testers first), then closest to counting (fewest
// reports to go, then most testers).
function labViews(mode = '') {
  const ranked = [], waiting = [];
  for (const b of state.lab) {
    const views = (mode ? [mode] : LAB_MODES).map((m) => modeView(b, m)).filter((v) => Number.isFinite(v?.lab?.score));
    const best = views.filter((v) => modeCounts(b, v.rt)).sort(byLabScore)[0];
    if (best) ranked.push(best);
    // `entry`: the build as community.json has it, for the per-mode counts (rt and testers are this list's own here).
    // `topScore`: its best score in the modes shown, -1 with none yet.
    else waiting.push({ ...b, rt: mode || null, testers: Math.max(0, ...views.map((v) => v.testers)), toGo: modeToGo(b, mode), topScore: Math.max(-1, ...views.map((v) => v.lab.score)), entry: b });
  }
  const earn = new Map(waiting.map((w) => [w.id, labWaitingEarn(w).n]));
  return {
    ranked: ranked.sort(byLabScore),
    waiting: waiting.sort((a, b) => earn.get(b.id) - earn.get(a.id) || b.topScore - a.topScore || a.toGo - b.toGo || b.testers - a.testers || a.name.localeCompare(b.name)),
  };
}
const labUrl = (b) => (REPO_RE.test(b.repo || '') ? `https://github.com/${b.repo}` : HOST_REPO_RE.test(b.repo || '') ? `https://${b.repo}` : '');
const labAvatar = (b) => (b.effort ? effortAvatar(b.effort) : avatar(b.repo));
const labHash = (b) => encodeURIComponent(b.id);
const labRt = (b) => (b.rt ? t('lab.rt', { mode: t(b.rt === 'on' ? 'lab.rtOn' : 'lab.rtOff') }) : '');
// The furthest step most testers confirm, as on the Lab's own cards.
const labStep = (b) => [...LAB_STEPS].reverse().find((k) => (+b.gta?.[k] || 0) >= 1) || null;

/* ---------- Overall ---------- */
function renderOverall(c) {
  const { ranked } = labViews();
  const top = ranked[0];
  const score = top ? top.lab.score : 0;
  $('#overall').classList.toggle('is-empty', !top);
  if (top) animateNumber($('#ov-score'), score);
  else $('#ov-score').textContent = '–';
  $('#ov-leader').innerHTML = top
    ? `${esc(t('ov.leader'))} <a href="#lab-${esc(labHash(top))}">${esc(top.name)}</a> ${labUrl(top) ? `${esc(t('ov.byOwner', { owner: owner(top.repo) }))} ` : ''}${top.rt ? `<span class="lab-rt">${esc(labRt(top))}</span> ` : ''}${esc(top.lab.reached === 'groundwork' ? t('ov.stillGroundwork') : t('ov.reached', { label: msLabel(top.lab.reached) }))}`
    : esc(t('lab.empty'));
  const reachedIdx = (b) => Math.max(0, MILESTONES.findIndex((m) => m.key === b.lab.reached));
  const furthestIdx = ranked.length ? Math.max(...ranked.map(reachedIdx)) : -1;
  const furthest = MILESTONES[furthestIdx];
  const top3 = ranked.slice(0, 3);
  $('#ov-stage').textContent = furthest ? msLabel(furthest.key) : '-';
  $('#ov-top3').textContent = top3.length ? `${pct(top3.reduce((s, b) => s + b.lab.score, 0) / top3.length)}%` : '-';
  $('#ov-testers').textContent = c?.totals?.testers != null ? c.totals.testers.toLocaleString(locale()) : '-';
  $('#ov-builds').textContent = `${ranked.length}`;

  // "Does GTA VI run on PC yet?": not until someone can play it; mostly once it plays well; yes when it's complete.
  const answer = furthest?.key === 'complete' ? 'yes' : score >= 75 ? 'mostly' : furthest?.key === 'playable' ? 'sortOf' : 'notYet';
  $('#answer').textContent = t(`answer.${answer}`);

  // Ticks + labels. The Lab starts at "Exe runs": it doesn't score groundwork.
  const steps = MILESTONES.filter((m) => m.key !== 'groundwork');
  $('#mega-ticks').innerHTML = steps.slice(0, -1).map((m) => `<i style="left:${labAt(m)}%"></i>`).join('');
  $('#mega-labels').innerHTML = steps.map((m) => {
    const i = MILESTONES.indexOf(m);
    const cls = i <= furthestIdx ? 'is-reached' : i === furthestIdx + 1 ? 'is-next' : '';
    return `<div class="mega-label ${cls}" style="left:${labAt(m)}%" data-tip="${esc(msDesc(m))}" data-tip-title="${esc(msLabel(m.key))}"><b>${labAt(m)}%</b><span class="dot"></span>${esc(msLabel(m.key))}</div>`;
  }).join('') +
    // Between Playable and Complete there's no single next step: the three tracks fill it side by side.
    `<p class="mega-zone" data-tip="${esc(t('labTrack.zoneTip'))}" data-tip-title="${esc(t('labTrack.zoneTitle'))}">${LAB_TRACK_KEYS.map((k) => esc(t(`labTrack.${k}`))).join(' · ')}</p>`;
  $('#mega-fill').dataset.width = score;
  $('#ov-foot').innerHTML = `
    <span class="lab-rule">${esc(t('lab.rule'))}</span>
    ${c?.totals?.reports ? `<span class="lab-note">${esc(t('ov.labFoot', { n: c.totals.reports.toLocaleString(locale()) }))}</span>` : ''}
    <span class="lab-links"><a class="lab-cta" href="lab/">${esc(t('lab.join'))} <span aria-hidden="true">→</span></a></span>`;

  const draw = () => { drawMarkers(ranked.slice(0, 6), top); layoutMegaLabels(); };
  draw();
  document.fonts?.ready.then(draw); // Inter swaps in after first paint and changes label widths
  let raf;
  window.addEventListener('resize', () => { cancelAnimationFrame(raf); raf = requestAnimationFrame(draw); });
}

// Avatars sit in one row above the bar, spread apart so they never overlap,
// with a curved leader line down to each build's true position.
function drawMarkers(builds, leader) {
  const box = $('#mega-markers');
  const W = box.clientWidth;
  const H = box.clientHeight;
  if (!W) return;
  const GAP = 42;
  const items = builds.map((b) => ({ b, x: (b.lab.score / 100) * W })).sort((a, b) => a.x - b.x);
  items.forEach((it, i) => { it.a = i ? Math.max(it.x, items[i - 1].a + GAP) : it.x; });
  const shift = items.reduce((s, it) => s + (it.x - it.a), 0) / Math.max(1, items.length);
  items.forEach((it, i) => {
    it.a += shift;
    it.a = Math.max(18, i ? Math.max(it.a, items[i - 1].a + GAP) : it.a);
  });
  const overflow = items.length ? items[items.length - 1].a - (W - 18) : 0;
  if (overflow > 0) items.forEach((it) => { it.a -= overflow; });

  const avatarY = H - 66;
  const lines = items.map((it) => {
    const y0 = avatarY + 32;
    const lead = it.b === leader;
    return `<path d="M${it.a} ${y0} C ${it.a} ${y0 + 18}, ${it.x} ${H - 18}, ${it.x} ${H}" fill="none" stroke="${lead ? 'var(--lab-accent)' : 'var(--line-2)'}" stroke-width="1.6"/>
            <circle cx="${it.x}" cy="${H - 1}" r="3" fill="${lead ? 'var(--lab-accent)' : 'var(--faint)'}"/>`;
  }).join('');
  box.innerHTML = `<svg width="${W}" height="${H}" style="position:absolute;inset:0;overflow:visible" aria-hidden="true">${lines}</svg>` +
    items.map((it, i) => {
      const b = it.b;
      const src = labAvatar(b);
      const face = src ? `<img src="${esc(src)}" alt="" loading="lazy" data-fallback="${esc(b.name.slice(0, 2))}">` : `<span class="mk-fallback">${esc(b.name.slice(0, 2))}</span>`;
      const tip = [msLabel(b.lab.reached), labRt(b), tn('lab.testers', b.testers)].filter(Boolean).join(' · ');
      return `<a class="marker ${b === leader ? 'is-leader' : ''}" href="#lab-${esc(labHash(b))}" style="left:${it.a}px;bottom:${H - avatarY - 32}px;--i:${i}"
                data-tip-title="${esc(b.name)} · ${pct(b.lab.score)}%" data-tip="${esc(tip)}">
                <span class="mk-name">${esc(b.name)} · ${pct(b.lab.score)}%</span>
                ${face}
              </a>`;
    }).join('');
}

// Milestone labels sit under their ticks, 10% apart up to Playable. When neighbours would touch
// (phones, longer translations), they're dealt into the fewest rows that keep every row clear:
// 1-2-1-2, then 1-2-3-1-2-3 and so on, so each row still reads left to right.
function layoutMegaLabels() {
  const box = $('#mega-labels');
  const labels = [...box.querySelectorAll('.mega-label')];
  if (!labels.length || !box.clientWidth) return;
  labels.forEach((l) => { l.style.top = '0px'; });
  const span = (el) => { const r = el.getBoundingClientRect(); return [r.left, r.right]; };
  const spans = labels.map(span);
  // The track names between Playable and Complete share the first row (hidden on phones).
  // Their CSS already stops short of Complete, so only the steps up to Playable are checked against them.
  const zone = box.querySelector('.mega-zone');
  const zoneSpan = zone && zone.getClientRects().length ? span(zone) : null;
  const last = labels.length - 1;
  const GAP = 10;
  const clear = (a, b) => a[1] + GAP <= b[0] || b[1] + GAP <= a[0];
  const fits = (rows) => spans.every((a, i) =>
    (i % rows || i === last || !zoneSpan || clear(a, zoneSpan)) &&
    spans.every((b, j) => j <= i || (j - i) % rows || clear(a, b)));
  let rows = 1;
  while (rows < labels.length && !fits(rows)) rows++;
  const h = Math.max(...labels.map((l) => l.offsetHeight));
  const step = h + 6;
  labels.forEach((l, i) => { l.style.top = `${(i % rows) * step}px`; });
  box.style.height = `${(rows - 1) * step + h + 14}px`;
}

/* ---------- Team bars ----------
   A team tracked on its own goals rather than on the race's scale (owner's call, 2026-11-28: Whiplash).
   Its score is its parts' progress, weighted; it isn't ranked and doesn't count in the headline.
   Each card is a <details>, so it starts collapsed and opens without any script. */
const weightOf = (part) => Math.max(0, +part.weight || 0);
// A part is a `value` from 0 to 1, or a `current` reading against a `target` (17 of 30 fps), capped at the target.
const hasTarget = (part) => +part.target > 0;
const partValue = (part) => Math.max(0, Math.min(1, hasTarget(part) ? (+part.current || 0) / part.target : +part.value || 0));
function teamScore(parts) {
  const total = parts.reduce((s, p) => s + weightOf(p), 0);
  return total ? (parts.reduce((s, p) => s + partValue(p) * weightOf(p), 0) / total) * 100 : 0;
}

function renderTeamBars(teams) {
  const list = teams.filter((tm) => tm.name && tm.parts?.length);
  const box = $('#team-bars');
  box.hidden = !list.length;
  box.innerHTML = list.map(teamCard).join('');
}

function teamCard(tm) {
  const score = teamScore(tm.parts);
  const total = tm.parts.reduce((s, p) => s + weightOf(p), 0);
  const src = /^assets\/img\/[\w/.-]+$/.test(tm.avatar || '') ? tm.avatar : '';
  const parts = tm.parts.map((p) => {
    const v = partValue(p) * 100;
    const shown = hasTarget(p) ? `${pct(+p.current || 0)} / ${pct(+p.target)}${p.unit ? ` ${p.unit}` : ''}` : `${pct(v)}%`;
    return `<div class="team-part">
      <p class="tp-head"><b>${esc(p.label)}</b>${total ? `<span>${esc(t('team.counts', { n: Math.round((weightOf(p) / total) * 100) }))}</span>` : ''}<b class="tp-val">${esc(shown)}</b></p>
      <div class="bar-track"><div class="bar-fill" data-width="${v}"></div></div>
      ${p.note ? `<p class="tp-note">${esc(p.note)}</p>` : ''}
    </div>`;
  }).join('');
  return `
  <details class="team card" id="team-${esc(tm.id)}">
    <summary class="team-head">
      ${src ? `<img class="team-avatar" src="${esc(src)}" alt="" loading="lazy" data-hide-on-error>` : `<span class="team-avatar" aria-hidden="true">${esc(tm.name.slice(0, 2))}</span>`}
      <span class="team-title">
        <span class="kicker">${esc(t('team.kicker'))}</span>
        <span class="team-name">${esc(tm.name)}${tm.access ? `<span class="team-private"><span class="pb-lock" aria-hidden="true"></span>${esc(t('effort.privateBadge'))}</span>` : ''}</span>
      </span>
      <span class="bar-track" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${Math.round(score)}" aria-label="${esc(t('team.barLabel', { name: tm.name }))}"><span class="bar-fill" data-width="${score}"></span></span>
      <span class="team-score">${pct(score)}<small>%</small></span>
      <span class="team-toggle"><span class="team-show">${esc(t('effort.details'))}</span><span class="team-hide">${esc(t('effort.hideDetails'))}</span></span>
    </summary>
    <div class="team-body">
      ${tm.summary ? `<p class="team-summary">${esc(tm.summary)}</p>` : ''}
      <div class="team-parts">${parts}</div>
      ${tm.goals?.length ? `<h4 class="team-goals-title">${esc(t('team.goals'))}</h4><ul class="team-goals">${tm.goals.map((g) => `<li>${esc(g)}</li>`).join('')}</ul>` : ''}
      ${tm.later ? `<p class="team-later"><b>${esc(t('team.later'))}</b> ${esc(tm.later)}</p>` : ''}
      ${tm.access ? `<p class="team-access"><span class="pb-lock" aria-hidden="true"></span>${esc(tm.access)}</p>` : ''}
      ${tm.updatedAt ? `<p class="team-foot">${esc(t('team.updated', { date: fmtDay(tm.updatedAt) }))}</p>` : ''}
    </div>
  </details>`;
}

/* ---------- Changes ---------- */
function renderChanges(changes) {
  const list = $('#changes-list');
  const items = [...changes].reverse().slice(0, 12);
  if (!items.length) { $('#changes').hidden = true; return; }
  const cls = { up: 'ck-up', down: 'ck-down', flag: 'ck-flag', new: 'ck-new', removed: 'ck-down', claim: 'ck-flag' };
  list.innerHTML = items.map((c) => `<li><span class="ck ${cls[c.kind] || ''}"></span><time>${esc(new Date(`${c.date}T12:00:00Z`).toLocaleDateString(locale(), { day: 'numeric', month: 'short' }))}</time><span>${esc(c.text)}</span></li>`).join('');
}

/* ---------- Graphics-card tags ---------- */
// The graphics cards a build has been run on (`gpu`: ["AMD"], ["NVIDIA"] or both, main one first),
// from its README's test machine or the owner's report. Left off when nobody has said.
// "Mac" means it runs on a Mac (Apple's own graphics).
const GPU_CLASS = { AMD: 'tag-amd', NVIDIA: 'tag-nvidia', Intel: 'tag-intel', Mac: 'tag-mac' };
const gpuTitle = (v) => (v === 'Mac' ? t('effort.macTitle') : t('effort.gpuTitle', { v }));
const gpuTags = (e) => (Array.isArray(e.gpu) ? e.gpu : []).filter((v) => GPU_CLASS[v])
  .map((v) => `<span class="tag ${GPU_CLASS[v]}" title="${esc(gpuTitle(v))}">${esc(v)}</span>`).join('');

/* ---------- Race ----------
   The builds open for testing in PortWatch Lab, ranked by their community-tested score, as on the Lab's own
   cards. The ray-tracing chips show each build in its better mode, or only with RT on or off. Builds whose mode
   doesn't count yet (LAB_MIN_TESTERS testers and every part measured: modeCounts) follow them, unranked, with the
   points a report on them earns (the owner had them first for an evening on 2026-11-30, then moved them back
   under the race). Build names and repos come from Lab
   nominations (untrusted), so they're escaped and their links are nofollow. */
const LAB_SORTS = {
  score: byLabScore,
  testers: (a, b) => b.testers - a.testers || byLabScore(a, b),
  fps: (a, b) => (b.gta?.fps ?? -1) - (a.gta?.fps ?? -1) || byLabScore(a, b),
};

// The main page's race shows the first 10 cards in the picked sort (owner, 2026-12-03); the Lab page lists them all.
const RACE_MAX = 10;

function renderRace() {
  const { ranked, waiting } = labViews(state.rt);
  // "Runs on": only builds whose labels say they run on the picked brand and system. Ranks stay the race's own.
  const picked = [state.gpu, state.os].filter(Boolean);
  const fits = (b) => picked.every((name) => labRunsOn(labEntry(b), b.id, name));
  const list = ranked.filter(fits).sort(LAB_SORTS[state.sort] || byLabScore);
  const wait = waiting.filter(fits);
  const empty = picked.length
    ? `<li class="empty">${esc(t('race.emptyRunsOn', { what: picked.join(' + '), n: LAB_GPU_MIN_REPORTS }))} <button class="runs-on-clear" type="button" data-runs-on-clear>${esc(t('race.showAll'))}</button></li>`
    : `<li class="empty">${esc(t('race.emptyMeasured', { n: LAB_MIN_TESTERS }))}</li>`;
  const more = list.length > RACE_MAX
    ? `<li class="race-more"><a class="lab-btn" href="lab/#builds">${esc(t('race.more', { n: list.length }))}</a></li>` : '';
  $('#race-list').innerHTML = (list.slice(0, RACE_MAX).map((v) => labCard(v, ranked.indexOf(v) + 1)).join('') || empty) + more +
    (wait.length ? labWaiting(wait) : '') + labNuked(state.data.nukedBuilds || []);
  observeBars();
}

// Builds taken off GitHub (tracker.json `nukedBuilds`, owner's call 2026-12-01), greyed at the bottom of the race
// for the record: no rank, no reports. `last` is the Lab result when the build was taken down, and its score
// shows only if the build was on the bar then (a waiting build's score is missing parts). Each one links the
// DMCA notice or the article about its removal. Before the race switched to Lab scores (2026-11-30) this was
// the `nuked.show` card on tracker efforts (Belobug, AvatarManz), which `nukedBuilds` carries on.
function labNuked(list) {
  const rows = list.filter((n) => n && n.name);
  if (!rows.length) return '';
  const day = (d) => (/^\d{4}-\d{2}-\d{2}$/.test(d || '') ? new Date(`${d}T12:00:00Z`).toLocaleDateString(locale(), { day: 'numeric', month: 'short', timeZone: 'UTC' }) : '');
  return `<li class="lab-nuked">
    <p class="lab-nuked-title">${ICON.nuke}<span>${esc(t('nuked.title'))}</span></p>
    <p class="lab-nuked-sub">${esc(t('nuked.sub'))}</p>
    <ul>${rows.map((n) => {
      const effort = n.effort ? state.data.efforts.find((e) => e.id === n.effort) : null;
      const src = effort?.avatar ? effortAvatar(effort) : avatar(n.repo);
      const when = day(n.at);
      const cause = n.cause === 'tos' ? 'tos' : 'dmca';
      const causeTip = t(cause === 'tos' ? 'nuked.tosTip' : 'nuked.dmcaTip', { date: when });
      const link = /^https:\/\/[^\s"'<>]+$/.test(n.url || '') ? n.url : '';
      const L = n.last || {};
      const scored = Number.isFinite(L.score);
      const mode = L.rt ? t(L.rt === 'on' ? 'lab.rtOn' : 'lab.rtOff') : '';
      return `<li id="nuked-${esc(n.lab || n.effort || '')}">
        <span class="ln-mark" title="${esc(causeTip)}">${ICON.nuke}</span>
        ${src ? `<img class="e-avatar" src="${esc(src)}" alt="" loading="lazy" data-hide-on-error>` : `<span class="pb-avatar" aria-hidden="true">${esc(n.name.slice(0, 2))}</span>`}
        <span class="ln-name"><b>${esc(n.name)}</b>${REPO_RE.test(n.repo || '') ? `<small>${esc(n.repo)}</small>` : ''}</span>
        ${scored ? `<span class="ln-score" title="${esc(t('nuked.lastTip', { mode, n: L.testers ?? 0 }))}"><b>${pct(L.score)}<span>%</span></b><small>${esc(t('nuked.last'))}</small></span>` : ''}
        <span class="ln-tags">
          ${L.testers ? `<span class="tag" title="${esc(t('nuked.testersTip'))}">${esc(tn('lab.testers', L.testers))}</span>` : ''}
          ${link ? `<a class="tag ln-cause" href="${esc(link)}" target="_blank" rel="noopener" title="${esc(causeTip)}">${esc(t(cause === 'tos' ? 'nuked.tos' : 'nuked.dmca'))}</a>` : `<span class="tag ln-cause" title="${esc(causeTip)}">${esc(t(cause === 'tos' ? 'nuked.tos' : 'nuked.dmca'))}</span>`}
          ${when ? `<time class="ln-when" datetime="${esc(n.at)}">${esc(when)}</time>` : ''}
        </span>
      </li>`;
    }).join('')}</ul>
  </li>`;
}

// The systems and graphics-card brands a build runs on, from testers' reports (labSystems and labGpus in
// lab-engine.js): a chip for each one that runs it, struck through where it runs badly; the figures are in the
// tooltips. Worked out from the whole build (both RT modes), so they're the same whichever RT chip is picked.
// Until 2026-12-01 the cards listed every brand with its frame rate in the card's mode ("NVIDIA · 9.2 fps"),
// whether it ran well or not, and only LAB_PLATFORMS' builds had a system label.
const labEntry = (b) => b.entry || state.lab.find((x) => x.id === b.id) || b;
function labRunsTags(b) {
  const entry = labEntry(b);
  const chip = (c, few, keys, cls, mark = '') => {
    const note = few.map((v) => t(keys.few, { v })).join(' ');
    const mode = c.mode ? labRt({ rt: c.mode }) : '';
    const tip = c.only ? t('labCard.platformOnly', { name: c.name })
      : c.assumed ? t('labOs.assumed', { v: c.name, n: LAB_GPU_MIN_REPORTS })
      : c.works ? t(keys.works, { v: c.name, fps: c.fps, mode, n: c.reports })
      : t(keys.poor, { v: c.name, fps: c.fps, mode, n: c.reports, best: c.best.fps, bestV: c.best.name });
    return `<span class="tag ${cls}${c.works ? '' : ' is-poor'}" title="${esc(note ? `${tip}. ${note}` : `${tip}.`)}">${mark}${mark ? `<span>${esc(c.name)}</span>` : esc(c.name)}</span>`;
  };
  const os = labSystems(entry, b.id), gpu = labGpus(entry);
  return os.cards.map((c) => chip(c, os.few, { works: 'labOs.works', poor: 'labOs.poor', few: 'labOs.few' }, 'tag-plat', labSystemMark(c.name))).join('')
    + gpu.cards.map((c) => chip(c, gpu.few, { works: 'labGpu.works', poor: 'labGpu.poor', few: 'labGpu.few' }, GPU_CLASS[c.name])).join('');
}

// One build in one mode (modeView). A `short` view has only score, testers, fps and fidelity, so its card
// leaves out the steps and the three tracks.
function labCard(b, rank) {
  const L = b.lab;
  const url = labUrl(b);
  const src = labAvatar(b);
  const ticks = MILESTONES.slice(1, -1).map((m) => `<i style="left:${labAt(m)}%"></i>`).join('');
  const tags = [
    b.rt && `<span class="tag tag-rt" title="${esc(t('labCard.rtTitle'))}">${esc(labRt(b))}</span>`,
    labRunsTags(b),
    b.burst && `<span class="tag tag-stale">${esc(t('labCard.burst'))}</span>`,
  ].filter(Boolean).join('');
  const step = labStep(b);
  const facts = b.short
    ? [
      esc(tn('lab.testers', b.testers)),
      b.gta.fps != null && esc(t('labCard.fps', { n: b.gta.fps })),
      b.gta.render != null && esc(`${t('labTrack.render')} ${Math.round(b.gta.render * 100)}%`),
    ]
    : [
      esc(tn('labCard.testers', b.testers, { e: b.withEvidence ?? 0 })),
      `${esc(t('labCard.furthest'))} <b>${esc(step ? msLabel(step) : t('labCard.noStep'))}</b>${b.worksShare ? ` ${esc(t('labCard.share', { p: `${Math.round(b.worksShare * 100)}%` }))}` : ''}`,
      b.crashesPerHour != null && esc(t('labCard.crashes', { n: b.crashesPerHour })),
    ];
  // What a report in this card's RT mode earns now, and the other mode's when that pays more (unless a known
  // issue is about that mode: no sending testers to it for points).
  const pts = testerPoints(b.testers);
  const otherMode = b.rt === 'on' ? 'off' : 'on';
  const otherPts = testerPoints(b.modes?.[otherMode]?.testers || 0);
  const otherFlagged = labNotice(b.id)?.mode === otherMode;
  const modeName = (m) => t(m === 'on' ? 'lab.rtOn' : 'lab.rtOff');
  const ptsTip = [t('labCard.pointsTip', { ...labCurve(), mode: modeName(b.rt) }), otherPts > pts && !otherFlagged && t('labCard.pointsOther', { n: otherPts, mode: modeName(otherMode) })].filter(Boolean).join(' ');
  return `
  <li class="effort lab-effort ${rank <= 3 ? 'is-top' : ''}" id="lab-${esc(b.id)}">
    <div class="e-rank">${rank}</div>
    <div class="e-main">
      <div class="e-top">
        ${src ? `<img class="e-avatar" src="${esc(src)}" alt="" loading="lazy" data-hide-on-error>` : `<span class="pb-avatar" aria-hidden="true">${esc(b.name.slice(0, 2))}</span>`}
        <div class="e-title">
          <h3>${url ? `<a href="${esc(url)}" target="_blank" rel="noopener nofollow">${esc(b.name)}</a>` : esc(b.name)}</h3>
          ${url ? `<p class="e-by">${esc(b.repo)}</p>` : ''}
        </div>
        <div class="e-score"><b>${pct(L.score)}<span>%</span></b>${L.reached ? `<small>${esc(msLabel(L.reached))}</small>` : ''}</div>
      </div>
      ${tags ? `<div class="tags">${tags}</div>` : ''}
      ${labNoticeHtml(b)}
      <p class="lab-facts">${facts.filter(Boolean).join(' · ')}</p>
      <div class="bar" aria-label="${esc(t('effort.progressLabel', { name: b.name, n: pct(L.score) }))}">
        <div class="bar-track"><div class="bar-fill" data-width="${L.score}"></div><div class="bar-ticks">${ticks}</div></div>
        ${b.short ? '' : `${labLadder(b)}${labTracks(b)}`}
      </div>
      <div class="e-foot">
        <a class="lab-btn is-primary" href="lab/#report/${esc(labHash(b))}">${esc(t('labCard.report'))}</a>
        <a class="lab-btn" href="lab/#stats/${esc(labHash(b))}">${esc(t('labCard.stats'))}</a>
        <span class="lab-pts" title="${esc(ptsTip)}">${esc(t('labWaiting.bonus', { n: pts }))}</span>
        <span class="spacer"></span>
        ${url ? `<a class="gh-link" href="${esc(url)}" target="_blank" rel="noopener nofollow">${repoHost(b.repo) === 'github.com' ? ICON.gh : ICON.code}${esc(hostName(repoHost(b.repo)))}</a>` : ''}
      </div>
    </div>
  </li>`;
}

// The five steps to Playable, as most testers confirm them.
function labLadder(b) {
  const st = (v) => (v >= 1 ? 'is-reached' : v > 0 ? 'is-partial' : '');
  return `<div class="ladder">${LAB_STEPS.map((k) =>
    `<span class="${st(+b.gta?.[k] || 0)}" title="${esc(msDesc(MILESTONES.find((m) => m.key === k)))}">${esc(msLabel(k))}</span>`).join('')}</div>`;
}

// Frame rate, graphical fidelity and memory use (greyed out until testers confirm it's Playable). Fidelity's
// bar shows what counts after the frame-rate rule; its text shows what testers saw.
function labTracks(b) {
  const g = b.gta || {};
  const tk = b.lab.tracks || {};
  const need = b.need || {};
  const on = b.lab.playable;
  const p = (v) => `${Math.round(v * 100)}%`;
  const over = (atLeast, text) => (atLeast ? t('labCard.over', { x: text }) : text);
  const text = {
    perf: g.fps != null ? `${t('labCard.fps', { n: g.fps })}${b.fpsRange ? ` (${b.fpsRange[0]}–${b.fpsRange[1]})` : ''}` : tn('labCard.needs', need.perf || 0),
    render: g.render != null
      ? `${p(g.render)}${tk.renderCounted < tk.render - 0.005 ? ` · ${t('labCard.counts', { p: p(tk.renderCounted), fps: FIDELITY_FULL_FPS })}` : ''}`
      : tn('labCard.needs', need.render || 0),
    memory: g.vramGb != null || g.ramGb != null
      ? [g.vramGb != null && over(b.memoryAtLeast?.vram, t('labCard.video', { n: g.vramGb })), g.ramGb != null && over(b.memoryAtLeast?.ram, t('labCard.ram', { n: g.ramGb }))].filter(Boolean).join(' · ')
      : tn('labCard.needs', need.memory || 0),
  };
  const value = { perf: tk.perf, render: tk.renderCounted ?? tk.render, memory: tk.memory };
  return `<div class="tracks is-lab${on ? '' : ' is-locked'}" ${on ? '' : `title="${esc(t('labCard.locked'))}"`}>
    ${LAB_TRACK_KEYS.map((k) => `<div class="trk" title="${esc(t(`labTrack.${k}.desc`))}">
        <span class="trk-label">${esc(t(`labTrack.${k}`))}</span>
        <span class="trk-bar"><i data-width="${on ? (value[k] || 0) * 100 : 0}"></i></span>
        <span class="trk-val">${esc(on ? text[k] : '–')}</span>
      </div>`).join('')}
  </div>`;
}

// The waiting list's small marks: each part of a score (LAB_PART_MARKS) and a tick for enough testers.
const partSvg = (d) => `<svg class="lab-part-ic" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false">${d}</svg>`;
const PART_ICON = Object.fromEntries(Object.entries(LAB_PART_MARKS).map(([k, d]) => [k, partSvg(d)]));
const CHECK_ICON = partSvg('<path d="M20 6 9 17l-5-5"/>');

// A waiting build, one row per RT mode (only the chips' mode when one is picked). A mode short of LAB_MIN_TESTERS
// shows its testers as a meter. A mode with enough testers whose score still lacks a part (modeMissing) shows a
// tick for its testers and a chip for each missing part with how many more reports measure it, never "n/25".
// The mode closest to counting (modeToGo) is outlined with how many reports it still needs, unless a known issue
// is about that mode, so testers who can choose go where a report brings the build onto the bar soonest.
// Testers split between the modes had left vesper at 20 + 22 and VIctory-xmem at 18 + 14, neither ranked (2026-12-01).
function labModeMeters(b) {
  const e = b.entry || b;
  const modes = b.rt ? [b.rt] : LAB_MODES;
  const count = (m) => modeTesters(e, m);
  const noted = labNotice(b.id)?.mode;
  const next = modes.length > 1
    ? modes.filter((m) => m !== noted && count(m) > 0).sort((x, y) => modeToGo(e, x) - modeToGo(e, y) || count(y) - count(x))[0]
    : null;
  const partName = (p) => t(`labTrack.${p.part}`);
  return `<span class="lab-modes">${modes.map((m) => {
    const n = count(m);
    const missing = modeMissing(e, m);
    const left = modeToGo(e, m);
    const mode = labRt({ rt: m });
    const toGo = m === next ? `<span class="lab-need-next" title="${esc(tn('labWaiting.toGoTip', left))}">${esc(t('labWaiting.toGo', { n: left }))}</span>` : '';
    if (n >= LAB_MIN_TESTERS) {
      const chips = missing.map((p) => {
        const tip = p.cards
          ? t('labWaiting.partTipCards', { part: partName(p), n: p.need || 1, cards: p.cards })
          : tn('labWaiting.partTip', p.need || 1, { part: partName(p) });
        return `<span class="lab-part" title="${esc(tip)}">${PART_ICON[p.part]}<span>${esc(t(`labPart.${p.part}`))}</span>${p.need ? `<b>${p.need}</b>` : ''}</span>`;
      }).join('');
      return `<span class="lab-need is-parts${m === next ? ' is-next' : ''}">
        <span class="lab-need-mode">${esc(mode)}</span>
        <span class="lab-need-ok" title="${esc(t('labWaiting.testersOk', { mode, n, min: LAB_MIN_TESTERS }))}">${CHECK_ICON}${n}</span>
        ${chips}${toGo}
      </span>`;
    }
    const tip = missing.length
      ? t('labWaiting.modeTipParts', { mode, n, min: LAB_MIN_TESTERS, left, parts: missing.map(partName).join(', ') })
      : t('labWaiting.modeTip', { mode, n, min: LAB_MIN_TESTERS, left });
    return `<span class="lab-need${m === next ? ' is-next' : ''}" title="${esc(tip)}">
      <span class="lab-need-mode">${esc(mode)}</span>
      <span class="lab-need-bar" aria-hidden="true"><i style="width:${Math.round(Math.min(1, n / LAB_MIN_TESTERS) * 100)}%"></i></span>
      <span>${esc(t('labWaiting.modeCount', { n, min: LAB_MIN_TESTERS }))}</span>
      ${toGo}
    </span>`;
  }).join('')}</span>`;
}

// What a report on a waiting build earns now (testerPoints, as the API pays it), in its better-paying mode among
// those shown, leaving out one a known issue is about: the most any build pays in a mode short of testers, less
// in a mode that has its testers and waits only for a part of its score.
function labWaitingEarn(b) {
  const e = b.entry || b;
  const shown = b.rt ? [b.rt] : LAB_MODES;
  const noted = labNotice(b.id)?.mode;
  const modes = shown.filter((m) => m !== noted);
  return (modes.length ? modes : shown).map((m) => ({ mode: m, n: testerPoints(modeTesters(e, m)) })).sort((x, y) => y.n - x.n)[0];
}

// Open for testing, but no mode counts yet (or not the mode the chips pick): no score or rank yet, only how close
// each mode is, and the points a report on it earns.
function labWaiting(list) {
  return `<li class="lab-pending">
    <p class="lab-pending-title">${esc(t('labWaiting.title'))}</p>
    <p class="lab-pending-sub">${esc(t('labWaiting.subMeasured', { n: LAB_MIN_TESTERS }))} ${esc(t('labWaiting.subPointsUpTo', { n: POINTS.newBuild }))} ${esc(t('labWaiting.subNext'))}</p>
    <ul>${list.map((b) => {
      const url = labUrl(b);
      const earn = labWaitingEarn(b);
      const tip = earn.n >= POINTS.newBuild
        ? t('labWaiting.pointsTip', { ...labCurve(), n: earn.n })
        : t('labCard.pointsTip', { ...labCurve(), mode: t(earn.mode === 'on' ? 'lab.rtOn' : 'lab.rtOff') });
      return `<li id="lab-${esc(b.id)}">
        <b>${url ? `<a href="${esc(url)}" target="_blank" rel="noopener nofollow">${esc(b.name)}</a>` : esc(b.name)}</b>
        ${labRunsTags(b)}
        ${labModeMeters(b)}
        <span class="lab-bonus" title="${esc(tip)}">${esc(t('labWaiting.bonus', { n: earn.n }))}</span>
        <a class="lab-btn is-primary" href="lab/#report/${esc(labHash(b))}">${esc(t('labCard.report'))}</a>
        ${labNoticeHtml(b)}
      </li>`;
    }).join('')}</ul>
  </li>`;
}

/* ---------- Watchlist ---------- */
function renderWatchlist(data) {
  const rows = data.efforts.filter((e) => e.tier === 'watchlist' && !e.nuked).sort((a, b) => b._s.score - a._s.score || byStars(a, b));
  if (!rows.length) { $('#watchlist').hidden = true; return; }
  foldLabel($('#watch-toggle'), t('fold.projects', { n: rows.length }));
  const head =['watch.project', 'watch.approach', 'watch.progress', 'watch.stars', 'watch.lastPush'].map((k) => `<span>${esc(t(k))}</span>`).join('');
  $('#watch-list').innerHTML = `
    <div class="w-row w-head" role="row">${head}</div>` +
    rows.map((e) => `
    <div class="w-row" role="row" id="effort-${esc(e.id)}">
      <div class="w-name"><a href="${esc(repoUrl(e.repo, e.branch))}" target="_blank" rel="noopener">${esc(e.name)}</a><p>${esc(e.summary)}</p></div>
      <span class="w-muted">${esc(e.approach)}${e.target && /gta|ps5/i.test(e.target) ? ` · ${esc(e.target)}` : ''}${e.gpu?.length ? `<span class="w-gpu">${gpuTags(e)}</span>` : ''}</span>
      <div class="w-bar"><div class="bar-track"><div class="bar-fill" data-width="${e._s.score}"></div></div><b>${pct(e._s.score)}%</b></div>
      <span class="w-muted">★ ${fmtK(e.stats?.stars)}</span>
      <span class="w-muted">${esc(ago(e.stats?.pushedAt))}</span>
    </div>`).join('');
}

/* ---------- Toolkit ---------- */
function renderTools(tools) {
  if (!tools.length) { $('#toolkit').hidden = true; return; }
  foldLabel($('#tools-toggle'), t('fold.tools', { n: tools.length }));
  $('#tools-list').innerHTML = tools.map((x) => `
    <a class="tool" href="${esc(repoUrl(x.repo))}" target="_blank" rel="noopener">
      <span class="t-kind">${esc(x.kind)}</span>
      <h3>${esc(x.name)}</h3>
      <p>${esc(x.desc)}</p>
      <span class="t-meta">★ ${fmtK(x.stats?.stars)} · ${esc(t('effort.pushed', { ago: ago(x.stats?.pushedAt) }))}</span>
    </a>`).join('');
}

/* ---------- Folded sections ---------- */
// The watchlist and the toolkit start closed (owner's call, 2026-11-25): a <details> per section.
function foldLabel(summary, showText) {
  summary.innerHTML = `<span class="fold-show">${esc(showText)}</span><span class="fold-hide">${esc(t('fold.hide'))}</span>`;
}
// A link to something inside a closed section (#effort-… from the change feed or the bar) opens it first.
function bindFolds() {
  const openFor = (hash) => {
    if (!/^#[\w-]+$/.test(hash || '')) return;
    const el = document.getElementById(hash.slice(1));
    const fold = el?.closest('details.fold');
    if (!fold || fold.open) return;
    fold.open = true;
    observeBars();
    requestAnimationFrame(() => el.scrollIntoView({ block: 'start' }));
  };
  window.addEventListener('hashchange', () => openFor(location.hash));
  document.addEventListener('click', (ev) => { const a = ev.target.closest?.('a[href^="#"]'); if (a) openFor(a.getAttribute('href')); });
  openFor(location.hash);
}

/* ---------- News ---------- */
const safeLink = (u) => (/^#[\w-]+$/.test(u || '') ? u : safeHttp(u));
const fmtDay = (d) => new Date(`${d}T12:00:00Z`).toLocaleDateString(locale(), { day: 'numeric', month: 'short', year: 'numeric' });
// A post's day and time in the reader's own time zone, or the day alone for older posts.
const fmtWhen = (n) => {
  const at = newsTime(n);
  return at ? new Date(at).toLocaleString(locale(), { day: 'numeric', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit' }) : fmtDay(n.date);
};
const whenTag = (n) => `<time datetime="${esc(newsTime(n) || n.date)}">${esc(fmtWhen(n))}</time>`;

function storyMedia(n) {
  const img = n.image && /^https:\/\//.test(n.image.url || '')
    ? `<img src="${esc(n.image.url)}" alt="" loading="lazy" referrerpolicy="no-referrer" data-cover="${esc(n.category)}">`
    : coverHtml(n.category);
  return `<div class="story-media">${img}<span class="story-cat">${esc(catLabel(n.category))}</span></div>`;
}

function renderNews(news) {
  // Newest first, by publish time (or day, for older posts); ties keep their order in the data.
  const items = [...news].sort(byNewest);
  if (!items.length) { $('#news').hidden = true; return; }
  // Real links to each article's own page (built at deploy) so search engines can follow them;
  // a plain click opens the article in the reader instead.
  const card = (n, small) => `
    <a class="story ${small ? 'is-small' : ''}" href="${esc(articlePath(n) || '#news')}" data-story="${esc(n.id)}">
      ${storyMedia(n)}
      <div class="story-body">
        ${whenTag(n)}
        <h3>${esc(n.title)}</h3>
        <p>${esc(n.dek)}</p>
        ${!small && n.image?.credit ? `<span class="story-credit">${esc(t('news.image'))} ${esc(n.image.credit)}</span>` : ''}
      </div>
    </a>`;
  $('#news-list').innerHTML = card(items[0], false) + `<div class="news-list">${items.slice(1, 7).map((n) => card(n, true)).join('')}</div>`;
  const heads = (state.data.headlines || []).slice(0, 10);
  if (heads.length) {
    $('#news-list').insertAdjacentHTML('afterend', `
      <div class="headlines card">
        <h3 class="mini-title">${esc(t('news.headlines'))} <span class="w-muted">${esc(t('news.headlinesNote'))}</span></h3>
        <ul>${heads.map((h) => `<li><a href="${esc(safeHttp(h.link))}" target="_blank" rel="noopener noreferrer">${esc(h.title)}</a><span>${esc(h.outlet)} · ${esc(ago(h.date))}</span></li>`).join('')}</ul>
      </div>`);
  }

  const dlg = $('#reader');
  $('#news-list').addEventListener('click', (ev) => {
    const btn = ev.target.closest('[data-story]');
    if (!btn) return;
    if (ev.button !== 0 || ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.altKey) return; // new tab/window: let the link work
    const n = items.find((x) => x.id === btn.dataset.story);
    if (!n) return;
    ev.preventDefault();
    const page = articlePath(n);
    $('#reader-body').innerHTML = `
      ${storyMedia(n)}
      <div class="reader-inner">
        <p class="meta">${esc(catLabel(n.category))} · ${whenTag(n)}</p>
        <h2 id="reader-title">${esc(n.title)}</h2>
        <p class="dek">${esc(n.dek)}</p>
        <div class="article">${(n.body || []).map((p, i) => `<p>${esc(p)}</p>${i === 0 ? noticesHtml(n) : ''}`).join('')}</div>
        <div class="sources">
          <h4>${esc(t(n.by === 'announcement' ? 'news.links' : 'news.sources'))}</h4>
          <ul>${(n.sources || []).map((s) => `<li><a href="${esc(safeLink(s.url))}" ${s.url?.startsWith('#') ? '' : 'target="_blank" rel="noopener"'}>${esc(s.outlet)}: ${esc(s.title)}</a></li>`).join('')}</ul>
          <p class="fine">${n.image?.credit ? `${esc(t('news.image'))} <a href="${esc(safeHttp(n.image.link || n.image.url))}" target="_blank" rel="noopener">${esc(n.image.credit)}</a>. ` : ''}${esc(n.by === 'claude' ? t('news.byClaude') : n.by === 'report' ? t('news.byReport') : n.by === 'announcement' ? t('news.byAnnouncement') : t('news.byPortWatch'))}${page ? ` <a href="${esc(page)}">${esc(t('news.link'))}</a>` : ''}</p>
        </div>
      </div>`;
    dlg.showModal();
    dlg.scrollTop = 0;
  });
  $('#reader-close').addEventListener('click', () => dlg.close());
  dlg.addEventListener('click', (ev) => { if (ev.target === dlg) dlg.close(); });
  $('#reader-body').addEventListener('click', (ev) => { if (ev.target.closest('a[href^="#"]')) dlg.close(); });
}

/* ---------- Safety ---------- */
/* ---------- Method ---------- */
function renderMethod() {
  const gwShare = MILESTONES[1].at;
  const playAt = MILESTONES.find((m) => m.key === 'playable').at;
  const span = MILESTONES[MILESTONES.length - 1].at - playAt;
  $('#ladder-explain').innerHTML = MILESTONES.filter((m) => m.key !== 'complete').map((m, i) => `
    <li><span class="le-at">${i === 0 ? `0–${gwShare}` : m.at}</span><div><h4>${esc(msLabel(m.key))}</h4><p>${esc(msDesc(m))}</p></div></li>`).join('') +
    `<li class="le-tracks"><span class="le-at">${playAt}–100</span><div><h4>${esc(t('method.tracksTitle'))}</h4><p>${esc(t('method.tracksSub'))}</p>
      <ul>${TRACKS.map((tk) => `<li><b>${esc(trackLabel(tk))}<span>${esc(t('method.pts', { n: Math.round(tk.weight * span * 10) / 10 }))}</span></b>${esc(trackDesc(tk))}${
        tk.steps ? `<small>${tk.steps.map((s) => esc(stepLabel(tk.key, s))).join(' → ')}</small>` : ''}</li>`).join('')}</ul></div></li>`;
  $('#gw-explain').innerHTML = GROUNDWORK.map((g) => `<li><b>${esc(gwLabel(g))}<span>${esc(t('method.pts', { n: Math.round(g.weight * gwShare * 10) / 10 }))}</span></b>${esc(gwDesc(g))}</li>`).join('');
}

/* ---------- Interaction ---------- */
function bindControls() {
  $('#sort').addEventListener('change', (ev) => { state.sort = ev.target.value; renderRace(); });
  $$('#rt-chips [data-rt]').forEach((btn) => btn.addEventListener('click', () => {
    state.rt = btn.dataset.rt;
    $$('#rt-chips [data-rt]').forEach((x) => { x.classList.toggle('is-on', x === btn); x.setAttribute('aria-pressed', String(x === btn)); });
    renderRace();
  }));

  // "Runs on": a click picks that brand or system, a second click clears it; "Show all" (an empty race) clears both.
  const runsOnButtons = $$('#runs-on [data-gpu], #runs-on [data-os]');
  const setRunsOn = (gpu, os, render = true) => {
    Object.assign(state, { gpu, os });
    try { localStorage.setItem(RUNS_ON_KEY, JSON.stringify({ gpu, os })); } catch { /* private mode: not remembered */ }
    runsOnButtons.forEach((btn) => {
      const on = btn.dataset.gpu ? state.gpu === btn.dataset.gpu : state.os === btn.dataset.os;
      btn.classList.toggle('is-on', on);
      btn.setAttribute('aria-pressed', String(on));
    });
    if (render) renderRace();
  };
  runsOnButtons.forEach((btn) => {
    const name = btn.dataset.gpu || btn.dataset.os;
    btn.title = t(btn.dataset.gpu ? 'race.runsOnGpuTip' : name === 'Windows' ? 'race.runsOnWindowsTip' : 'race.runsOnOsTip', { v: name, n: LAB_GPU_MIN_REPORTS });
    if (btn.dataset.os) btn.insertAdjacentHTML('afterbegin', labSystemMark(name));
    btn.addEventListener('click', () => (btn.dataset.gpu
      ? setRunsOn(state.gpu === name ? '' : name, state.os)
      : setRunsOn(state.gpu, state.os === name ? '' : name)));
  });
  $('#race-list').addEventListener('click', (ev) => { if (ev.target.closest('[data-runs-on-clear]')) setRunsOn('', ''); });
  setRunsOn(state.gpu, state.os, false); // the race was drawn with the remembered pick already

  // Avatar fallbacks without inline handlers.
  document.addEventListener('error', (ev) => {
    const img = ev.target;
    if (!(img instanceof HTMLImageElement)) return;
    if (img.dataset.cover != null) {
      img.insertAdjacentHTML('afterend', coverHtml(img.dataset.cover));
      img.remove();
    } else if (img.dataset.fallback != null) {
      const span = document.createElement('span');
      span.className = 'mk-fallback';
      span.textContent = img.dataset.fallback;
      img.replaceWith(span);
    } else if (img.hasAttribute('data-hide-on-error')) {
      img.style.visibility = 'hidden';
    }
  }, true);

  const tip = $('#tooltip');
  document.addEventListener('pointerover', (ev) => {
    const el = ev.target.closest('[data-tip]');
    if (!el) { tip.hidden = true; return; }
    tip.innerHTML = `${el.dataset.tipTitle ? `<b>${esc(el.dataset.tipTitle)}</b>` : ''}${esc(el.dataset.tip)}`;
    tip.hidden = false;
  });
  document.addEventListener('pointermove', (ev) => {
    if (tip.hidden) return;
    const x = Math.min(ev.clientX + 14, window.innerWidth - tip.offsetWidth - 10);
    tip.style.left = `${x}px`;
    tip.style.top = `${ev.clientY + 16}px`;
  });
}

let io;
function observeBars() {
  // Watch each bar's track, not the fill: a fill clipped to 0% counts as invisible.
  io ??= new IntersectionObserver((entries) => {
    for (const en of entries) {
      if (!en.isIntersecting) continue;
      for (const el of en.target.querySelectorAll('[data-width]')) reveal(el);
      io.unobserve(en.target);
    }
  }, { threshold: 0.2 });
  $$('[data-width]:not([data-seen])').forEach((el) => { el.dataset.seen = '1'; io.observe(el.parentElement); });
}
function reveal(el) {
  el.style.setProperty('--p', `${Math.max(0, Math.min(100, +el.dataset.width || 0))}%`);
}

function animateNumber(node, to) {
  const start = performance.now();
  const dur = 1600;
  const step = (now) => {
    const p = Math.min(1, (now - start) / dur);
    const eased = 1 - (1 - p) ** 3;
    node.textContent = (to * eased).toFixed(to % 1 ? 1 : 0);
    if (p < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

main().catch((err) => {
  console.error(err);
  document.body.insertAdjacentHTML('afterbegin', `<p style="padding:12px 20px;background:#fff3f3;color:#b4262b;margin:0">${esc(t('error.load', { msg: err.message }))}</p>`);
});
