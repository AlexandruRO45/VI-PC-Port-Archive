// PortWatch Lab scoring engine: turns community test reports into a trial score for each build.
// Dependency-free: it runs in the browser (lab/sim.html), in the Lab API (functions/api/lab, to check a
// report as it comes in) and in Node (scripts/lab-aggregate.mjs).
//
// TRIAL ONLY (owner's call, 2026-11-29): nothing here changes the site's progress bar or leaderboard.
// Lab scores are written to data/community.json and shown on the Lab pages, next to the site's own score,
// until the owner decides to switch.
//
// The Lab's scale (owner's choice, 2026-11-29). Getting in is the site's ladder squeezed into 0-30%: exe runs 6,
// first frame 12, main menu 18, in the world 24, Playable 30. Playing well fills the other 70 points, from
// three tracks, all measured at one standard (owner's call, 2026-11-29, replacing "1440p native"): rendered at
// 2560×1440 and upscaled to a 3840×2160 output (DLSS or FSR Quality, XeSS Ultra Quality, or the game's own
// upscaler at a 67% render scale), with no frame generation of any kind:
//   frame rate 40% (average fps ÷ 30)  ·  graphical fidelity 40%  ·  memory use 20%
// Fidelity counts in full from 20 fps and proportionally less below that: a perfect picture at 3 fps
// isn't the Series X experience, and without this a ray-traced slideshow scored like a smooth build.
//
// How it gets a fair number out of reports that are partly wrong or made up:
//  1. Hard checks refuse impossible reports (average above maximum, more video memory than the card has…)
//     and any report not played at 1440p upscaled to 4K without frame generation. Reports made under the
//     old 1440p-native rule (upscaler "none") fail this check, so they drop out of scores but keep their points.
//  2. One vote per tester per build. Reports identical to the last digit across accounts count as one.
//  3. Every report has a weight: time in the server, evidence (a frame-time log counts four times a typed
//     number), and how reliable the tester's reports have been.
//  4. Frame rates are put on one reference PC: the engine adjusts for the tester's graphics card and
//     processor, learns how much each matters, and corrects the card table for cards with enough reports.
//  5. Each build's numbers are robust averages (Huber for fps, weighted medians for the rest), so a
//     minority of wild reports can't drag them far.
//  6. Truth discovery: testers whose reports keep landing far from what others see lose weight, which
//     moves the averages, which updates the weights again. Six rounds settle it. Hidden frame generation or a
//     lower upscaling preset shows up here: it makes a card look 1.5 to 3 times faster than every other card like it.
//  7. "How far it gets" is the furthest ladder step several independent testers confirm, with evidence
//     needed from "In the world" on.
//  8. A number is published only once enough independent weight is behind it.
//
// The method is public (the repo is), so none of this relies on secrecy: it relies on evidence, on trust
// that has to be earned with reports that hold up, and on statistics that a minority can't move.

import { GPUS, CPUS, findGpu, findCpu } from './lab-hardware.js';
import { scoreEffort } from './scoring.js';

export const LADDER = ['none', 'loads', 'boots', 'menu', 'world', 'playable'];
export const LADDER_LABELS = {
  none: "Doesn't start", loads: 'Exe runs (black or blank window)', boots: 'First frame (logos, loading screen)',
  menu: 'Main menu', world: 'In the world (drawn, however broken)', playable: 'Playable (I controlled a character)',
};
export const PICTURE_STEPS = [
  { v: 0, label: 'Black or broken' }, { v: 0.25, label: 'Shapes drawn, mostly unlit or black' },
  { v: 0.5, label: 'Lit, but major effects missing' }, { v: 0.75, label: 'Close to the Series X, minor glitches' },
  { v: 1, label: 'Matches the Series X' },
];
// Things a tester checks against the Series X version. Concrete questions are easier to answer honestly
// than "rate it 0 to 1", and when most testers agree a feature is missing, a report saying otherwise stands out.
export const FEATURES = [
  { key: 'lighting', label: 'Lighting (sun, street lights, interiors lit)', w: 2 },
  { key: 'shadows', label: 'Shadows', w: 1.5 },
  { key: 'textures', label: 'Textures at full detail', w: 2 },
  { key: 'characters', label: 'Characters and faces', w: 1.5 },
  { key: 'vegetation', label: 'Trees and grass', w: 1 },
  { key: 'water', label: 'Water', w: 1 },
  { key: 'sky', label: 'Sky, clouds and weather', w: 1 },
  { key: 'reflections', label: 'Reflections', w: 1 },
  { key: 'raytracing', label: 'Ray-traced lighting, as on Series X', w: 1 },
  { key: 'vehicles', label: 'Vehicles', w: 1 },
  { key: 'hud', label: 'HUD, map and phone', w: 1 },
];

export const LADDER_SHARE = 30; // Playable sits at 30%: the site's 0-50 ladder × 0.6
export const FIDELITY_FULL_FPS = 20; // fidelity counts in full from this frame rate, proportionally less below
export const LAB_TRACKS = [
  { key: 'perf', label: 'Frame rate', weight: 0.4, desc: 'Average fps ÷ 30 on the reference PC, 1440p upscaled to 4K, no frame generation.' },
  { key: 'render', label: 'Graphical fidelity', weight: 0.4, desc: `How close the picture is to the Xbox Series X version, at 1440p upscaled to 4K. Counts in full from ${FIDELITY_FULL_FPS} fps, proportionally less below.` },
  { key: 'memory', label: 'Memory use', weight: 0.2, desc: 'Video memory (60%) and RAM (40%) the build needs at 1440p upscaled to 4K, against what most gaming PCs have.' },
];
// Memory use as 0 to 1, sliding in a straight line between the points: full marks fit in 8 GB of
// video memory and 16 GB of RAM (most gaming PCs), none at 24 GB and 64 GB.
export const MEMORY = {
  vram: [[8, 1], [10, 0.8], [12, 0.6], [16, 0.3], [20, 0.1], [24, 0]],
  ram: [[16, 1], [24, 0.7], [32, 0.4], [48, 0.1], [64, 0]],
};

export const CONFIG = {
  reference: { gpu: 'RTX 4070', cpu: 'Ryzen 7 7700X', label: 'an RTX 4070 / Ryzen 7 7700X-class PC at 1440p upscaled to 4K' },
  gpuExponentPrior: 0.85, cpuExponentPrior: 0.35, exponentPriorStrength: 40,
  cardCorrectionStrength: 25, // reports a card needs before its learned correction counts for half
  halfLifeDays: 2, // builds change daily: a report loses half its weight every 2 days
  evidenceWeight: [1, 2.5, 4, 6], // 0 none, 1 screenshot with overlay, 2 frame-time log, 3 checked by staff
  // A brand-new account's reports count 0.15, rising to full weight over 2 days in the server. Short, because
  // everything moves fast (owner, 2026-11-29), but not zero: fresh accounts are what brigades are made of.
  tenureDays: 2, tenureFloor: 0.15,
  reliability: { prior: 3, min: 0.05, max: 1.5, zCap: 16 },
  huberK: 1.5, rounds: 6,
  floors: { perf: 0.12, render: 0.1, memory: 0.12 }, // smallest spread assumed between honest testers
  minimum: { perfNeff: 6, perfCards: 3, renderNeff: 5, memoryNeff: 5, stepTesters: 3, stepWeight: 2.5 },
  evidenceFromStep: 'world',
  // A build is flagged when 25%+ of its reports come from accounts under 2 days old (still on the trust ramp) AND that's at least twice
  // the share across all builds (so launch day, when everyone is new, doesn't flag everything).
  burst: { newDays: 2, share: 0.25, vsAll: 2, minReports: 10 },
};

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const num = (v) => (v === '' || v == null ? null : Number.isFinite(+v) ? +v : null);
const DAY = 864e5;
const ladderIdx = (k) => Math.max(0, LADDER.indexOf(k));
const slide = (pts, x) => {
  if (x <= pts[0][0]) return pts[0][1];
  for (let i = 1; i < pts.length; i++) if (x <= pts[i][0]) return pts[i - 1][1] + ((x - pts[i - 1][0]) / (pts[i][0] - pts[i - 1][0])) * (pts[i][1] - pts[i - 1][1]);
  return pts[pts.length - 1][1];
};

export function memoryValue({ vramGb, ramGb } = {}) {
  const v = +vramGb > 0 ? slide(MEMORY.vram, +vramGb) : null;
  const r = +ramGb > 0 ? slide(MEMORY.ram, +ramGb) : null;
  if (v == null && r == null) return 0;
  if (v == null) return r;
  if (r == null) return v;
  return 0.6 * v + 0.4 * r;
}

// The Lab's trial score for a build's values ({ loads…playable, render, fps, vramGb, ramGb }).
// The ladder steps are scoring.js's own, scaled so Playable is LADDER_SHARE instead of 50.
// tracks.render is the fidelity testers saw; tracks.renderCounted is what counts after the frame-rate rule.
export function labScore(gta = {}) {
  const ladderOnly = { loads: gta.loads, boots: gta.boots, menu: gta.menu, world: gta.world, playable: gta.playable };
  const base = scoreEffort({ gta: ladderOnly });
  const fps = num(gta.fps) ?? 0;
  const render = clamp(num(gta.render) ?? 0, 0, 1);
  const tracks = { perf: clamp(fps / 30, 0, 1), render, renderCounted: render * clamp(fps / FIDELITY_FULL_FPS, 0, 1), memory: memoryValue(gta) };
  const round = (v) => Math.round(v * 10) / 10;
  if (!base.playable) return { score: round(base.score * (LADDER_SHARE / 50)), reached: base.reached, tracks, playable: false };
  const quality = 0.4 * tracks.perf + 0.4 * tracks.renderCounted + 0.2 * tracks.memory;
  return { score: round(LADDER_SHARE + (100 - LADDER_SHARE) * quality), reached: quality >= 1 ? 'complete' : 'playable', tracks, playable: true };
}

// Ray tracing is the tester's choice, but must be stated. See prepare() for why the two never mix.
export const RT_CHOICES = {
  off: 'Off. Scored as its own mode; fidelity counts the missing ray-traced lighting.',
  on: 'On, as on the Series X',
};
const modeSuffix = (rt) => (rt === 'on' ? '~rt' : '~nort');

// ---------- 1. Checking one report ----------

// The rule every tester agrees to before the form unlocks. Shown word for word on the form and in the server.
export const SETTINGS_RULE = 'I played at a 4K output (3840×2160), rendered at 1440p (2560×1440) and upscaled: DLSS or FSR on Quality, XeSS on Ultra Quality, or the game\'s own upscaler at a 67% render scale. Driver supersampling (DSR or VSR) to reach 4K on a smaller screen is fine. No driver upscaling (RSR or NIS) and no frame generation of any kind (DLSS Frame Generation, FSR Frame Generation, AFMF, Smooth Motion or Lossless Scaling).';
// Evidence screenshots show the 4K output: 3840×2160, give or take 3% on each side, so a windowed game
// (title bar and borders, even at 200% display scaling) or a slightly cropped capture still counts.
// fluxer/bot.mjs repeats these numbers (it's deployed on its own and can't import this file).
export const EVIDENCE_SIZE = { width: 3840, height: 2160, margin: 0.03 };
export const evidenceSizeOk = (w, h) => Math.abs(w - EVIDENCE_SIZE.width) <= EVIDENCE_SIZE.width * EVIDENCE_SIZE.margin
  && Math.abs(h - EVIDENCE_SIZE.height) <= EVIDENCE_SIZE.height * EVIDENCE_SIZE.margin;

// The upscalers a report can name: each set to the preset that renders at 1440p for a 4K output.
export const UPSCALERS = {
  dlss: 'DLSS, on Quality',
  fsr: 'FSR, on Quality',
  xess: 'XeSS, on Ultra Quality',
  game: 'The game\'s own upscaler (TSR or similar), at a 67% render scale',
};

// Returns { ok, issues: [{ t, hard }] }. Hard issues mean the report is refused. Soft ones are shown and kept.
export function checkReport(r, now = Date.now()) {
  const issues = [];
  const hard = (t) => issues.push({ t, hard: true });
  const soft = (t) => issues.push({ t, hard: false });
  const rig = r.rig || {};
  const f = r.fps || {};
  const avg = num(f.avg), low = num(f.low), max = num(f.max);
  // `native1440` is the form's "I followed the rule" tick; the name stays from the first rule so old clients still work.
  if (r.native1440 !== true) hard('Reports are only accepted at 1440p upscaled to 4K (a 3840×2160 output), with no frame generation. Change your settings and test again.');
  // "none" only comes from a Lab page opened before the rule changed (its form had no upscaler question),
  // or from the bot's old text: say so, or the tester reads it as the form contradicting the rules.
  if (r.upscaler === 'none') hard('The testing rule changed on 29 November: it\'s now 1440p upscaled to 4K, not 1440p native. This page is from before the change, so reload it (Ctrl+F5), pick your upscaler and send the report again.');
  else if (!Object.hasOwn(UPSCALERS, r.upscaler)) hard('Say which upscaler you used to go from 1440p to 4K: DLSS or FSR on Quality, XeSS on Ultra Quality, or the game\'s own at a 67% render scale.');
  if (r.frameGen && r.frameGen !== 'none') hard('Frame generation is not allowed. Switch it off, including AFMF and Lossless Scaling, and test again.');
  if (r.rt !== 'on' && r.rt !== 'off') hard('Say whether ray tracing was on or off.');
  if (!LADDER.includes(r.reached)) hard('Pick how far the build got.');
  const inWorld = ladderIdx(r.reached) >= ladderIdx('world');
  const mins = num(r.minutes);
  if (mins == null || mins < 1 || mins > 24 * 60) hard('Minutes played must be between 1 and 1,440.');
  const crashes = num(r.crashes);
  if (crashes == null || crashes < 0 || crashes > 200) hard('Crashes must be between 0 and 200.');
  if (inWorld) {
    if (avg == null) hard('Give your average fps.');
    else {
      if (avg <= 0 || avg > 300) hard('Average fps must be between 0 and 300.');
      if (low != null && low > avg + 0.5) hard('Your lowest fps is above your average.');
      if (max != null && max < avg - 0.5) hard('Your highest fps is below your average.');
      if (max != null && avg > 0 && max > avg * 8) soft('Your highest fps is over 8 times your average. Was that a loading screen?');
    }
    if (mins != null && mins < 5) soft('Under 5 minutes in the world is short; your report counts for less.');
  }
  const vram = num(r.vramUsed), ram = num(r.ramUsed);
  if (vram != null && rig.gpuVram && vram > rig.gpuVram + 0.5) hard(`Your card has ${rig.gpuVram} GB of video memory, so the game can't use ${vram} GB. Tick "ran out of video memory" instead.`);
  if (ram != null && rig.ram && ram > rig.ram + 1) hard(`Your PC has ${rig.ram} GB of RAM, so the game can't use ${ram} GB.`);
  if (r.at && r.buildCreatedAt && r.at < r.buildCreatedAt) hard('This report is older than the build.');
  if (r.at && r.at > now + 5 * 60e3) hard('This report is dated in the future.');
  if (inWorld && !findGpu(rig.gpu)) soft("Your graphics card isn't on our list yet, so your fps can't be compared. Everything else still counts.");
  if (r.log) {
    if (r.log.generated > 0.01) hard('Your frame-time log shows generated frames. Frame generation must be off.');
    if (avg && Math.abs(r.log.avg - avg) / avg > 0.15) soft(`The fps you typed (${avg}) differs from your log (${r.log.avg}). We use the log.`);
    if (r.log.cov != null && r.log.cov < 0.015) soft('Your log is unusually smooth for a real game. It will be checked.');
    if (r.exeName && r.log.app && !String(r.log.app).toLowerCase().includes(String(r.exeName).toLowerCase())) soft(`Your log is from "${r.log.app}", not from the build's game process.`);
  }
  return { ok: !issues.some((i) => i.hard), issues };
}

// ---------- 2. Small statistics helpers ----------

export function weightedMedian(pairs) {
  const xs = pairs.filter(([v, w]) => Number.isFinite(v) && w > 0).sort((a, b) => a[0] - b[0]);
  const total = xs.reduce((s, [, w]) => s + w, 0);
  if (!total) return null;
  let acc = 0;
  for (const [v, w] of xs) { acc += w; if (acc >= total / 2) return v; }
  return xs[xs.length - 1][0];
}
// Kish's effective sample size: how many equally weighted reports these weights are worth.
export const nEff = (ws) => { const s = ws.reduce((a, b) => a + b, 0); const q = ws.reduce((a, b) => a + b * b, 0); return q ? (s * s) / q : 0; };
const wMad = (pairs, center) => weightedMedian(pairs.map(([v, w]) => [Math.abs(v - center), w]));
const huber = (z, k) => (Math.abs(z) <= k ? 1 : k / Math.abs(z));

function reportRender(r) {
  // With ray tracing off, the ray-traced lighting the Series X has is missing by definition, so an RT-off
  // run can never reach full fidelity, whatever the tester ticks.
  if (r.rt === 'off') r = { ...r, features: { ...(r.features || {}), raytracing: 0 } };
  const rated = FEATURES.filter((f) => r.features && num(r.features[f.key]) != null);
  const pic = num(r.picture);
  if (rated.length >= 4) {
    const fv = rated.reduce((s, f) => s + f.w * clamp(+r.features[f.key], 0, 1), 0) / rated.reduce((s, f) => s + f.w, 0);
    return pic == null ? fv : 0.5 * clamp(pic, 0, 1) + 0.5 * fv;
  }
  return pic == null ? null : clamp(pic, 0, 1);
}

// ---------- 3. Preparing reports ----------

function prepare(reports, users, now, cfg) {
  const ref = { gpu: findGpu(cfg.reference.gpu).index, cpu: findCpu(cfg.reference.cpu).index };
  // Ray tracing on and off are scored as two separate modes of the same build (`build~rt` and `build~nort`)
  // and never averaged together: a 3 fps RT run says nothing about the same build with RT off.
  // One vote per tester per mode: their latest report counts, whichever of their PCs it came from.
  reports = reports.map((r) => ({ ...r, base: r.build, build: `${r.build}${modeSuffix(r.rt)}` }));
  const latest = new Map();
  for (const r of reports) {
    if (!checkReport(r, now).ok) continue;
    const key = `${r.user}|${r.build}`;
    const prev = latest.get(key);
    if (!prev || (r.at || 0) > (prev.at || 0)) latest.set(key, r);
  }
  const rows = [...latest.values()].map((r) => {
    const u = users[r.user] || {};
    const days = u.joinedAt ? (now - u.joinedAt) / DAY : 0;
    const tenure = u.staff ? 1 : clamp(days / cfg.tenureDays, cfg.tenureFloor, 1);
    const ev = clamp(Math.round(num(r.evidence) || 0), 0, 3);
    const age = r.at ? Math.max(0, (now - r.at) / DAY) : 0;
    const inWorld = ladderIdx(r.reached) >= ladderIdx('world');
    const gpu = findGpu(r.rig?.gpu), cpu = findCpu(r.rig?.cpu);
    const fps = inWorld ? (r.log && num(r.log.avg)) || num(r.fps?.avg) : null;
    const cardVram = num(r.rig?.gpuVram) || gpu?.vram || null;
    const pcRam = num(r.rig?.ram);
    // Memory the build needs. A reading only counts as a measurement when the PC had room to spare:
    // a full card or full RAM shows how much there was, not how much the build wanted. Those reports
    // ("ran out", or within a hair of full) are kept separately as "needs more than this" (memoryFloor).
    const vramUsed = num(r.vramUsed), ramUsed = num(r.ramUsed);
    const vramFull = Boolean(r.vramOut) || (vramUsed != null && cardVram && vramUsed > cardVram - 0.3);
    const ramFull = Boolean(r.ramOut) || (ramUsed != null && pcRam && ramUsed > pcRam - 1);
    const minutes = num(r.minutes) || 0;
    return {
      r, user: r.user, build: r.build,
      w0: (u.untrusted ? 0 : 1) * tenure * cfg.evidenceWeight[ev] * 0.5 ** (age / cfg.halfLifeDays) * (inWorld && minutes < 5 ? 0.5 : 1),
      ev, newAccount: days < cfg.burst.newDays,
      reached: ladderIdx(r.reached), inWorld,
      card: gpu?.name || null, vendor: gpu?.vendor || null,
      y: fps && gpu && cpu ? Math.log(fps) : null,
      lg: gpu ? Math.log(gpu.index / ref.gpu) : 0, lc: cpu ? Math.log(cpu.index / ref.cpu) : 0,
      render: inWorld ? reportRender(r) : null,
      vram: inWorld && !vramFull && vramUsed > 0 ? Math.log(vramUsed) : null,
      ram: inWorld && !ramFull && ramUsed > 0 ? Math.log(ramUsed) : null,
      vramFull: inWorld && vramFull ? cardVram : null,
      ramFull: inWorld && ramFull ? pcRam : null,
      cardVram, pcRam,
      crashes: inWorld ? Math.min(num(r.crashes) || 0, 30) : null,
      hours: Math.min(minutes, 240) / 60,
      cluster: 1, z: {},
    };
  });
  // Copies: the same numbers to the last digit from different accounts count as one report between them.
  const tuples = new Map();
  for (const x of rows) {
    if (!x.inWorld) continue;
    const r = x.r;
    const key = [x.build, r.fps?.avg, r.fps?.low, r.fps?.max, r.ramUsed, r.vramUsed, r.minutes, r.crashes, r.picture].join('|');
    if (!tuples.has(key)) tuples.set(key, []);
    tuples.get(key).push(x);
  }
  for (const group of tuples.values()) {
    const people = new Set(group.map((x) => x.user)).size;
    if (people > 1) for (const x of group) x.cluster = people;
  }
  return rows;
}

// ---------- 4. The model ----------

function fitPerf(rows, state, cfg) {
  const P = rows.filter((x) => x.y != null);
  const weight = (x) => (x.w0 / x.cluster) * state.rel(x.user) * (x.zw ?? 1);
  const fix = (x) => state.cardFix.get(x.card) || 0;
  const hw = (x) => state.ag * x.lg + state.ac * x.lc + fix(x);
  // Build effects: a weighted Huber mean of each report's fps with the hardware taken out.
  for (const b of new Set(P.map((x) => x.build))) {
    const xs = P.filter((x) => x.build === b);
    let beta = weightedMedian(xs.map((x) => [x.y - hw(x), weight(x)])) ?? 0;
    for (let it = 0; it < 4; it++) {
      let sw = 0, s = 0;
      for (const x of xs) {
        const res = x.y - hw(x);
        const w = weight(x) * huber((res - beta) / state.sigma.perf, cfg.huberK);
        sw += w; s += w * res;
      }
      if (sw) beta = s / sw;
    }
    state.beta.set(b, beta);
  }
  const pred = (x) => state.beta.get(x.build) + hw(x);
  // Hardware exponents: weighted least squares on the two log indexes, pulled towards the priors.
  const lam = cfg.exponentPriorStrength;
  let a11 = lam, a12 = 0, a22 = lam, b1 = lam * cfg.gpuExponentPrior, b2 = lam * cfg.cpuExponentPrior;
  for (const x of P) {
    const w = weight(x) * huber((x.y - pred(x)) / state.sigma.perf, cfg.huberK);
    const t = x.y - state.beta.get(x.build) - fix(x);
    a11 += w * x.lg * x.lg; a12 += w * x.lg * x.lc; a22 += w * x.lc * x.lc; b1 += w * x.lg * t; b2 += w * x.lc * t;
  }
  const det = a11 * a22 - a12 * a12;
  if (det > 1e-9) { state.ag = clamp((b1 * a22 - b2 * a12) / det, 0.2, 1.4); state.ac = clamp((a11 * b2 - a12 * b1) / det, 0, 1); }
  // Learned card corrections: how far each card's reports sit from the table, shrunk towards zero
  // until the card has plenty of reports.
  const byCard = new Map();
  for (const x of P) {
    const w = weight(x);
    const res = x.y - (state.beta.get(x.build) + state.ag * x.lg + state.ac * x.lc);
    const c = byCard.get(x.card) || { s: 0, w: 0 };
    c.s += w * res; c.w += w; byCard.set(x.card, c);
  }
  for (const [card, c] of byCard) state.cardFix.set(card, clamp(c.s / (c.w + cfg.cardCorrectionStrength), -0.5, 0.5));
  // Residual spread, robustly: 1.4826 × the median absolute residual.
  const mad = wMad(P.map((x) => [x.y - pred(x), weight(x)]), 0);
  state.sigma.perf = Math.max(cfg.floors.perf, (mad ?? 0.2) * 1.4826);
  for (const x of P) { x.z.perf = (x.y - pred(x)) / state.sigma.perf; x.zw = huber(x.z.perf, cfg.huberK); }
}

// Weighted median per build for one value (fidelity, video memory, RAM), and each report's distance from it.
function fitMedian(rows, state, cfg, key, floorKey) {
  const all = [];
  const med = state.med[key] || (state.med[key] = new Map());
  for (const b of new Set(rows.map((x) => x.build))) {
    const xs = rows.filter((x) => x.build === b && x[key] != null);
    const m = weightedMedian(xs.map((x) => [x[key], (x.w0 / x.cluster) * state.rel(x.user)]));
    med.set(b, m);
    for (const x of xs) all.push([x[key] - m, x.w0 * state.rel(x.user)]);
  }
  const sd = Math.max(cfg.floors[floorKey], (wMad(all, 0) ?? 0.15) * 1.4826);
  for (const x of rows) if (x[key] != null && med.get(x.build) != null) x.z[key] = (x[key] - med.get(x.build)) / sd;
}

function updateReliability(rows, state, cfg) {
  const acc = new Map();
  for (const x of rows) {
    const a = acc.get(x.user) || { n: 0, s: 0 };
    for (const z of Object.values(x.z)) { a.n += 1; a.s += Math.min(z * z, cfg.reliability.zCap); }
    acc.set(x.user, a);
  }
  const k = cfg.reliability.prior;
  for (const [u, a] of acc) {
    const fresh = (k + a.n) / (k + a.s);
    // Blended with the reliability earned in earlier runs, so trust builds up and wears off slowly.
    const past = state.relPrior.get(u) ?? 1;
    state.relMap.set(u, clamp((past * k + fresh * a.n) / (k + a.n), cfg.reliability.min, cfg.reliability.max));
  }
}

// How much video memory or RAM a build needs, in GB. The median of real measurements (PCs with room to
// spare), raised to "more than C" when most testers whose PC has C GB ran out: on a build that needs
// 14 GB of video memory, every 8 GB card is full at 8, and averaging those 8s would hide the problem.
function memoryNeed(xs, key, fullKey, capKey, logMedian, wOf, cfg) {
  const measured = xs.filter((x) => x[key] != null);
  const full = xs.filter((x) => x[fullKey] != null);
  let floor = null, floorW = 0;
  for (const cap of new Set(full.map((x) => x[fullKey]))) {
    const same = xs.filter((x) => (x[key] != null || x[fullKey] != null) && x[capKey] === cap);
    const out = same.filter((x) => x[fullKey] != null);
    const people = new Set(out.map((x) => x.user)).size;
    const share = out.reduce((s, x) => s + wOf(x), 0) / (same.reduce((s, x) => s + wOf(x), 0) || 1);
    if (people >= 3 && share >= 0.5 && (floor == null || cap > floor)) { floor = cap; floorW = nEff(out.map(wOf)); }
  }
  const med = logMedian != null ? Math.exp(logMedian) : null;
  const neffMeasured = nEff(measured.map(wOf));
  const above = floor != null ? floor * 1.1 : null;
  const gb = med != null && neffMeasured >= cfg.minimum.memoryNeff ? Math.max(med, above ?? 0) : above;
  return { gb, neff: Math.max(neffMeasured, floor != null ? floorW : 0), atLeast: gb != null && gb === above };
}

// The furthest ladder step enough independent testers confirm; `partial` is the next one if it has some support.
// Counting heads isn't enough on a big server: a few dozen trolls claiming "playable" with a screenshot
// would always be there. So a step needs a real share of the build's testers (10% of the weight), or
// most testers on one kind of hardware (30% of a vendor's or a card's testers, for builds that only work
// on AMD, say), and from "In the world" on at least one of them with evidence. A report checked by staff
// (evidence level 3) confirms a step on its own: that's the owner's lever.
function capability(xs, state, cfg) {
  let best = 0, partial = null;
  const wOf = (x) => (x.w0 / x.cluster) * state.rel(x.user);
  const groups = (x) => [x.vendor && `v:${x.vendor}`, x.card && `c:${x.card}`].filter(Boolean);
  const total = xs.reduce((s, x) => s + wOf(x), 0) || 1;
  const groupTotal = new Map(), groupPeople = new Map();
  for (const x of xs) for (const g of groups(x)) { groupTotal.set(g, (groupTotal.get(g) || 0) + wOf(x)); groupPeople.set(g, (groupPeople.get(g) || new Set()).add(x.user)); }
  for (let step = 1; step < LADDER.length; step++) {
    const sup = xs.filter((x) => x.reached >= step);
    if (sup.some((x) => x.ev >= 3)) { best = step; continue; }
    const people = new Set(sup.map((x) => x.user)).size;
    const shown = new Set(sup.filter((x) => x.ev >= 1).map((x) => x.user)).size;
    const w = sup.reduce((s, x) => s + wOf(x), 0);
    // The best support inside one hardware group: share of that group's weight, and how many people.
    let groupShare = 0;
    const gw = new Map(), gp = new Map();
    for (const x of sup) for (const g of groups(x)) { gw.set(g, (gw.get(g) || 0) + wOf(x)); gp.set(g, (gp.get(g) || new Set()).add(x.user)); }
    for (const [g, v] of gw) if (gp.get(g).size >= cfg.minimum.stepTesters && groupPeople.get(g).size >= 5) groupShare = Math.max(groupShare, v / groupTotal.get(g));
    const broad = w / total >= 0.1 || groupShare >= 0.3;
    const needsEv = step >= ladderIdx(cfg.evidenceFromStep);
    const confirmed = people >= cfg.minimum.stepTesters && w >= cfg.minimum.stepWeight && broad && (!needsEv || shown >= 1);
    if (confirmed) { best = step; continue; }
    if (people >= 2 && w >= cfg.minimum.stepWeight / 2 && (w / total >= 0.05 || groupShare >= 0.2)) partial = step;
    break;
  }
  return { best, partial };
}

// ---------- 5. The whole run ----------

// reports: [{ id, user, build, at, rig: { gpu, gpuVram, cpu, ram }, native1440, upscaler, frameGen, reached,
//             minutes, crashes, fps: { avg, low, max }, vramUsed, vramOut, ramUsed, ramOut, picture, features, evidence, log }]
// users:   { [id]: { joinedAt, reliability (from the last run), untrusted, staff } }
export function scoreBuilds({ reports, users = {}, now = Date.now(), config = {} }) {
  const cfg = { ...CONFIG, ...config, minimum: { ...CONFIG.minimum, ...(config.minimum || {}) } };
  const rows = prepare(reports, users, now, cfg);
  const state = {
    beta: new Map(), med: {}, cardFix: new Map(),
    ag: cfg.gpuExponentPrior, ac: cfg.cpuExponentPrior,
    sigma: { perf: 0.25 },
    relPrior: new Map(Object.entries(users).map(([id, u]) => [id, clamp(num(u.reliability) ?? 1, cfg.reliability.min, cfg.reliability.max)])),
    relMap: new Map(),
  };
  state.rel = (u) => state.relMap.get(u) ?? state.relPrior.get(u) ?? 1;
  for (let round = 0; round < cfg.rounds; round++) {
    for (const x of rows) x.z = {};
    fitPerf(rows, state, cfg);
    fitMedian(rows, state, cfg, 'render', 'render');
    fitMedian(rows, state, cfg, 'vram', 'memory');
    fitMedian(rows, state, cfg, 'ram', 'memory');
    updateReliability(rows, state, cfg);
  }

  const builds = {};
  const allNewShare = rows.length ? rows.filter((x) => x.newAccount).length / rows.length : 0;
  for (const b of new Set(rows.map((x) => x.build))) {
    const xs = rows.filter((x) => x.build === b);
    const wOf = (x) => (x.w0 / x.cluster) * state.rel(x.user);
    const perfRows = xs.filter((x) => x.y != null);
    const perfNeff = nEff(perfRows.map((x) => wOf(x) * (x.zw ?? 1)));
    const cards = new Set(perfRows.map((x) => x.card)).size;
    const beta = state.beta.get(b);
    const se = state.sigma.perf / Math.sqrt(Math.max(perfNeff, 1));
    const renderNeff = nEff(xs.filter((x) => x.render != null).map(wOf));
    const vram = memoryNeed(xs, 'vram', 'vramFull', 'cardVram', state.med.vram.get(b), wOf, cfg);
    const ram = memoryNeed(xs, 'ram', 'ramFull', 'pcRam', state.med.ram.get(b), wOf, cfg);
    const memNeff = Math.min(vram.neff, ram.neff);
    const ladder = capability(xs, state, cfg);
    const gta = {};
    LADDER.slice(1).forEach((k, i) => { gta[k] = i + 1 <= ladder.best ? 1 : i + 1 === ladder.partial ? 0.5 : 0; });
    const ok = {
      perf: beta != null && perfNeff >= cfg.minimum.perfNeff && cards >= cfg.minimum.perfCards,
      render: renderNeff >= cfg.minimum.renderNeff,
      memory: memNeff >= cfg.minimum.memoryNeff,
    };
    if (ladder.best >= ladderIdx('playable')) {
      if (ok.render) gta.render = Math.round(state.med.render.get(b) * 100) / 100;
      if (ok.perf) gta.fps = Math.round(Math.exp(beta) * 10) / 10;
      if (ok.memory) {
        if (vram.gb != null) gta.vramGb = Math.round(vram.gb * 10) / 10;
        if (ram.gb != null) gta.ramGb = Math.round(ram.gb);
      }
    }
    const people = new Set(xs.map((x) => x.user)).size;
    const byVendor = {};
    for (const v of ['NVIDIA', 'AMD', 'Intel']) {
      const vs = perfRows.filter((x) => x.vendor === v);
      if (vs.length >= 3) byVendor[v] = { reports: vs.length, fps: Math.round(Math.exp(weightedMedian(vs.map((x) => [beta + (x.z.perf || 0) * state.sigma.perf, wOf(x)]))) * 10) / 10 };
    }
    // Crashes per hour, pooled over all play time (most sessions have no crash, so a median would say 0).
    // Reports whose fps was far off count less here too.
    const crash = ladder.best >= ladderIdx('world') ? xs.filter((x) => x.crashes != null && x.hours > 0) : [];
    const crashW = (x) => wOf(x) * (x.zw ?? 1);
    const crashHours = crash.reduce((s, x) => s + crashW(x) * x.hours, 0);
    const total = xs.reduce((s, x) => s + wOf(x), 0);
    builds[b] = {
      gta,
      lab: labScore(gta),
      testers: people,
      reports: xs.length,
      withEvidence: xs.filter((x) => x.ev >= 1).length,
      fpsRange: ok.perf ? [Math.round(Math.exp(beta - 1.96 * se) * 10) / 10, Math.round(Math.exp(beta + 1.96 * se) * 10) / 10] : null,
      // How many more independent reports each track needs before it counts.
      need: {
        perf: ok.perf ? 0 : Math.max(1, Math.ceil(cfg.minimum.perfNeff - perfNeff)),
        cards: Math.max(0, cfg.minimum.perfCards - cards),
        render: ok.render ? 0 : Math.max(1, Math.ceil(cfg.minimum.renderNeff - renderNeff)),
        memory: ok.memory ? 0 : Math.max(1, Math.ceil(cfg.minimum.memoryNeff - memNeff)),
      },
      worksShare: total && ladder.best ? Math.round((xs.filter((x) => x.reached >= ladder.best).reduce((s, x) => s + wOf(x), 0) / total) * 100) / 100 : 0,
      // Shown on the card, not scored (owner's call, 2026-11-29).
      crashesPerHour: crash.length >= 5 && crashHours > 0 ? Math.round((crash.reduce((s, x) => s + crashW(x) * x.crashes, 0) / crashHours) * 100) / 100 : null,
      memoryAtLeast: { vram: vram.atLeast, ram: ram.atLeast },
      features: Object.fromEntries(FEATURES.map((f) => {
        const rated = xs.filter((x) => x.inWorld && num(x.r.features?.[f.key]) != null);
        const tw = rated.reduce((s, x) => s + wOf(x), 0);
        return [f.key, tw ? Math.round((rated.reduce((s, x) => s + wOf(x) * clamp(+x.r.features[f.key], 0, 1), 0) / tw) * 100) / 100 : null];
      })),
      byVendor,
      // Many reports from accounts a few days old is how a brigade looks. The owner gets a flag; nothing is hidden.
      burst: xs.length >= cfg.burst.minReports && xs.filter((x) => x.newAccount).length / xs.length >= Math.max(cfg.burst.share, cfg.burst.vsAll * allNewShare),
    };
  }

  const outUsers = {};
  for (const x of rows) {
    const u = outUsers[x.user] || (outUsers[x.user] = { reliability: Math.round(state.rel(x.user) * 1000) / 1000, reports: 0, accurate: [], flagged: [] });
    u.reports += 1;
    const zs = Object.values(x.z);
    if (builds[x.build].testers >= 8 && zs.length && zs.every((z) => Math.abs(z) < 1.5)) u.accurate.push(x.r.id);
    if (zs.some((z) => Math.abs(z) > 4)) u.flagged.push(x.r.id);
  }

  // Each build's published result is its better mode (by trial score; RT on wins a tie), labelled with
  // which one it is, plus a short summary of both.
  const byBase = {};
  for (const [key, res] of Object.entries(builds)) {
    const [base, mode] = key.split('~');
    (byBase[base] || (byBase[base] = {}))[mode === 'rt' ? 'on' : 'off'] = res;
  }
  const merged = {};
  for (const [base, modes] of Object.entries(byBase)) {
    const pick = !modes.off || (modes.on && modes.on.lab.score >= modes.off.lab.score) ? 'on' : 'off';
    merged[base] = {
      ...modes[pick],
      rt: pick,
      testers: new Set(rows.filter((x) => x.r.base === base).map((x) => x.user)).size,
      modes: Object.fromEntries(Object.entries(modes).map(([m, res]) => [m, { score: res.lab.score, testers: res.testers, fps: res.gta.fps ?? null, render: res.gta.render ?? null }])),
    };
  }
  return {
    builds: merged, users: outUsers,
    model: {
      gpuExponent: Math.round(state.ag * 1000) / 1000, cpuExponent: Math.round(state.ac * 1000) / 1000,
      fpsSpread: Math.round(state.sigma.perf * 1000) / 1000,
      cardCorrections: Object.fromEntries([...state.cardFix].filter(([c, v]) => c && Math.abs(v) >= 0.03).map(([c, v]) => [c, Math.round(Math.exp(v) * 100) / 100])),
      reference: cfg.reference.label,
      reportsUsed: rows.length,
    },
  };
}

// ---------- 6. Points and levels ----------

export const POINTS = { report: 10, screenshot: 10, log: 25, pioneer: 5, accurate: 10 };
// What each Fluxer role needs. Levels need reliability as well as points, so a pile of made-up reports
// earns points but never the perks. A level is lost again if reliability drops below its bar.
export const LEVELS = [
  { level: 0, key: 'visitor', name: 'Visitor', needs: {} },
  { level: 1, key: 'tester', name: 'Tester', needs: { specs: true } },
  // 2026-11-30: three typed-in reports were enough, and the first day's Trusted Testers included people who
  // nominated joke builds. Requiring 2 reports with evidence stopped almost everyone (most testers can't take
  // 4K screenshots), so the owner made evidence optional but worth more: 50 points means 3 reports with 2
  // screenshots, 5 plain reports, or plain reports that hold up against everyone else's (+10 each).
  { level: 2, key: 'trusted', name: 'Trusted Tester', needs: { specs: true, builds: 3, points: 50, reliability: 0.6 } },
  { level: 3, key: 'veteran', name: 'Veteran Tester', needs: { specs: true, builds: 8, reports: 15, evidence: 3, reliability: 0.75, points: 300 } },
  { level: 4, key: 'lead', name: 'Lab Lead', needs: { specs: true, builds: 15, reports: 50, evidence: 10, reliability: 0.85, points: 1000 } },
];

export function reportPoints({ evidence = 0, pioneer = false }) {
  return POINTS.report + (evidence >= 2 ? POINTS.log : evidence >= 1 ? POINTS.screenshot : 0) + (pioneer ? POINTS.pioneer : 0);
}

// stats: { specs, builds (distinct builds reported), reports, evidence (reports with evidence), days, reliability, points }
export function levelFor(stats) {
  let got = LEVELS[0];
  for (const L of LEVELS) {
    const n = L.needs;
    const meets = (!n.specs || stats.specs) && (stats.builds || 0) >= (n.builds || 0) && (stats.reports || 0) >= (n.reports || 0)
      && (stats.evidence || 0) >= (n.evidence || 0) && (stats.days || 0) >= (n.days || 0)
      && (stats.reliability ?? 1) >= (n.reliability || 0) && (stats.points || 0) >= (n.points || 0);
    if (meets) got = L; else break;
  }
  return got;
}

// What's missing for the next level, in words, for the Lab's "me" page. atLeast: the level the tester
// already holds, when that's above what their stats earn (staff).
export function nextLevelGap(stats, atLeast = 0) {
  const cur = LEVELS[Math.max(atLeast || 0, levelFor(stats).level)];
  const next = LEVELS[cur.level + 1];
  if (!next) return null;
  const n = next.needs, gap = [];
  const more = (have, need, one, many) => { const d = need - (have || 0); if (d > 0) gap.push(`${d} more ${d === 1 ? one : many}`); };
  if (n.specs && !stats.specs) gap.push('add your PC specs');
  more(stats.builds, n.builds || 0, 'build tested', 'builds tested');
  more(stats.reports, n.reports || 0, 'report', 'reports');
  more(stats.evidence, n.evidence || 0, 'report with a screenshot or log', 'reports with a screenshot or log');
  if ((stats.days || 0) < (n.days || 0)) gap.push(`${Math.ceil(n.days - stats.days)} more days in the server`);
  const pointsBefore = gap.length;
  more(stats.points, n.points || 0, 'point', 'points');
  if (gap.length > pointsBefore) gap[gap.length - 1] += ` (a report earns ${POINTS.report}, +${POINTS.screenshot} with a screenshot, +${POINTS.log} with a frame-time log)`;
  if ((stats.reliability ?? 1) < (n.reliability || 0)) gap.push('reports closer to what others with similar PCs see');
  return { next, gap };
}
