// PortWatch Lab API, a Cloudflare Pages Function: every /api/lab/* request lands here.
// pages.yml's `wrangler pages deploy` compiles ./functions with the site, like functions/api/live.js.
//
// Fluxer has no slash commands, buttons or forms for bots yet (docs.fluxer.com, checked 2026-11-29), so
// testers fill in a proper form on portwatch-vi.xyz/lab/ instead, after "Log in with Fluxer" (OAuth2 with
// PKCE, scope identify). The bot only links here. Everything is stored in Cloudflare D1 (binding LAB_DB),
// not in the site's Supabase, which is already at its free-plan limits.
//
// Settings (Cloudflare dashboard → the Pages project → Settings → Variables and secrets):
//   FLUXER_CLIENT_ID, FLUXER_CLIENT_SECRET   the Fluxer application (redirect URI https://portwatch-vi.xyz/api/lab/callback)
//   FLUXER_BOT_TOKEN                         the same application's bot, in the server with Manage Roles
//   FLUXER_GUILD_ID                          the PortWatch Lab server
//   LAB_ROLES                                JSON from fluxer/setup-server.ps1: {"tester":"…","trusted":"…","veteran":"…","lead":"…"}
//   LAB_EVIDENCE_CHANNEL                     the #evidence channel id
//   LAB_SESSION_SECRET                       any long random string
//   LAB_ADMIN_TOKEN                          another long random string, shared with the bot and the GitHub Action
//   optional: FLUXER_API (default https://fluxer.com/api/v1), FLUXER_AUTHORIZE_URL, LAB_INVITE_URL,
//             LAB_WEBHOOK_NOMINATIONS, LAB_WEBHOOK_TESTING, LAB_WEBHOOK_STAFF (webhook URLs for those channels)
import { checkReport, reportPoints, levelFor, nextLevelGap, evidenceSizeOk, LEVELS, POINTS, SETTINGS_RULE, LADDER, PICTURE_STEPS, FEATURES } from '../../../assets/js/lab-engine.js';
import { findGpu, findCpu } from '../../../assets/js/lab-hardware.js';

const DAY = 864e5;
const ENDORSEMENTS_NEEDED = 5; // Trusted Testers count 1, Veterans and Lab Leads 2
const LIMITS = { report: [20, DAY], nominate: [3, DAY], endorse: [30, DAY], rig: [10, DAY], flag: [10, DAY] };

// ---------- small helpers ----------

const json = (body, status = 200, headers = {}) => new Response(JSON.stringify(body), {
  status, headers: { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store', ...headers },
});
const fail = (status, error, extra = {}) => json({ error, ...extra }, status);
const enc = new TextEncoder();
const b64u = (buf) => btoa(String.fromCharCode(...new Uint8Array(buf))).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
const b64uText = (s) => b64u(enc.encode(s));
const unb64uText = (s) => new TextDecoder().decode(Uint8Array.from(atob(s.replace(/-/g, '+').replace(/_/g, '/')), (c) => c.charCodeAt(0)));
const randomToken = (n = 32) => b64u(crypto.getRandomValues(new Uint8Array(n)));

async function hmac(secret, text) {
  const key = await crypto.subtle.importKey('raw', enc.encode(secret), { name: 'HMAC', hash: 'SHA-256' }, false, ['sign']);
  return b64u(await crypto.subtle.sign('HMAC', key, enc.encode(text)));
}
function sameText(a, b) {
  if (typeof a !== 'string' || typeof b !== 'string' || a.length !== b.length) return false;
  let d = 0;
  for (let i = 0; i < a.length; i++) d |= a.charCodeAt(i) ^ b.charCodeAt(i);
  return d === 0;
}
async function seal(env, obj) { const body = b64uText(JSON.stringify(obj)); return `${body}.${await hmac(env.LAB_SESSION_SECRET, body)}`; }
async function unseal(env, token) {
  if (!token || !env.LAB_SESSION_SECRET) return null;
  const [body, sig] = token.split('.');
  if (!body || !sig || !sameText(sig, await hmac(env.LAB_SESSION_SECRET, body))) return null;
  try { const v = JSON.parse(unb64uText(body)); return v.exp > Date.now() ? v : null; } catch { return null; }
}
const cookie = (req, name) => (req.headers.get('Cookie') || '').split(/;\s*/).map((c) => c.split('=')).find(([k]) => k === name)?.slice(1).join('=') || null;
const setCookie = (name, value, maxAge) => `${name}=${value}; Path=/; Max-Age=${maxAge}; HttpOnly; Secure; SameSite=Lax`;

const api = (env) => (env.FLUXER_API || 'https://fluxer.com/api/v1').replace(/\/$/, '');
async function fluxer(env, path, init = {}) {
  const res = await fetch(`${api(env)}${path}`, {
    ...init,
    headers: { Authorization: `Bot ${env.FLUXER_BOT_TOKEN}`, 'Content-Type': 'application/json', 'User-Agent': 'PortWatchLab (portwatch-vi.xyz, 1.0)', ...(init.headers || {}) },
    signal: init.signal || AbortSignal.timeout(8000),
  });
  if (res.status === 204) return { ok: true, status: 204, body: null };
  let body = null;
  try { body = await res.json(); } catch { /* empty */ }
  return { ok: res.ok, status: res.status, body };
}
async function webhook(url, content) {
  if (!url) return;
  try { await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ content: content.slice(0, 1900), allowed_mentions: { parse: [] } }), signal: AbortSignal.timeout(5000) }); } catch { /* the post is a courtesy */ }
}

async function limited(env, what, who) {
  const [max, windowMs] = LIMITS[what];
  const key = `${what}:${who}`;
  const now = Date.now();
  const row = await env.LAB_DB.prepare('SELECT n, reset_at FROM rate WHERE key = ?').bind(key).first();
  if (!row || row.reset_at < now) { await env.LAB_DB.prepare('INSERT OR REPLACE INTO rate (key, n, reset_at) VALUES (?, 1, ?)').bind(key, now + windowMs).run(); return false; }
  if (row.n >= max) return true;
  await env.LAB_DB.prepare('UPDATE rate SET n = n + 1 WHERE key = ?').bind(key).run();
  return false;
}

// Writes from a page must come from the Lab itself, as JSON: that stops other sites posting with the tester's cookie.
function badOrigin(req, env) {
  const want = env.LAB_ORIGIN || new URL(req.url).origin;
  return req.headers.get('Origin') !== want || !(req.headers.get('Content-Type') || '').includes('application/json');
}
const isAdmin = (req, env) => Boolean(env.LAB_ADMIN_TOKEN) && sameText(req.headers.get('Authorization') || '', `Bearer ${env.LAB_ADMIN_TOKEN}`);

// ---------- users, stats and roles ----------

async function statsFor(env, user) {
  const r = await env.LAB_DB.prepare(`SELECT COUNT(*) AS reports, COUNT(DISTINCT build_id) AS builds, SUM(CASE WHEN evidence >= 1 THEN 1 ELSE 0 END) AS evidence
    FROM reports WHERE user_id = ? AND flagged = 0`).bind(user.id).first();
  const rigs = await env.LAB_DB.prepare('SELECT COUNT(*) AS n FROM rigs WHERE user_id = ?').bind(user.id).first();
  return {
    specs: (rigs?.n || 0) > 0, builds: r?.builds || 0, reports: r?.reports || 0, evidence: r?.evidence || 0,
    days: user.joined_at ? (Date.now() - user.joined_at) / DAY : 0, reliability: user.reliability ?? 1, points: user.points || 0,
  };
}

// Recomputes a tester's level; when it changes, queues the Fluxer role change and tries it straight away.
async function relevel(env, userId, ctx) {
  const user = await env.LAB_DB.prepare('SELECT * FROM users WHERE id = ?').bind(userId).first();
  if (!user) return null;
  const stats = await statsFor(env, user);
  const earned = levelFor(stats).level;
  // Floors that the stats can't take away: staff are Trusted Testers at least, and a level staff granted by
  // hand (!grant, or the 2026-11-30 restore for testers who had Trusted before it needed evidence) stays.
  await ensureGrants(env);
  const granted = (await env.LAB_DB.prepare('SELECT level FROM grants WHERE user_id = ?').bind(userId).first())?.level || 0;
  const level = user.untrusted ? Math.min(1, earned) : Math.max(earned, user.staff ? 2 : 0, granted);
  if (level !== user.level) {
    await env.LAB_DB.batch([
      env.LAB_DB.prepare('UPDATE users SET level = ?, updated_at = ? WHERE id = ?').bind(level, Date.now(), userId),
      env.LAB_DB.prepare('INSERT OR REPLACE INTO role_queue (user_id, level, at) VALUES (?, ?, ?)').bind(userId, level, Date.now()),
    ]);
    if (ctx) ctx.waitUntil(syncRoles(env, 4));
  }
  return { level, stats };
}

// Sends queued role changes to Fluxer: a tester holds every level role up to their own, so channel
// permissions only ever name the lowest level that may use a channel.
async function syncRoles(env, max = 8) {
  let roles;
  try { roles = JSON.parse(env.LAB_ROLES || '{}'); } catch { return { done: 0, error: 'LAB_ROLES is not valid JSON' }; }
  const queue = await env.LAB_DB.prepare('SELECT user_id, level FROM role_queue ORDER BY at LIMIT ?').bind(max).all();
  let done = 0;
  for (const { user_id: uid, level } of queue.results || []) {
    let ok = true;
    for (const L of LEVELS.slice(1)) {
      const roleId = roles[L.key];
      if (!roleId) continue;
      const res = await fluxer(env, `/guilds/${env.FLUXER_GUILD_ID}/members/${uid}/roles/${roleId}`, { method: L.level <= level ? 'PUT' : 'DELETE' });
      if (res.status === 429) return { done, waiting: true };
      if (!res.ok && res.status !== 404) ok = false;
    }
    if (ok) { await env.LAB_DB.prepare('DELETE FROM role_queue WHERE user_id = ? AND level = ?').bind(uid, level).run(); done++; }
  }
  return { done };
}

// ---------- who may send anything (owner, 2026-11-30: "make sure banned users can't submit anything") ----------
// Sessions last 30 days and used to be checked against the Fluxer server only at sign-in, so someone banned
// afterwards could keep sending. Now every form (PC, report, nomination, endorsement, flag) checks two things:
// the Lab's own ban list (the owner's !labban, and Fluxer bans the bot passes on), and that they're still a
// member of the server.
let bansReady = null;
function ensureBans(env) {
  bansReady ||= env.LAB_DB.prepare('CREATE TABLE IF NOT EXISTS bans (user_id TEXT PRIMARY KEY, reason TEXT, by TEXT, at INTEGER NOT NULL)')
    .run().catch((e) => { bansReady = null; throw e; });
  return bansReady;
}
// The ban's reason ('' if none was given), or null when they aren't banned.
async function banReason(env, uid) {
  await ensureBans(env);
  const b = await env.LAB_DB.prepare('SELECT reason FROM bans WHERE user_id = ?').bind(uid).first();
  return b ? b.reason || '' : null;
}
// Still in the Fluxer server? Asked at most every 10 minutes per user and isolate. Fluxer answers 404 for
// someone who left, was kicked or was banned. When Fluxer doesn't answer (it was slow on and off on
// 2026-11-30), the last answer stands, or they're let through: they were a member when they signed in.
const MEMBER_TTL = 10 * 60e3;
const memberMemo = new Map();
async function stillMember(env, uid) {
  const hit = memberMemo.get(uid);
  if (hit && Date.now() - hit.at < MEMBER_TTL) return hit.ok;
  let ok = null;
  try {
    const m = await fluxer(env, `/guilds/${env.FLUXER_GUILD_ID}/members/${uid}`, { signal: AbortSignal.timeout(3000) });
    if (m.ok) ok = true;
    else if (m.status === 404) ok = false;
  } catch { /* no answer */ }
  if (ok === null) return hit ? hit.ok : true;
  if (memberMemo.size > 5000) memberMemo.clear();
  memberMemo.set(uid, { ok, at: Date.now() });
  return ok;
}

async function currentUser(req, env) {
  const s = await unseal(env, cookie(req, 'pwlab'));
  if (!s) return null;
  return env.LAB_DB.prepare('SELECT * FROM users WHERE id = ?').bind(s.u).first();
}

// ---------- routes ----------

async function login(req, env) {
  const url = new URL(req.url);
  const state = randomToken(16), verifier = randomToken(48);
  const challenge = b64u(await crypto.subtle.digest('SHA-256', enc.encode(verifier)));
  const next = (url.searchParams.get('next') || '/lab/').startsWith('/lab/') ? url.searchParams.get('next') || '/lab/' : '/lab/';
  const auth = new URL(env.FLUXER_AUTHORIZE_URL || `${api(env)}/oauth2/authorize`);
  Object.entries({ response_type: 'code', client_id: env.FLUXER_CLIENT_ID, redirect_uri: `${url.origin}/api/lab/callback`, scope: 'identify', state, code_challenge: challenge, code_challenge_method: 'S256' })
    .forEach(([k, v]) => auth.searchParams.set(k, v));
  return new Response(null, { status: 302, headers: { Location: auth.toString(), 'Set-Cookie': setCookie('pwlab_oauth', await seal(env, { state, verifier, next, exp: Date.now() + 10 * 60e3 }), 600) } });
}

async function callback(req, env) {
  const url = new URL(req.url);
  const saved = await unseal(env, cookie(req, 'pwlab_oauth'));
  const back = (msg) => new Response(null, { status: 302, headers: { Location: `/lab/#error=${encodeURIComponent(msg)}`, 'Set-Cookie': setCookie('pwlab_oauth', '', 0) } });
  if (!saved || !sameText(url.searchParams.get('state') || '', saved.state)) return back('Your sign-in expired. Try again.');
  const tok = await fetch(`${api(env)}/oauth2/token`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
    body: new URLSearchParams({ grant_type: 'authorization_code', code: url.searchParams.get('code') || '', redirect_uri: `${url.origin}/api/lab/callback`, code_verifier: saved.verifier, client_id: env.FLUXER_CLIENT_ID, client_secret: env.FLUXER_CLIENT_SECRET }),
  }).then((r) => (r.ok ? r.json() : null)).catch(() => null);
  if (!tok?.access_token) return back('Fluxer did not accept the sign-in. Try again.');
  const me = await fetch(`${api(env)}/oauth2/userinfo`, { headers: { Authorization: `Bearer ${tok.access_token}` } }).then((r) => (r.ok ? r.json() : null)).catch(() => null);
  const uid = String(me?.id || me?.sub || '');
  if (!/^\d{5,30}$/.test(uid)) return back('Could not read your Fluxer account.');
  // Only members of the Lab server can test. Their join date sets how much their first reports count.
  const member = await fluxer(env, `/guilds/${env.FLUXER_GUILD_ID}/members/${uid}`);
  if (!member.ok) return back(`Join the PortWatch Lab server on Fluxer first${env.LAB_INVITE_URL ? `: ${env.LAB_INVITE_URL}` : ''}.`);
  if ((await banReason(env, uid)) !== null) return back('You\'re banned from the PortWatch Lab.');
  const joined = Date.parse(member.body?.joined_at) || Date.now();
  const name = String(me.global_name || me.username || me.preferred_username || 'Tester').slice(0, 40);
  const now = Date.now();
  await env.LAB_DB.prepare(`INSERT INTO users (id, name, joined_at, first_seen, updated_at) VALUES (?, ?, ?, ?, ?)
    ON CONFLICT(id) DO UPDATE SET name = excluded.name, joined_at = MIN(COALESCE(users.joined_at, excluded.joined_at), excluded.joined_at), updated_at = excluded.updated_at`).bind(uid, name, joined, now, now).run();
  const session = await seal(env, { u: uid, exp: now + 30 * DAY });
  const headers = new Headers({ Location: saved.next || '/lab/' });
  headers.append('Set-Cookie', setCookie('pwlab', session, 30 * 86400));
  headers.append('Set-Cookie', setCookie('pwlab_oauth', '', 0));
  return new Response(null, { status: 302, headers });
}

async function me(req, env) {
  const user = await currentUser(req, env);
  if (!user) return json({ signedIn: false });
  const rigs = await env.LAB_DB.prepare('SELECT id, label, gpu, gpu_vram, cpu, ram, os FROM rigs WHERE user_id = ? ORDER BY id').bind(user.id).all();
  const reports = await env.LAB_DB.prepare(`SELECT r.id, r.build_id, b.name AS build_name, r.at, r.evidence, r.points, r.bonus, r.flagged FROM reports r JOIN builds b ON b.id = r.build_id
    WHERE r.user_id = ? ORDER BY r.at DESC LIMIT 50`).bind(user.id).all();
  const stats = await statsFor(env, user);
  // What they've endorsed and flagged, so the builds list shows "Take back" and "Flagged" on those.
  await ensureFlags(env);
  const [endorsed, flagged] = await env.LAB_DB.batch([
    env.LAB_DB.prepare('SELECT build_id FROM endorsements WHERE user_id = ?').bind(user.id),
    env.LAB_DB.prepare('SELECT build_id FROM flags WHERE user_id = ?').bind(user.id),
  ]);
  return json({
    signedIn: true,
    banned: await banReason(env, user.id), // null, or the reason ('' if none): the page says they can't send
    endorsed: (endorsed.results || []).map((r) => r.build_id), flagged: (flagged.results || []).map((r) => r.build_id),
    user: { id: user.id, name: user.name, points: user.points, level: LEVELS[user.level], joinedAt: user.joined_at },
    next: nextLevelGap(stats, user.level), stats: { ...stats, reliability: undefined },
    rigs: rigs.results || [], reports: reports.results || [], rule: SETTINGS_RULE,
  });
}

async function saveRig(req, env, user, ctx) {
  const b = await req.json().catch(() => ({}));
  if (b.delete) {
    const used = await env.LAB_DB.prepare('SELECT COUNT(*) AS n FROM reports WHERE rig_id = ?').bind(b.delete).first();
    if (used?.n) return fail(400, 'This PC has reports, so it stays. Add a new one instead.');
    await env.LAB_DB.prepare('DELETE FROM rigs WHERE id = ? AND user_id = ?').bind(b.delete, user.id).run();
    return json({ ok: true });
  }
  const gpu = findGpu(b.gpu), cpu = findCpu(b.cpu);
  if (!gpu) return fail(400, 'Pick your graphics card from the list.');
  if (!cpu) return fail(400, 'Pick your processor from the list.');
  const ram = Number(b.ram);
  if (![8, 12, 16, 24, 32, 48, 64, 96, 128].includes(ram)) return fail(400, 'Pick how much RAM your PC has.');
  const label = String(b.label || 'My PC').trim().slice(0, 30) || 'My PC';
  const count = await env.LAB_DB.prepare('SELECT COUNT(*) AS n FROM rigs WHERE user_id = ?').bind(user.id).first();
  const existing = await env.LAB_DB.prepare('SELECT id FROM rigs WHERE user_id = ? AND label = ?').bind(user.id, label).first();
  if (!existing && (count?.n || 0) >= 3) return fail(400, 'You can add up to 3 PCs.');
  if (await limited(env, 'rig', user.id)) return fail(429, 'Too many changes today. Try again tomorrow.');
  // A PC that already has reports keeps its specs: changing them would rewrite old reports. Add a new one instead.
  if (existing) {
    const used = await env.LAB_DB.prepare('SELECT COUNT(*) AS n FROM reports WHERE rig_id = ?').bind(existing.id).first();
    if (used?.n) return fail(400, 'This PC already has reports, so its specs are locked. Add it again under a new name if you upgraded.');
  }
  await env.LAB_DB.prepare(`INSERT INTO rigs (user_id, label, gpu, gpu_vram, cpu, ram, os, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(user_id, label) DO UPDATE SET gpu = excluded.gpu, gpu_vram = excluded.gpu_vram, cpu = excluded.cpu, ram = excluded.ram, os = excluded.os`)
    .bind(user.id, label, gpu.name, gpu.vram, cpu.name, ram, ['Windows 11', 'Windows 10', 'Linux'].includes(b.os) ? b.os : 'Other', Date.now()).run();
  // With ctx, a level change (saving a first PC makes a Tester) sends the Fluxer role straight away
  // instead of waiting for the bot's or the scoring run's pass over the queue.
  return json({ ok: true, level: (await relevel(env, user.id, ctx))?.level });
}

async function builds(req, env) {
  const rows = await env.LAB_DB.prepare(`SELECT b.id, b.name, b.repo, b.effort_id, b.status, b.created_at, b.testing_at,
      (SELECT COUNT(*) FROM endorsements e WHERE e.build_id = b.id) AS endorsements,
      (SELECT COUNT(DISTINCT r.user_id) FROM reports r WHERE r.build_id = b.id) AS testers
    FROM builds b WHERE b.status IN ('nominated', 'testing', 'held') ORDER BY b.status = 'testing' DESC, b.created_at DESC LIMIT 200`).all();
  return json({ builds: rows.results || [], endorsementsNeeded: ENDORSEMENTS_NEEDED }, 200, { 'Cache-Control': 'public, max-age=60' });
}

// Checks a screenshot posted in #evidence: the tester's own message, with a 4K image (3840×2160, the
// output of the 1440p-upscaled-to-4K rule), posted
// while the build was being tested, and not used for another report.
async function checkScreenshot(env, link, user, build, key) {
  const ids = String(link || '').match(/(\d{5,30})\/(\d{5,30})\/?(?:[?#].*)?$/);
  if (!ids) return { ok: false, why: 'That doesn\'t look like a link to a Fluxer message. In #evidence, use "Copy message link".' };
  const [, channelId, messageId] = ids;
  if (channelId !== env.LAB_EVIDENCE_CHANNEL) return { ok: false, why: 'The screenshot must be posted in #evidence.' };
  const used = await env.LAB_DB.prepare('SELECT report_key FROM evidence_used WHERE message_id = ?').bind(messageId).first();
  if (used && used.report_key !== key) return { ok: false, why: 'That screenshot already backs another report.' };
  const msg = await fluxer(env, `/channels/${channelId}/messages/${messageId}`);
  if (!msg.ok) return { ok: false, why: 'Could not find that message. Is it still in #evidence?' };
  if (String(msg.body?.author?.id) !== user.id) return { ok: false, why: 'That screenshot was posted by someone else.' };
  const img = (msg.body?.attachments || []).find((a) => /^image\//.test(a.content_type || '') || /\.(png|jpe?g|webp)$/i.test(a.filename || ''));
  if (!img) return { ok: false, why: 'That message has no screenshot attached.' };
  const size = img.width && img.height ? `${img.width}x${img.height}` : null;
  if (img.width && img.height && !evidenceSizeOk(img.width, img.height)) return { ok: false, size, why: `The screenshot is ${img.width}×${img.height}, so the game wasn't outputting 4K (that's usually your screen's size). On a 1440p or 1080p screen, turn on DSR (NVIDIA) or VSR (AMD) and play at 3840×2160: see "No 4K screen?" at the top of the report form.` };
  const at = Date.parse(msg.body?.timestamp || '') || 0;
  if (build.testing_at && at && at < build.testing_at - DAY) return { ok: false, size, why: 'That screenshot is older than this build\'s testing round.' };
  return { ok: true, size, messageId };
}

async function submitReport(req, env, user, ctx) {
  const b = await req.json().catch(() => null);
  if (!b) return fail(400, 'Could not read the report.');
  const build = await env.LAB_DB.prepare("SELECT * FROM builds WHERE id = ? AND status = 'testing'").bind(String(b.build || '')).first();
  if (!build) return fail(400, 'That build is not open for testing.');
  const rig = await env.LAB_DB.prepare('SELECT * FROM rigs WHERE id = ? AND user_id = ?').bind(Number(b.rig), user.id).first();
  if (!rig) return fail(400, 'Pick one of your PCs, or add your specs first.');
  if (await limited(env, 'report', user.id)) return fail(429, 'That\'s 20 reports today. Come back tomorrow.');
  const n = (v) => (v === '' || v == null ? null : Number(v));
  const report = {
    user: user.id, build: build.id, at: Date.now(), buildCreatedAt: build.created_at, exeName: build.exe_name,
    rig: { gpu: rig.gpu, gpuVram: rig.gpu_vram, cpu: rig.cpu, ram: rig.ram },
    native1440: b.native1440 === true, upscaler: b.upscaler || 'none', frameGen: b.frameGen || 'none', rt: b.rt === 'on' || b.rt === 'off' ? b.rt : null,
    reached: String(b.reached || ''), minutes: n(b.minutes), crashes: n(b.crashes),
    fps: { avg: n(b.fps?.avg), low: n(b.fps?.low), max: n(b.fps?.max) },
    vramUsed: n(b.vramUsed), vramOut: b.vramOut === true, ramUsed: n(b.ramUsed), ramOut: b.ramOut === true,
    picture: n(b.picture), features: Object.fromEntries(Object.entries(b.features || {}).filter(([, v]) => [0, 0.5, 1].includes(v)).slice(0, 20)),
    version: String(b.version || '').slice(0, 60), note: String(b.note || '').slice(0, 500),
    log: b.log && typeof b.log === 'object' ? { avg: n(b.log.avg), low1: n(b.log.low1), frames: n(b.log.frames), seconds: n(b.log.seconds), cov: n(b.log.cov), generated: n(b.log.generated), app: String(b.log.app || '').slice(0, 80) } : null,
  };
  const check = checkReport(report);
  if (!check.ok) return fail(400, 'This report can\'t be accepted.', { issues: check.issues });
  // Evidence: a frame-time log (read in the browser) and/or a screenshot in #evidence the API checks itself.
  let evidence = 0, shot = null, warnings = check.issues.filter((i) => !i.hard).map((i) => i.t);
  if (report.log && report.log.frames >= 300 && report.log.seconds >= 60) evidence = 2;
  if (b.screenshot) {
    shot = await checkScreenshot(env, b.screenshot, user, build, `${user.id}|${build.id}|${report.rt}`);
    if (shot.ok) evidence = Math.max(evidence, 1); else warnings.push(`Screenshot not counted: ${shot.why}`);
    // Kept with the report so staff can see why screenshots fail (testers said they "struggle to register").
    report.shot = { ok: shot.ok, why: shot.ok ? null : shot.why, size: shot.size || null };
  }
  const before = await env.LAB_DB.prepare('SELECT COUNT(*) AS n FROM reports WHERE build_id = ?').bind(build.id).first();
  const pioneer = (before?.n || 0) < 10;
  const points = reportPoints({ evidence, pioneer });
  const old = await env.LAB_DB.prepare('SELECT id, points, bonus, at FROM reports WHERE user_id = ? AND build_id = ? AND rig_id = ? AND rt = ?').bind(user.id, build.id, rig.id, report.rt).first();
  const stmts = [
    env.LAB_DB.prepare(`INSERT INTO reports (user_id, build_id, rig_id, rt, version, at, data, evidence, points) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
      ON CONFLICT(user_id, build_id, rig_id, rt) DO UPDATE SET version = excluded.version, at = excluded.at, data = excluded.data, evidence = excluded.evidence, points = excluded.points, bonus = 0, flagged = 0`)
      .bind(user.id, build.id, rig.id, report.rt, report.version, report.at, JSON.stringify(report), evidence, points),
    // A replaced report gives back its old points first, so resubmitting doesn't farm points.
    env.LAB_DB.prepare('UPDATE users SET points = points - ? + ?, updated_at = ? WHERE id = ?').bind(old ? old.points + old.bonus : 0, points, Date.now(), user.id),
  ];
  if (shot?.ok) stmts.push(env.LAB_DB.prepare('INSERT OR REPLACE INTO evidence_used (message_id, report_key) VALUES (?, ?)').bind(shot.messageId, `${user.id}|${build.id}|${report.rt}`));
  await env.LAB_DB.batch(stmts);
  const lv = await relevel(env, user.id, ctx);
  return json({ ok: true, points, evidence, warnings, level: LEVELS[lv?.level ?? 0], replaced: Boolean(old) });
}

const slug = (s) => String(s).toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '').slice(0, 40);

// Looks a repository up on GitHub: { full_name, private, archived, size }, null when there's no public one,
// or { down: true }. Without a token, API calls from Cloudflare share GitHub's 60-an-hour limit with every
// other site on the same addresses and are often refused (the first real nomination, 2026-11-30, hit this),
// so then the public page is asked instead: it answers 200 only for a public repository. GITHUB_TOKEN
// (optional, a fine-grained token with no permissions) gives the Lab its own limit.
async function githubRepo(env, repo) {
  const headers = { 'User-Agent': 'PortWatchLab', Accept: 'application/vnd.github+json', ...(env.GITHUB_TOKEN ? { Authorization: `Bearer ${env.GITHUB_TOKEN}` } : {}) };
  const res = await fetch(`https://api.github.com/repos/${repo}`, { headers, signal: AbortSignal.timeout(6000) }).catch(() => null);
  if (res?.ok) return res.json();
  if (res?.status === 404) return null;
  const page = await fetch(`https://github.com/${repo}`, { method: 'HEAD', headers: { 'User-Agent': 'PortWatchLab' }, signal: AbortSignal.timeout(6000) }).catch(() => null);
  if (page?.ok) return { full_name: decodeURIComponent(new URL(page.url).pathname).replace(/^\/|\/$/g, '') || repo, private: false, archived: false, size: null };
  if (page?.status === 404) return null;
  return { down: true };
}

async function nominate(req, env, user, ctx) {
  if (user.level < 2) return fail(403, 'Nominating needs the Trusted Tester level: test 3 builds and earn 50 points first (screenshots and logs earn extra).');
  const b = await req.json().catch(() => ({}));
  const repo = String(b.repo || '').trim().replace(/^https?:\/\/github\.com\//i, '').replace(/\.git$|\/$/g, '');
  if (!/^[A-Za-z0-9_.-]{1,39}\/[A-Za-z0-9_.-]{1,100}$/.test(repo)) return fail(400, 'Give the build\'s public GitHub repository, like owner/name. No download links.');
  const reason = String(b.reason || '').trim().slice(0, 500);
  if (reason.length < 20) return fail(400, 'Say in a sentence or two why it deserves testing.');
  const dupe = await env.LAB_DB.prepare('SELECT id, status FROM builds WHERE lower(repo) = lower(?)').bind(repo).first();
  if (dupe) return fail(400, `Already ${dupe.status === 'rejected' ? 'turned down' : 'on the list'} as "${dupe.id}".`);
  // PortWatch's own lists: tracked efforts go straight to testing; copies, spam and download lures are refused.
  let tracker = null;
  try { tracker = await env.ASSETS.fetch(new Request(new URL('/data/tracker.json', req.url))).then((r) => r.json()); } catch { /* checked again by the owner */ }
  const lower = repo.toLowerCase();
  const effort = tracker?.efforts?.find((e) => typeof e.repo === 'string' && e.repo.toLowerCase() === lower && !e.nuked);
  const banned = tracker && ((tracker.ignored || []).some((i) => String(i.repo).toLowerCase() === lower)
    || (tracker.flagged || []).some((g) => (g.members || []).some((m) => String(m).toLowerCase() === lower)));
  if (banned) return fail(400, 'PortWatch has already ruled this repository out (a copy, spam or a download lure).');
  const gh = await githubRepo(env, repo);
  if (gh?.down) return fail(503, 'GitHub isn\'t answering the Lab right now. Try again in a few minutes.');
  if (!gh || gh.private) return fail(400, 'There\'s no public GitHub repository at that address.');
  if (gh.archived) return fail(400, 'That repository is archived.');
  if (gh.size != null && gh.size < 50) return fail(400, 'That repository has almost no code.');
  // The shown name is the repository's own name, not free text: the first day brought a joke build named
  // to offend (2026-11-30). Staff can rename a build with !open.
  const name = String(gh.full_name || repo).split('/')[1].slice(0, 40);
  const id = effort?.id || slug(name) || slug(repo);
  const now = Date.now();
  // Only nominations that went through count towards the day's limit, so a refused try costs nothing.
  const today = await env.LAB_DB.prepare('SELECT COUNT(*) AS n FROM builds WHERE nominated_by = ? AND created_at > ?').bind(user.id, now - LIMITS.nominate[1]).first();
  if ((today?.n || 0) >= LIMITS.nominate[0]) return fail(429, `That's ${LIMITS.nominate[0]} nominations today.`);
  await env.LAB_DB.prepare(`INSERT INTO builds (id, name, repo, effort_id, exe_name, status, nominated_by, reason, created_at, testing_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`)
    .bind(id, effort?.name || name, gh.full_name, effort?.id || null, String(b.exeName || '').slice(0, 60) || null, effort ? 'testing' : 'nominated', user.id, reason, now, effort ? now : null).run();
  ctx.waitUntil(webhook(effort ? env.LAB_WEBHOOK_TESTING : env.LAB_WEBHOOK_NOMINATIONS, effort
    ? `🧪 **${effort.name}** is open for testing (already on PortWatch). Report at <https://portwatch-vi.xyz/lab/#report/${id}>`
    : `📥 New nomination: **${name}** (github.com/${gh.full_name}) by ${user.name}.\nTrusted Testers can endorse it at <https://portwatch-vi.xyz/lab/#builds>. It opens for testing at ${ENDORSEMENTS_NEEDED} endorsement points.`));
  return json({ ok: true, id, status: effort ? 'testing' : 'nominated' });
}

async function endorse(req, env, user, ctx) {
  if (user.level < 2) return fail(403, 'Endorsing needs the Trusted Tester level.');
  const b = await req.json().catch(() => ({}));
  const build = await env.LAB_DB.prepare("SELECT * FROM builds WHERE id = ? AND status = 'nominated'").bind(String(b.build || '')).first();
  if (!build) return fail(400, 'That build isn\'t waiting for endorsements.');
  if (build.nominated_by === user.id) return fail(400, 'You can\'t endorse your own nomination.');
  if (await limited(env, 'endorse', user.id)) return fail(429, 'Too many endorsements today.');
  await env.LAB_DB.prepare('INSERT OR IGNORE INTO endorsements (build_id, user_id, at) VALUES (?, ?, ?)').bind(build.id, user.id, Date.now()).run();
  const sum = await env.LAB_DB.prepare('SELECT COALESCE(SUM(CASE WHEN u.level >= 3 THEN 2 ELSE 1 END), 0) AS pts FROM endorsements e JOIN users u ON u.id = e.user_id WHERE e.build_id = ? AND u.untrusted = 0').bind(build.id).first();
  let status = 'nominated';
  if ((sum?.pts || 0) >= ENDORSEMENTS_NEEDED) {
    status = 'testing';
    await env.LAB_DB.prepare("UPDATE builds SET status = 'testing', testing_at = ? WHERE id = ?").bind(Date.now(), build.id).run();
    ctx.waitUntil(webhook(env.LAB_WEBHOOK_TESTING, `🧪 **${build.name}** is open for testing. Remember: 1440p upscaled to 4K, no frame generation. Report at <https://portwatch-vi.xyz/lab/#report/${build.id}>`));
  }
  return json({ ok: true, points: sum?.pts || 0, needed: ENDORSEMENTS_NEEDED, status });
}

// Taking an endorsement back, while the build is still waiting.
async function unendorse(req, env, user) {
  const b = await req.json().catch(() => ({}));
  const build = await env.LAB_DB.prepare("SELECT id FROM builds WHERE id = ? AND status = 'nominated'").bind(String(b.build || '')).first();
  if (!build) return fail(400, 'That build isn\'t waiting for endorsements any more.');
  const r = await env.LAB_DB.prepare('DELETE FROM endorsements WHERE build_id = ? AND user_id = ?').bind(build.id, user.id).run();
  if (!r.meta?.changes) return fail(400, 'You haven\'t endorsed it.');
  return json({ ok: true });
}

// ---------- flags: Trusted Testers holding a bad build back for staff ----------
// Added 2026-11-30 after a tester asked for a way to "dislike" builds. Flags never cancel endorsements
// (a group of fans could then keep a rival build shut for good). They carry a reason, go to staff in
// #mod-log, and FLAGS_TO_HOLD points put a build on hold until staff !open or !reject it. Builds already
// on PortWatch were checked by hand, so flags on them only reach staff.
const FLAG_REASONS = {
  fake: 'Fake or a joke', copy: 'A copy of another build', lure: 'Malware or a download lure',
  'not-gta': 'Not a GTA VI build', dead: 'Abandoned or broken repository',
};
const FLAGS_TO_HOLD = 2; // Trusted Testers count 1, Veterans and Lab Leads 2, as with endorsements
const STAFF_CHANNEL = (env) => env.LAB_STAFF_CHANNEL || '1576685598259810306'; // #mod-log

// Levels granted by staff: user_id → the lowest level they keep, whatever their stats say. Made on first
// use like flags, since it came after the first schema run.
let grantsReady = null;
function ensureGrants(env) {
  grantsReady ||= env.LAB_DB.prepare(`CREATE TABLE IF NOT EXISTS grants (user_id TEXT PRIMARY KEY, level INTEGER NOT NULL,
    reason TEXT, at INTEGER NOT NULL)`).run().catch((e) => { grantsReady = null; throw e; });
  return grantsReady;
}

// Warnings the bot hands out (automod or a staff !warn), kept here so they survive bot restarts. Every
// third one in WARN_DAYS days mutes the member (the bot does the muting). Made on first use.
const WARN_DAYS = 30;
let warningsReady = null;
function ensureWarnings(env) {
  warningsReady ||= env.LAB_DB.prepare(`CREATE TABLE IF NOT EXISTS warnings (id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL, reason TEXT NOT NULL, by TEXT, at INTEGER NOT NULL)`).run().catch((e) => { warningsReady = null; throw e; });
  return warningsReady;
}

// The flags table came after the first schema run, so the API makes it on first use, once per isolate.
let flagsReady = null;
function ensureFlags(env) {
  flagsReady ||= env.LAB_DB.prepare(`CREATE TABLE IF NOT EXISTS flags (build_id TEXT NOT NULL, user_id TEXT NOT NULL,
    reason TEXT NOT NULL, note TEXT, at INTEGER NOT NULL, PRIMARY KEY (build_id, user_id))`).run().catch((e) => { flagsReady = null; throw e; });
  return flagsReady;
}

async function flagBuild(req, env, user, ctx) {
  if (user.level < 2 || user.untrusted) return fail(403, 'Flagging needs the Trusted Tester level.');
  const b = await req.json().catch(() => ({}));
  const reason = String(b.reason || '');
  if (!Object.hasOwn(FLAG_REASONS, reason)) return fail(400, 'Pick why you\'re flagging it.');
  const note = String(b.note || '').trim().slice(0, 300);
  const build = await env.LAB_DB.prepare("SELECT * FROM builds WHERE id = ? AND status IN ('nominated', 'testing')").bind(String(b.build || '')).first();
  if (!build) return fail(400, 'That build isn\'t open or waiting.');
  if (build.nominated_by === user.id) return fail(400, 'That\'s your own nomination.');
  if (await limited(env, 'flag', user.id)) return fail(429, 'That\'s enough flags for today.');
  await ensureFlags(env);
  await env.LAB_DB.prepare('INSERT OR REPLACE INTO flags (build_id, user_id, reason, note, at) VALUES (?, ?, ?, ?, ?)').bind(build.id, user.id, reason, note || null, Date.now()).run();
  const sum = await env.LAB_DB.prepare('SELECT COALESCE(SUM(CASE WHEN u.level >= 3 THEN 2 ELSE 1 END), 0) AS pts FROM flags f JOIN users u ON u.id = f.user_id WHERE f.build_id = ? AND u.untrusted = 0').bind(build.id).first();
  const pts = sum?.pts || 0;
  const held = pts >= FLAGS_TO_HOLD && !build.effort_id;
  if (held) await env.LAB_DB.prepare("UPDATE builds SET status = 'held' WHERE id = ?").bind(build.id).run();
  const text = `🚩 **${user.name}** flagged **${build.name}** (github.com/${build.repo}): ${FLAG_REASONS[reason]}.${note ? ` "${note}"` : ''} ${pts} flag point${pts === 1 ? '' : 's'}.`
    + (held ? ` It's now **on hold**: \`!open ${build.id}\` or \`!reject ${build.id}\`.` : build.effort_id ? ' It\'s on PortWatch, so it stays open.' : '');
  ctx.waitUntil(fluxer(env, `/channels/${STAFF_CHANNEL(env)}/messages`, { method: 'POST', body: JSON.stringify({ content: text.slice(0, 1900), allowed_mentions: { parse: [] } }) }).catch(() => {}));
  return json({ ok: true, points: pts, held });
}

async function publicUser(env, id) {
  const u = await env.LAB_DB.prepare('SELECT id, name, points, level FROM users WHERE id = ?').bind(id).first();
  if (!u) return fail(404, 'No Lab profile yet.');
  const r = await env.LAB_DB.prepare('SELECT COUNT(*) AS reports, COUNT(DISTINCT build_id) AS builds FROM reports WHERE user_id = ? AND flagged = 0').bind(id).first();
  return json({ name: u.name, points: u.points, level: LEVELS[u.level], reports: r?.reports || 0, builds: r?.builds || 0 }, 200, { 'Cache-Control': 'public, max-age=60' });
}

// ---------- public stats: GET /api/lab/stats/<build>, for the Stats button on each build card ----------
// Plain descriptive numbers: what testers reported in the last 30 days, as they typed it. No tester names or
// ids, and nothing about how reports are weighted or checked (owner's call, 2026-11-29). The trial score on
// the card stays the number to quote. Each answer is kept for 5 minutes, first in this isolate, then in the
// data centre's cache, so page views don't each read D1.
const STATS_TTL = 5 * 60e3;
const STATS_DAYS = 30;
const statsMemo = new Map(); // build id -> { body, at, status }

const finite = (v) => (v === '' || v == null || !Number.isFinite(+v) ? null : +v);
const round1 = (v) => (v == null || !Number.isFinite(v) ? null : Math.round(v * 10) / 10);
const stepOf = (k) => Math.max(0, LADDER.indexOf(k));
function quantile(sorted, q) {
  if (!sorted.length) return null;
  const i = (sorted.length - 1) * q, lo = Math.floor(i), hi = Math.ceil(i);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (i - lo);
}
function spread(values) {
  const s = values.filter((v) => v != null && Number.isFinite(v)).sort((a, b) => a - b);
  return { n: s.length, median: round1(quantile(s, 0.5)), p25: round1(quantile(s, 0.25)), p75: round1(quantile(s, 0.75)) };
}
const groupBy = (xs, keyOf) => xs.reduce((m, x) => { const k = keyOf(x); if (k != null) (m.get(k) || m.set(k, []).get(k)).push(x); return m; }, new Map());
const fpsOf = (d) => finite(d.log?.avg) ?? finite(d.fps?.avg);
const lowOf = (d) => finite(d.log?.low1) ?? finite(d.fps?.low);
const inWorld = (x) => stepOf(x.d.reached) >= stepOf('world');
// Version labels are typed by testers and shown to everyone, so a label is named only when it looks like a
// commit or a release number, or when at least two testers typed it. The rest are counted under "other".
const VERSION_LIKE = /^(?:[0-9a-f]{7,40}|v?\d+(?:\.\d+){0,3}(?:[-+.][0-9a-z]{1,12})?)$/i;

// One ray-tracing mode's reports (`list`: [{ user, at, evidence, version, d }]) as chart-ready numbers.
function summariseMode(list) {
  const furthest = new Map();
  for (const x of list) furthest.set(x.user, Math.max(furthest.get(x.user) ?? 0, stepOf(x.d.reached)));
  const world = list.filter(inWorld);
  const fpsRows = world.map((x) => ({ x, fps: fpsOf(x.d) })).filter((r) => r.fps > 0);
  const top = Math.max(0, ...fpsRows.map((r) => r.fps));
  const width = [1, 2, 5, 10, 20, 50].find((w) => Math.floor(top / w) + 1 <= 16) || 50;
  const bins = Array(Math.floor(top / width) + 1).fill(0);
  for (const r of fpsRows) bins[Math.floor(r.fps / width)] += 1;
  const played = list.filter((x) => finite(x.d.minutes) > 0);
  const hours = played.reduce((s, x) => s + finite(x.d.minutes) / 60, 0);
  const crashes = played.reduce((s, x) => s + (finite(x.d.crashes) || 0), 0);
  const memory = (usedKey, outKey, capOf) => {
    const used = world.filter((x) => !x.d[outKey] && finite(x.d[usedKey]) > 0).map((x) => finite(x.d[usedKey]));
    const byCap = [...groupBy(world.filter((x) => x.d[outKey] || finite(x.d[usedKey]) > 0), (x) => capOf(x)).entries()]
      .map(([gb, xs]) => ({ gb, reports: xs.length, out: xs.filter((x) => x.d[outKey]).length, median: spread(xs.filter((x) => !x.d[outKey]).map((x) => finite(x.d[usedKey]))).median }))
      .sort((a, b) => a.gb - b.gb);
    return { ...spread(used), out: world.filter((x) => x.d[outKey]).length, answered: world.filter((x) => x.d[outKey] || finite(x.d[usedKey]) > 0).length, byCap };
  };
  const versions = [...groupBy(list, (x) => String(x.version || '').trim() || null).entries()].map(([v, xs]) => ({
    v, reports: xs.length, testers: new Set(xs.map((x) => x.user)).size, last: Math.floor(Math.max(...xs.map((x) => x.at)) / 36e5) * 36e5,
  }));
  const named = versions.filter((v) => VERSION_LIKE.test(v.v) || v.testers >= 2).sort((a, b) => b.last - a.last);
  const shown = named.slice(0, 8);
  return {
    testers: new Set(list.map((x) => x.user)).size,
    reports: list.length,
    hours: round1(hours),
    // How far it gets: testers by the furthest step they reached (their best report in this mode).
    ladder: LADDER.map((_, i) => [...furthest.values()].filter((s) => s === i).length),
    fps: {
      ...spread(fpsRows.map((r) => r.fps)),
      low: spread(world.map((x) => lowOf(x.d))).median,
      hist: { width, counts: bins },
      byCard: [...groupBy(fpsRows, (r) => r.x.d.rig?.gpu || null).entries()]
        .map(([card, rs]) => ({ card, n: rs.length, median: spread(rs.map((r) => r.fps)).median }))
        .sort((a, b) => b.n - a.n || b.median - a.median).slice(0, 12),
      daily: [...groupBy(fpsRows, (r) => new Date(r.x.at).toISOString().slice(0, 10)).entries()]
        .map(([day, rs]) => ({ day, n: rs.length, median: spread(rs.map((r) => r.fps)).median }))
        .sort((a, b) => (a.day < b.day ? -1 : 1)),
    },
    crashes: { total: crashes, sessions: played.length, crashFree: played.filter((x) => !finite(x.d.crashes)).length, perHour: hours > 0 ? Math.round((crashes / hours) * 100) / 100 : null },
    vram: memory('vramUsed', 'vramOut', (x) => finite(x.d.rig?.gpuVram)),
    ram: memory('ramUsed', 'ramOut', (x) => finite(x.d.rig?.ram)),
    picture: PICTURE_STEPS.map((p) => world.filter((x) => finite(x.d.picture) === p.v).length),
    features: Object.fromEntries(FEATURES.map((f) => [f.key, [1, 0.5, 0].map((v) => world.filter((x) => finite(x.d.features?.[f.key]) === v).length)])),
    evidence: [0, 1, 2, 3].map((e) => list.filter((x) => x.evidence === e).length),
    versions: { shown, other: list.length - shown.reduce((s, v) => s + v.reports, 0) },
  };
}

function summariseBuild(build, rows, at) {
  const list = rows.map((r) => {
    let d = {};
    try { d = JSON.parse(r.data) || {}; } catch { /* an unreadable report is skipped below */ }
    return { user: r.user_id, rt: r.rt, at: r.at, evidence: r.evidence, version: r.version, d };
  // Only reports that meet the current testing rule, the same ones the scores use: reports sent under the
  // first "1440p native" rule (before 2026-11-29 22:58 UTC) made the Stats view count ~3× the card's testers.
  }).filter((x) => x.d.reached && checkReport({ ...x.d, at: x.at, evidence: x.evidence }, at).ok);
  return {
    build: { id: build.id, name: build.name, status: build.status }, at, days: STATS_DAYS,
    totals: { testers: new Set(list.map((x) => x.user)).size, reports: list.length },
    modes: { off: summariseMode(list.filter((x) => x.rt !== 'on')), on: summariseMode(list.filter((x) => x.rt === 'on')) },
    // The latest reports, without who sent them; times are rounded down to the hour.
    recent: list.slice(0, 15).map((x) => ({
      at: Math.floor(x.at / 36e5) * 36e5, gpu: x.d.rig?.gpu || null, cpu: x.d.rig?.cpu || null, rt: x.rt,
      reached: x.d.reached, fps: inWorld(x) ? round1(fpsOf(x.d)) : null, low: inWorld(x) ? round1(lowOf(x.d)) : null,
    })),
  };
}

const statsReply = ({ body, at, status }, source) => new Response(body, {
  status,
  headers: {
    'Content-Type': 'application/json; charset=utf-8',
    'Cache-Control': `public, max-age=${Math.max(1, Math.ceil((at + STATS_TTL - Date.now()) / 1000))}`,
    'X-Lab-Cache': source,
  },
});

async function buildStats(req, env, ctx, id) {
  if (!/^[a-z0-9-]{1,40}$/.test(id)) return fail(404, 'No such build.');
  const fresh = (m) => m && Date.now() - m.at < STATS_TTL;
  if (fresh(statsMemo.get(id))) return statsReply(statsMemo.get(id), 'memo');
  const cache = globalThis.caches?.default;
  const key = new Request(new URL(`/api/lab/stats/${id}`, req.url).toString());
  try {
    const hit = cache && await cache.match(key);
    if (hit) {
      const m = { body: await hit.text(), status: hit.status };
      m.at = Number(JSON.parse(m.body).at);
      if (fresh(m)) { statsMemo.set(id, m); return statsReply(m, 'cache'); }
    }
  } catch { /* a cache problem must not stop the answer */ }
  const at = Date.now();
  const build = await env.LAB_DB.prepare("SELECT id, name, status FROM builds WHERE id = ? AND status IN ('testing', 'held', 'retired')").bind(id).first();
  let result;
  if (!build) result = { body: JSON.stringify({ error: 'No stats for that build.', at }), at, status: 404 };
  else {
    // Flagged reports, and reports from testers staff marked untrusted, are left out, as in the scores.
    const rows = await env.LAB_DB.prepare(`SELECT r.user_id, r.rt, r.at, r.evidence, r.version, r.data FROM reports r JOIN users u ON u.id = r.user_id
      WHERE r.build_id = ? AND r.at >= ? AND r.flagged = 0 AND u.untrusted = 0 ORDER BY r.at DESC LIMIT 5000`).bind(id, at - STATS_DAYS * DAY).all();
    result = { body: JSON.stringify(summariseBuild(build, rows.results || [], at)), at, status: 200 };
  }
  if (statsMemo.size > 200) statsMemo.clear();
  statsMemo.set(id, result);
  if (cache) ctx.waitUntil(cache.put(key, statsReply(result, 'cache')).catch(() => {}));
  return statsReply(result, 'fresh');
}

// ---------- admin (the GitHub Action, the bot and the owner) ----------

async function adminExport(req, env) {
  const url = new URL(req.url);
  const since = Date.now() - 30 * DAY;
  const after = Number(url.searchParams.get('after') || 0);
  const page = await env.LAB_DB.prepare('SELECT id, user_id, build_id, at, data, evidence FROM reports WHERE at >= ? AND id > ? ORDER BY id LIMIT 2000').bind(since, after).all();
  const reports = (page.results || []).map((r) => ({ ...JSON.parse(r.data), id: r.id, user: r.user_id, build: r.build_id, at: r.at, evidence: r.evidence }));
  const out = { reports, next: reports.length === 2000 ? reports[reports.length - 1].id : null };
  if (!after) {
    const users = await env.LAB_DB.prepare('SELECT id, joined_at, reliability, untrusted, staff FROM users WHERE id IN (SELECT DISTINCT user_id FROM reports WHERE at >= ?)').bind(since).all();
    out.users = Object.fromEntries((users.results || []).map((u) => [u.id, { joinedAt: u.joined_at, reliability: u.reliability, untrusted: Boolean(u.untrusted), staff: Boolean(u.staff) }]));
    const b = await env.LAB_DB.prepare('SELECT id, name, repo, effort_id, status, testing_at FROM builds').all();
    out.builds = b.results || [];
  }
  return json(out);
}

// The bot's fallback route to Fluxer (2026-11-30: from Railway, Fluxer's API timed out while Cloudflare reached
// it fine). Admin token only, and only the calls the bot makes, in this server.
const PROXY_OK = [
  ['GET', /^\/gateway\/bot$/], ['GET', /^\/channels\/\d+\/messages\/\d+$/], ['POST', /^\/channels\/\d+\/messages$/],
  ['DELETE', /^\/channels\/\d+\/messages\/\d+$/], ['PUT', /^\/channels\/\d+\/messages\/\d+\/reactions\/[^/]+\/@me$/],
  ['POST', /^\/users\/@me\/channels$/], ['GET', /^\/guilds\/\d+\/members\/\d+$/], ['PATCH', /^\/guilds\/\d+\/members\/\d+$/],
];
async function adminFluxer(req, env) {
  const b = await req.json().catch(() => ({}));
  const method = String(b.method || 'GET').toUpperCase(), path = String(b.path || '');
  if (!PROXY_OK.some(([m, re]) => m === method && re.test(path))) return fail(400, 'Not a call the bot makes.');
  if (path.startsWith('/guilds/') && !path.startsWith(`/guilds/${env.FLUXER_GUILD_ID}/`)) return fail(400, 'Only this server.');
  try {
    const res = await fluxer(env, path, { method, ...(b.body != null ? { body: JSON.stringify(b.body) } : {}) });
    return json({ status: res.status, body: res.body ?? null });
  } catch (e) {
    // Fluxer didn't answer in time (its API was slow on and off on 2026-11-30): say so instead of crashing.
    return json({ status: 504, body: { message: `Fluxer didn't answer: ${e.name || e.message}` } });
  }
}

// What's actually in #evidence (last 100 messages): image sizes and types, whether a report used it, and,
// from reports since 2026-11-30, why screenshots were refused. For working out why screenshots don't count.
async function adminEvidence(env) {
  const res = await fluxer(env, `/channels/${env.LAB_EVIDENCE_CHANNEL}/messages?limit=100`);
  if (!res.ok) return fail(502, `Fluxer answered ${res.status}`);
  const used = new Set(((await env.LAB_DB.prepare('SELECT message_id FROM evidence_used').all()).results || []).map((r) => r.message_id));
  const messages = (Array.isArray(res.body) ? res.body : []).map((m) => ({
    at: m.timestamp, author: m.author?.id, used: used.has(String(m.id)),
    files: (m.attachments || []).map((a) => ({ w: a.width ?? null, h: a.height ?? null, type: a.content_type || null, bytes: a.size ?? null, ext: String(a.filename || '').split('.').pop().slice(0, 8) })),
  }));
  const refused = await env.LAB_DB.prepare(`SELECT json_extract(data, '$.shot.why') AS why, json_extract(data, '$.shot.size') AS size, COUNT(*) AS n
    FROM reports WHERE json_extract(data, '$.shot') IS NOT NULL GROUP BY why, size ORDER BY n DESC LIMIT 50`).all();
  return json({ messages, shotResults: refused.results || [] });
}

// Takes one chunk of the aggregation run's results (at most 40 testers, to stay inside D1's per-request query limit).
async function adminApply(req, env) {
  const b = await req.json().catch(() => ({}));
  const entries = Object.entries(b.users || {}).slice(0, 40);
  const stmts = [];
  for (const [id, u] of entries) {
    stmts.push(env.LAB_DB.prepare('UPDATE users SET reliability = ?, updated_at = ? WHERE id = ?').bind(Math.max(0.05, Math.min(1.5, Number(u.reliability) || 1)), Date.now(), id));
    for (const rid of (u.accurate || []).slice(0, 50)) stmts.push(env.LAB_DB.prepare('UPDATE users SET points = points + ? WHERE id = ? AND EXISTS (SELECT 1 FROM reports WHERE id = ? AND user_id = ? AND bonus = 0 AND flagged = 0)').bind(POINTS.accurate, id, rid, id), env.LAB_DB.prepare('UPDATE reports SET bonus = ? WHERE id = ? AND user_id = ? AND bonus = 0 AND flagged = 0').bind(POINTS.accurate, rid, id));
    for (const rid of (u.flagged || []).slice(0, 50)) stmts.push(env.LAB_DB.prepare('UPDATE users SET points = points - (SELECT points + bonus FROM reports WHERE id = ? AND user_id = ? AND flagged = 0) WHERE id = ? AND EXISTS (SELECT 1 FROM reports WHERE id = ? AND user_id = ? AND flagged = 0)').bind(rid, id, id, rid, id), env.LAB_DB.prepare('UPDATE reports SET flagged = 1, points = 0, bonus = 0 WHERE id = ? AND user_id = ?').bind(rid, id));
  }
  for (let i = 0; i < stmts.length; i += 90) await env.LAB_DB.batch(stmts.slice(i, i + 90));
  for (const [id] of entries) await relevel(env, id);
  return json({ ok: true, users: entries.length });
}

// The owner's switches: open, hold, reject or retire a build, add one by hand, mark a tester untrusted
// or staff (Trusted Tester at least, full weight from day one), or mark a report as checked by staff (evidence 3).
async function adminAction(req, env) {
  const b = await req.json().catch(() => ({}));
  const now = Date.now();
  if (b.action === 'build') {
    if (!/^[a-z0-9-]{1,40}$/.test(b.id || '')) return fail(400, 'id must be a slug');
    await env.LAB_DB.prepare(`INSERT INTO builds (id, name, repo, effort_id, exe_name, status, created_at, testing_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
      ON CONFLICT(id) DO UPDATE SET name = CASE WHEN excluded.name = excluded.id THEN builds.name ELSE excluded.name END, repo = COALESCE(excluded.repo, builds.repo), effort_id = COALESCE(excluded.effort_id, builds.effort_id),
        exe_name = COALESCE(excluded.exe_name, builds.exe_name), status = excluded.status, testing_at = CASE WHEN excluded.status = 'testing' THEN COALESCE(builds.testing_at, excluded.testing_at) ELSE builds.testing_at END`)
      .bind(b.id, b.name || b.id, b.repo || null, b.effortId || null, b.exeName || null, b.status || 'testing', now, now).run();
    // Who nominated it, so staff can deal with a joke nomination they've just rejected.
    const by = await env.LAB_DB.prepare('SELECT b.nominated_by AS id, u.name FROM builds b LEFT JOIN users u ON u.id = b.nominated_by WHERE b.id = ?').bind(b.id).first();
    return json({ ok: true, nominatedBy: by?.id ? { id: by.id, name: by.name } : null });
  }
  if (b.action === 'untrust' || b.action === 'trust') {
    await env.LAB_DB.prepare('UPDATE users SET untrusted = ?, updated_at = ? WHERE id = ?').bind(b.action === 'untrust' ? 1 : 0, now, String(b.user)).run();
    return json({ ok: true, level: (await relevel(env, String(b.user)))?.level });
  }
  if (b.action === 'staff' || b.action === 'unstaff') {
    const r = await env.LAB_DB.prepare('UPDATE users SET staff = ?, updated_at = ? WHERE id = ?').bind(b.action === 'staff' ? 1 : 0, now, String(b.user)).run();
    if (!r.meta?.changes) return fail(404, 'No Lab profile with that id: they need to sign in to the Lab once.');
    return json({ ok: true, level: (await relevel(env, String(b.user)))?.level });
  }
  // A level by hand: { user, level: 0-4 or tester | trusted | veteran | lead | none }. They keep at least that
  // level (and its Fluxer roles) until it's taken back with "none"; untrusted testers still drop to Tester.
  if (b.action === 'grant') {
    const want = String(b.level ?? '').toLowerCase();
    const lv = /^\d$/.test(want) ? Number(want) : want === 'none' ? 0 : LEVELS.findIndex((L) => L.key === want || L.name.toLowerCase() === want);
    if (!(lv >= 0 && lv < LEVELS.length)) return fail(400, 'Level must be tester, trusted, veteran, lead or none.');
    const u = await env.LAB_DB.prepare('SELECT id FROM users WHERE id = ?').bind(String(b.user)).first();
    if (!u) return fail(404, 'No Lab profile with that id: they need to sign in to the Lab once.');
    await ensureGrants(env);
    if (lv > 0) await env.LAB_DB.prepare('INSERT OR REPLACE INTO grants (user_id, level, reason, at) VALUES (?, ?, ?, ?)').bind(u.id, lv, String(b.reason || '').slice(0, 200) || null, now).run();
    else await env.LAB_DB.prepare('DELETE FROM grants WHERE user_id = ?').bind(u.id).run();
    return json({ ok: true, granted: LEVELS[lv].name, level: (await relevel(env, u.id))?.level });
  }
  // The Lab's ban list: { action: ban | unban, user, reason, by }. A ban also marks them untrusted, so their
  // existing reports stop counting and they keep at most the Tester role; unban leaves that (use !trust).
  if (b.action === 'ban' || b.action === 'unban') {
    const uid = String(b.user || '').replace(/\D/g, '');
    if (!uid) return fail(400, 'Say who: a user id or mention.');
    await ensureBans(env);
    memberMemo.delete(uid);
    if (b.action === 'unban') {
      // Fluxer lifting its ban only lifts the ban it caused, not one staff placed with !labban.
      const r = await env.LAB_DB.prepare(`DELETE FROM bans WHERE user_id = ?${b.by === 'fluxer' ? " AND by = 'fluxer'" : ''}`).bind(uid).run();
      return json({ ok: true, removed: r.meta?.changes || 0 });
    }
    await env.LAB_DB.prepare('INSERT OR REPLACE INTO bans (user_id, reason, by, at) VALUES (?, ?, ?, ?)').bind(uid, String(b.reason || '').slice(0, 200) || null, String(b.by || 'staff').slice(0, 40), now).run();
    const had = await env.LAB_DB.prepare('UPDATE users SET untrusted = 1, updated_at = ? WHERE id = ?').bind(now, uid).run();
    return json({ ok: true, hadProfile: Boolean(had.meta?.changes), level: had.meta?.changes ? (await relevel(env, uid))?.level : null });
  }
  // Removing a report (a tester filed it under the wrong build, say): its points go back, its screenshot is
  // free to back another report, and the tester's level is worked out again.
  if (b.action === 'deletereport') {
    const r = await env.LAB_DB.prepare('SELECT id, user_id, build_id, rt, points, bonus, flagged FROM reports WHERE id = ?').bind(Number(b.report)).first();
    if (!r) return fail(404, 'No report with that number.');
    const back = r.flagged ? 0 : (r.points || 0) + (r.bonus || 0);
    await env.LAB_DB.batch([
      env.LAB_DB.prepare('DELETE FROM reports WHERE id = ?').bind(r.id),
      env.LAB_DB.prepare('DELETE FROM evidence_used WHERE report_key = ?').bind(`${r.user_id}|${r.build_id}|${r.rt}`),
      env.LAB_DB.prepare('UPDATE users SET points = MAX(0, points - ?), updated_at = ? WHERE id = ?').bind(back, now, r.user_id),
    ]);
    return json({ ok: true, report: r.id, build: r.build_id, user: r.user_id, pointsRemoved: back, level: (await relevel(env, r.user_id))?.level });
  }
  // The bot's warnings: { action: warn, user, reason, by } → { count } in the last WARN_DAYS days;
  // warnings → the list; clearwarns → removes them all.
  if (b.action === 'warn' || b.action === 'warnings' || b.action === 'clearwarns') {
    const uid = String(b.user || '').replace(/\D/g, '');
    if (!uid) return fail(400, 'Say who: a user id or mention.');
    await ensureWarnings(env);
    const since = now - WARN_DAYS * DAY;
    if (b.action === 'clearwarns') {
      const r = await env.LAB_DB.prepare('DELETE FROM warnings WHERE user_id = ?').bind(uid).run();
      return json({ ok: true, removed: r.meta?.changes || 0 });
    }
    if (b.action === 'warn') {
      await env.LAB_DB.prepare('INSERT INTO warnings (user_id, reason, by, at) VALUES (?, ?, ?, ?)').bind(uid, String(b.reason || 'No reason given').slice(0, 300), String(b.by || 'automod').slice(0, 40), now).run();
    }
    const list = await env.LAB_DB.prepare('SELECT reason, by, at FROM warnings WHERE user_id = ? AND at >= ? ORDER BY at DESC LIMIT 50').bind(uid, since).all();
    return json({ ok: true, count: (list.results || []).length, days: WARN_DAYS, warnings: list.results || [] });
  }
  if (b.action === 'verify') {
    await env.LAB_DB.prepare('UPDATE reports SET evidence = 3 WHERE id = ?').bind(Number(b.report)).run();
    return json({ ok: true });
  }
  return fail(400, 'Unknown action');
}

// The owner's private dashboard (dashboard/, which only ever runs on this PC through tools/serve.ps1) reads
// this with the admin token. Browsers may only call it from those two local addresses.
const DASHBOARD_ORIGINS = ['http://localhost:8080', 'http://localhost:8081'];
function dashboardCors(req) {
  const origin = req.headers.get('Origin');
  if (!DASHBOARD_ORIGINS.includes(origin)) return { Vary: 'Origin' };
  return { 'Access-Control-Allow-Origin': origin, 'Access-Control-Allow-Methods': 'GET, OPTIONS', 'Access-Control-Allow-Headers': 'Authorization', 'Access-Control-Max-Age': '86400', Vary: 'Origin' };
}

async function adminStats(req, env) {
  const now = Date.now();
  const since = now - 30 * DAY;
  const db = env.LAB_DB;
  const [levels, joined, rigs, perDay, perBuild, top, recent, totals, queue] = await db.batch([
    db.prepare('SELECT level, COUNT(*) AS n, SUM(untrusted) AS untrusted, SUM(staff) AS staff FROM users GROUP BY level'),
    db.prepare('SELECT CAST(first_seen / 86400000 AS INTEGER) AS day, COUNT(*) AS n FROM users WHERE first_seen >= ? GROUP BY day ORDER BY day').bind(since),
    db.prepare('SELECT COUNT(*) AS rigs, COUNT(DISTINCT user_id) AS owners FROM rigs'),
    db.prepare('SELECT CAST(at / 86400000 AS INTEGER) AS day, build_id, rt, COUNT(*) AS n FROM reports WHERE at >= ? GROUP BY day, build_id, rt ORDER BY day').bind(since),
    db.prepare(`SELECT b.id, b.name, b.status, b.testing_at, b.repo, b.nominated_by, (SELECT name FROM users n WHERE n.id = b.nominated_by) AS nominator, COUNT(r.id) AS reports, COUNT(DISTINCT r.user_id) AS testers,
        COALESCE(SUM(CASE WHEN r.evidence = 0 THEN 1 ELSE 0 END), 0) AS ev0, COALESCE(SUM(CASE WHEN r.evidence = 1 THEN 1 ELSE 0 END), 0) AS ev1,
        COALESCE(SUM(CASE WHEN r.evidence = 2 THEN 1 ELSE 0 END), 0) AS ev2, COALESCE(SUM(CASE WHEN r.evidence = 3 THEN 1 ELSE 0 END), 0) AS ev3,
        MAX(r.at) AS last, COALESCE(SUM(r.flagged), 0) AS flagged, COALESCE(SUM(CASE WHEN r.rt = 'on' THEN 1 ELSE 0 END), 0) AS rt_on,
        COALESCE(SUM(CASE WHEN u.untrusted = 1 THEN 1 ELSE 0 END), 0) AS untrusted, COALESCE(SUM(CASE WHEN u.joined_at > ? THEN 1 ELSE 0 END), 0) AS new_accounts,
        (SELECT COUNT(*) FROM endorsements e WHERE e.build_id = b.id) AS endorsements
      FROM builds b LEFT JOIN reports r ON r.build_id = b.id LEFT JOIN users u ON u.id = r.user_id
      WHERE b.status IN ('testing', 'held', 'nominated') GROUP BY b.id ORDER BY b.status = 'testing' DESC, last DESC`).bind(now - 2 * DAY),
    db.prepare(`SELECT u.id, u.name, u.points, u.level, u.untrusted, u.staff, u.joined_at,
        (SELECT COUNT(*) FROM reports r WHERE r.user_id = u.id) AS reports, (SELECT COUNT(*) FROM reports r WHERE r.user_id = u.id AND r.flagged = 1) AS flagged
      FROM users u ORDER BY u.points DESC, reports DESC LIMIT 15`),
    db.prepare(`SELECT r.id, r.at, r.build_id, r.rt, r.evidence, r.points, r.bonus, r.flagged, r.data, u.id AS uid, u.name, u.level, u.untrusted, u.staff, u.joined_at
      FROM reports r JOIN users u ON u.id = r.user_id ORDER BY r.at DESC LIMIT 40`),
    db.prepare('SELECT (SELECT COUNT(*) FROM users) AS users, (SELECT COUNT(*) FROM reports) AS reports, (SELECT COUNT(*) FROM reports WHERE flagged = 1) AS flagged, (SELECT COUNT(DISTINCT user_id) FROM reports) AS reporters'),
    db.prepare('SELECT COUNT(*) AS n FROM role_queue'),
  ]);
  // The trial scores and the scoring run's own flags, from the deployed data/community.json.
  let community = null;
  try { community = await env.ASSETS.fetch(new Request(new URL('/data/community.json', req.url))).then((r) => (r.ok ? r.json() : null)); } catch { /* shown as unknown */ }
  const t = totals.results?.[0] || {};
  const byLevel = LEVELS.map((L) => (levels.results || []).find((r) => r.level === L.level) || { n: 0, untrusted: 0, staff: 0 });
  return {
    at: now,
    levels: LEVELS.map((L) => L.name),
    testers: {
      total: t.users || 0, reporters: t.reporters || 0, byLevel: byLevel.map((r) => r.n || 0),
      untrusted: byLevel.reduce((s, r) => s + (r.untrusted || 0), 0), staff: byLevel.reduce((s, r) => s + (r.staff || 0), 0),
      newPerDay: (joined.results || []).map((r) => ({ day: r.day * DAY, n: r.n })),
      rigs: rigs.results?.[0]?.rigs || 0, withRig: rigs.results?.[0]?.owners || 0,
    },
    reports: { total: t.reports || 0, flagged: t.flagged || 0, perDay: (perDay.results || []).map((r) => ({ day: r.day * DAY, build: r.build_id, rt: r.rt, n: r.n })) },
    roleQueue: queue.results?.[0]?.n || 0,
    community: community ? { updated: community.updated, totals: community.totals } : null,
    builds: (perBuild.results || []).map((b) => {
      const c = community?.builds?.[b.id];
      return {
        id: b.id, name: b.name, status: b.status, testingAt: b.testing_at, reports: b.reports, testers: b.testers,
        evidence: [b.ev0, b.ev1, b.ev2, b.ev3], last: b.last, flagged: b.flagged, rtOn: b.rt_on, untrusted: b.untrusted,
        newAccounts: b.new_accounts, endorsements: b.endorsements,
        score: c?.lab?.score ?? null, rt: c?.rt ?? null, burst: Boolean(c?.burst), scoredTesters: c?.testers ?? null,
      };
    }),
    top: (top.results || []).map((u) => ({ id: u.id, name: u.name, points: u.points, level: u.level, untrusted: Boolean(u.untrusted), staff: Boolean(u.staff), joinedAt: u.joined_at, reports: u.reports, flagged: u.flagged })),
    recent: (recent.results || []).map((r) => {
      let d = {};
      try { d = JSON.parse(r.data) || {}; } catch { /* keep the row */ }
      return {
        id: r.id, at: r.at, build: r.build_id, rt: r.rt, evidence: r.evidence, points: r.points + r.bonus, flagged: Boolean(r.flagged),
        user: { id: r.uid, name: r.name, level: r.level, untrusted: Boolean(r.untrusted), staff: Boolean(r.staff), joinedAt: r.joined_at },
        gpu: d.rig?.gpu || null, cpu: d.rig?.cpu || null, reached: d.reached || null, minutes: d.minutes ?? null, crashes: d.crashes ?? null,
        fps: d.log?.avg ?? d.fps?.avg ?? null, low: d.log?.low1 ?? d.fps?.low ?? null, log: Boolean(d.log), version: d.version || '', note: d.note || '',
      };
    }),
  };
}

export async function onRequest(context) {
  const { request: req, env, params } = context;
  const path = (params.path || []).join('/');
  const method = req.method;
  if (!env.LAB_DB) return fail(503, 'The Lab is not set up yet.');
  try {
    if (path === 'login' && method === 'GET') return login(req, env);
    if (path === 'callback' && method === 'GET') return callback(req, env);
    if (path === 'logout' && method === 'POST') return json({ ok: true }, 200, { 'Set-Cookie': setCookie('pwlab', '', 0) });
    if (path === 'me' && method === 'GET') return me(req, env);
    if (path === 'builds' && method === 'GET') return builds(req, env);
    if (path.startsWith('user/') && method === 'GET') return publicUser(env, path.slice(5).replace(/\D/g, ''));
    if (path.startsWith('stats/') && method === 'GET') return buildStats(req, env, context, path.slice(6));
    if (path === 'admin/stats') {
      // Cross-origin from the local dashboard, so every answer (errors too) carries its CORS headers.
      const cors = dashboardCors(req);
      if (method === 'OPTIONS') return new Response(null, { status: 204, headers: cors });
      if (!isAdmin(req, env)) return json({ error: 'Not allowed' }, 401, cors);
      if (method !== 'GET') return json({ error: 'Not found' }, 404, cors);
      try { return json(await adminStats(req, env), 200, cors); } catch (err) { return json({ error: 'Something went wrong on our side.', detail: String(err?.message || err).slice(0, 200) }, 500, cors); }
    }
    if (path.startsWith('admin/')) {
      if (!isAdmin(req, env)) return fail(401, 'Not allowed');
      if (path === 'admin/export' && method === 'GET') return adminExport(req, env);
      if (path === 'admin/apply' && method === 'POST') return adminApply(req, env);
      if (path === 'admin/roles' && method === 'POST') return json(await syncRoles(env, 8));
      if (path === 'admin/evidence' && method === 'GET') return adminEvidence(env);
      if (path === 'admin/fluxer' && method === 'POST') return adminFluxer(req, env);
      if (path === 'admin/action' && method === 'POST') return adminAction(req, env);
      return fail(404, 'Not found');
    }
    if (method === 'POST') {
      if (badOrigin(req, env)) return fail(403, 'Forms must be sent from the Lab page.');
      const user = await currentUser(req, env);
      if (!user) return fail(401, 'Sign in with Fluxer first.');
      const banned = await banReason(env, user.id);
      if (banned !== null) return fail(403, `You're banned from the PortWatch Lab${banned ? ` (${banned})` : ''}, so you can't send anything.`);
      if (!(await stillMember(env, user.id))) return fail(403, `Only members of the PortWatch Lab server on Fluxer can send anything${env.LAB_INVITE_URL ? `. Join here: ${env.LAB_INVITE_URL}` : '.'}`);
      if (path === 'rig') return saveRig(req, env, user, context);
      if (path === 'report') return submitReport(req, env, user, context);
      if (path === 'nominate') return nominate(req, env, user, context);
      if (path === 'endorse') return endorse(req, env, user, context);
      if (path === 'unendorse') return unendorse(req, env, user);
      if (path === 'flag') return flagBuild(req, env, user, context);
    }
    return fail(404, 'Not found');
  } catch (err) {
    return fail(500, 'Something went wrong on our side.', { detail: String(err?.message || err).slice(0, 200) });
  }
}
