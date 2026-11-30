// PortWatch Lab scoring run (.github/workflows/lab.yml, every hour at :47).
//  1. Downloads the last 30 days of reports from the Lab API (functions/api/lab, admin token).
//  2. Runs the engine (assets/js/lab-engine.js) over all of them.
//  3. Writes data/community.json, which the Lab pages read. TRIAL ONLY: nothing here touches
//     data/tracker.json or the site's progress bar (owner's call, 2026-11-29).
//  4. Sends each tester's new reliability, accuracy bonuses and flags back to the API, which updates
//     points and levels and queues their Fluxer roles.
//  5. Posts score changes to #results and anything odd (a burst of new accounts, a big jump) to #owner-desk.
// Usage: LAB_ADMIN_TOKEN=… node scripts/lab-aggregate.mjs [--dry-run]
import { readFile, writeFile } from 'node:fs/promises';
import { scoreBuilds } from '../assets/js/lab-engine.js';
import { scoreEffort } from '../assets/js/scoring.js';

const LAB = (process.env.LAB_API || 'https://portwatch-vi.xyz/api/lab').replace(/\/$/, '');
const TOKEN = process.env.LAB_ADMIN_TOKEN;
const DRY = process.argv.includes('--dry-run');
const OUT = new URL('../data/community.json', import.meta.url);
if (!TOKEN) { console.log('No LAB_ADMIN_TOKEN: the Lab isn\'t set up yet, nothing to do.'); process.exit(0); }

async function lab(path, init = {}) {
  const res = await fetch(`${LAB}${path}`, { ...init, headers: { Authorization: `Bearer ${TOKEN}`, 'Content-Type': 'application/json' }, signal: AbortSignal.timeout(60_000) });
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(`${path}: HTTP ${res.status} ${body.error || ''}`);
  return body;
}
async function post(url, content) {
  if (!url || DRY) { if (content) console.log(`[webhook] ${content}`); return; }
  for (let i = 0; i < content.length; i += 1900) {
    await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ content: content.slice(i, i + 1900), allowed_mentions: { parse: [] } }) }).catch((e) => console.log('webhook failed', e.message));
  }
}

// 1. Export, page by page.
let page = await lab('/admin/export');
const { users, builds } = page;
const reports = [...page.reports];
while (page.next) { page = await lab(`/admin/export?after=${page.next}`); reports.push(...page.reports); }
console.log(`${reports.length} reports from ${Object.keys(users).length} testers on ${builds.length} builds.`);

// 2. Score. Held builds keep what they had: their reports still count towards testers' reliability.
const result = scoreBuilds({ reports, users });
const previous = JSON.parse(await readFile(OUT, 'utf8').catch(() => '{}'));
const tracker = JSON.parse(await readFile(new URL('../data/tracker.json', import.meta.url), 'utf8'));
const efforts = Object.fromEntries((tracker.efforts || []).map((e) => [e.id, e]));

// This file is public (/data/community.json), so it carries scores only: no scale, weights or the engine's
// learned settings for anyone to quote or game (owner's call, 2026-11-29). `reference` names the PC that
// fps is put on, which the Lab page shows.
const out = {
  updated: new Date().toISOString(),
  note: 'Trial scores from PortWatch Lab reports. They are not used by the site\'s progress bar.',
  reference: result.model?.reference || null,
  totals: { testers: Object.keys(result.users).length, reports: result.model?.reportsUsed ?? 0 },
  builds: {},
};
for (const b of builds) {
  if (b.status === 'held' && previous.builds?.[b.id]) { out.builds[b.id] = { ...previous.builds[b.id], status: 'held' }; continue; }
  if (!['testing', 'held'].includes(b.status)) continue;
  const r = result.builds[b.id];
  const effort = b.effort_id && efforts[b.effort_id];
  out.builds[b.id] = {
    name: b.name, repo: b.repo, effortId: b.effort_id || null, status: b.status,
    // The site's own score for the same build, for comparison while the Lab is on trial.
    siteScore: effort ? scoreEffort(effort).score : null,
    ...(r || { testers: 0, reports: 0 }),
  };
}

// 3. What changed, for #results and #owner-desk.
const lines = [], flags = [];
for (const [id, b] of Object.entries(out.builds)) {
  const before = previous.builds?.[id]?.lab?.score;
  const now = b.lab?.score;
  if (now == null) continue;
  if (before == null) lines.push(`🆕 **${b.name}**: first trial score, **${now}%** from ${b.testers} testers`);
  else if (Math.abs(now - before) >= 1) lines.push(`${now > before ? '📈' : '📉'} **${b.name}**: ${before}% → **${now}%** (${b.testers} testers)`);
  if (before != null && Math.abs(now - before) >= 10) flags.push(`⚠️ **${b.name}** moved ${Math.round((now - before) * 10) / 10} points in one run. Check #evidence and recent reports; \`!hold ${id}\` freezes it.`);
  if (b.burst) flags.push(`⚠️ **${b.name}**: many of its reports come from accounts a few days old. That's what a brigade looks like. Their reports already count less; \`!hold ${id}\` freezes the score while you look.`);
}

if (DRY) { console.log(JSON.stringify(out, null, 2)); process.exit(0); }
// Only a real change is written. A new timestamp alone would mean a commit and a site deploy every hour
// with nothing to show.
const same = JSON.stringify({ ...out, updated: null }) === JSON.stringify({ ...previous, updated: null });
if (same) console.log('Scores unchanged: community.json left as it is.');
else await writeFile(OUT, `${JSON.stringify(out, null, 2)}\n`);

// 4. Reliability, bonuses and flags back to the Lab, 40 testers per call.
const entries = Object.entries(result.users);
for (let i = 0; i < entries.length; i += 40) await lab('/admin/apply', { method: 'POST', body: JSON.stringify({ users: Object.fromEntries(entries.slice(i, i + 40)) }) });
for (let i = 0; i < 20; i++) { const r = await lab('/admin/roles', { method: 'POST', body: '{}' }); if (!r.done || r.waiting) break; }

// 5. Tell the server.
if (lines.length) await post(process.env.LAB_WEBHOOK_RESULTS, ['**Lab scoring run** (trial scores, not PortWatch\'s main bar)', ...lines].join('\n'));
if (flags.length) await post(process.env.LAB_WEBHOOK_STAFF, flags.join('\n'));
console.log(`Wrote ${Object.keys(out.builds).length} builds; ${lines.length} changes, ${flags.length} flags.`);
