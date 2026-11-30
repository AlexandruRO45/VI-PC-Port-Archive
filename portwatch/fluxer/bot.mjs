// PortWatch Lab bot for Fluxer. One file, no packages: needs Node 22 or later (built-in WebSocket and fetch).
//   FLUXER_BOT_TOKEN=… FLUXER_GUILD_ID=… LAB_ADMIN_TOKEN=… node fluxer/bot.mjs
// It must run all the time, so it lives on a small always-on machine (see LAB.md), not on the owner's PC.
//
// What it does:
//  - Welcomes new members by DM with the way in: log in at the Lab, add your PC, test.
//  - Answers !report, !specs, !nominate, !me, !builds, !rule, !4k and !help (Fluxer has no slash commands yet).
//  - Keeps #evidence to screenshots, and reacts ✅ to a 4K (3840×2160) image or ❌ to any other size.
//  - Deletes download links, file-host links, invites to other servers and executables or archives,
//    because Fluxer has no automod. Three strikes in a day mean a one-hour timeout.
//  - Every two minutes, asks the Lab API to send queued role changes (levels → roles).
//  - Staff commands: !open, !hold, !reject, !retire, !untrust, !trust, !verify.
//
// Optional settings: FLUXER_API (default https://fluxer.com/api/v1, the "api_public" address in
// https://fluxer.com/.well-known/fluxer), LAB_API (default
// https://portwatch-vi.xyz/api/lab), LAB_SITE (default https://portwatch-vi.xyz), STAFF_ROLE_IDS (comma
// separated), TESTER_ROLE_ID, TRUSTED_ROLE_ID, LAB_EVIDENCE_CHANNEL, LAB_MODLOG_CHANNEL, LAB_BOTCMD_CHANNEL
// (commands are answered only there and in DMs, staff excepted, so busy chat channels stay readable).
//
// Fluxer's gateway is documented as Discord-like (docs.fluxer.com/gateway). The op codes below are
// Discord's (0 dispatch, 1 heartbeat, 2 identify, 6 resume, 7 reconnect, 9 invalid session, 10 hello,
// 11 ack); check them against the docs on first run, it logs every op it doesn't know.

const env = process.env;
const API = (env.FLUXER_API || 'https://fluxer.com/api/v1').replace(/\/$/, '');
const LAB = (env.LAB_API || 'https://portwatch-vi.xyz/api/lab').replace(/\/$/, '');
const SITE = (env.LAB_SITE || 'https://portwatch-vi.xyz').replace(/\/$/, '');
const TOKEN = env.FLUXER_BOT_TOKEN;
const GUILD = env.FLUXER_GUILD_ID;
const STAFF = new Set((env.STAFF_ROLE_IDS || '').split(',').map((s) => s.trim()).filter(Boolean));
if (!TOKEN || !GUILD) { console.error('Set FLUXER_BOT_TOKEN and FLUXER_GUILD_ID.'); process.exit(1); }

const RULE = 'Test at **1440p upscaled to 4K**: a **3840×2160 output**, rendered at 2560×1440 with **DLSS or FSR on Quality, XeSS on Ultra Quality**, or the game\'s own upscaler at a 67% render scale. No 4K screen? Turn on DSR (NVIDIA) or VSR (AMD): type `!4k` for how. No driver upscaling (RSR, NIS) and **no frame generation** of any kind (DLSS FG, FSR FG, AFMF, Smooth Motion, Lossless Scaling). Reports that break this are refused, and hidden frame generation stands out against every other card like yours. **Ray tracing** can be on or off, but say which: the two are scored separately, and only RT on can reach full Series X parity.';
const HELP = [
  '**PortWatch Lab**: community testing for GTA VI PC builds.',
  `• \`!report [build]\`: report how a build ran on your PC → ${SITE}/lab/#report`,
  `• \`!specs\`: add your PC (needed for the Tester role) → ${SITE}/lab/#specs`,
  `• \`!nominate\`: put a build forward (Trusted Testers) → ${SITE}/lab/#nominate`,
  '• `!builds`: what\'s being tested and the trial scores',
  '• `!me`: your points and level',
  '• `!rule`: the testing rule',
  '• `!4k`: how to play and take screenshots at 4K on a 1440p or 1080p screen',
  'Commands work in #bot-commands and in DMs with the bot.',
  'Never post download links, game files or executables: they\'re deleted, and copies of builds are a common way to spread malware.',
].join('\n');
// Most testers have 1440p or 1080p screens (#evidence, 2026-11-30: ~90% of screenshots), which can't output
// 4K without driver supersampling. The same steps are on the Lab's report form under "No 4K screen?".
const FOURK = [
  '**Playing and taking screenshots at 4K on a 1440p or 1080p screen**',
  '1. **Turn on driver supersampling** (allowed: it scales down, not up).',
  '   • NVIDIA: NVIDIA App → Graphics → Global settings → DSR - Factors. 1440p screen: tick **2.25x DL** (2.25x on GTX). 1080p screen: tick **4.00x**.',
  '   • AMD: AMD Software → Gaming → Display → **Virtual Super Resolution** on.',
  '   • Intel Arc: no such setting as far as we know, so you need a 4K screen.',
  '2. **Set the game to 3840×2160** with DLSS or FSR on Quality (XeSS on Ultra Quality). If it only offers your screen size, set Windows to 3840×2160 first (Settings → System → Display) and restart the game.',
  '3. **Screenshot in the world with your fps overlay**: Steam F12, NVIDIA Alt+F1, AMD Ctrl+Shift+I or Xbox Game Bar Win+Alt+PrtScn. Check the file is 3840×2160.',
  '4. **Post it in #evidence** (I react ✅ to 4K), then Copy message link → paste it in your report.',
  'Test the whole run like this, not just the screenshot: the Lab measures your fps at a 4K output.',
].join('\n');

const log = (...a) => console.log(new Date().toISOString(), ...a);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ---------- REST ----------

async function rest(path, init = {}, tries = 3) {
  for (let i = 0; i < tries; i++) {
    const res = await fetch(`${API}${path}`, { ...init, headers: { Authorization: `Bot ${TOKEN}`, 'Content-Type': 'application/json', 'User-Agent': 'PortWatchLabBot (portwatch-vi.xyz, 1.0)', ...(init.headers || {}) } });
    if (res.status === 429) { const b = await res.json().catch(() => ({})); await sleep(Math.ceil((b.retry_after || 1) * 1000) + 50); continue; }
    if (res.status === 204) return null;
    const body = await res.json().catch(() => null);
    if (!res.ok) throw Object.assign(new Error(`${init.method || 'GET'} ${path} → ${res.status} ${body?.code || ''} ${body?.message || ''}`), { status: res.status });
    return body;
  }
  throw new Error(`${path}: still rate limited`);
}
const send = (channelId, content) => rest(`/channels/${channelId}/messages`, { method: 'POST', body: JSON.stringify({ content: content.slice(0, 3900), allowed_mentions: { parse: [] } }) }).catch((e) => log('send failed', e.message));
const dmChannels = new Map();
async function dm(userId, content) {
  try {
    if (!dmChannels.has(userId)) dmChannels.set(userId, (await rest('/users/@me/channels', { method: 'POST', body: JSON.stringify({ recipient_id: userId }) })).id);
    await send(dmChannels.get(userId), content);
  } catch (e) { log('dm failed', userId, e.message); }
}
async function lab(path, init = {}) {
  const res = await fetch(`${LAB}${path}`, { ...init, headers: { 'Content-Type': 'application/json', ...(path.startsWith('/admin/') ? { Authorization: `Bearer ${env.LAB_ADMIN_TOKEN}` } : {}), ...(init.headers || {}) } });
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.error || `HTTP ${res.status}`);
  return body;
}

// ---------- link and file policy ----------

const FILE_HOSTS = /\b(mega\.(nz|io)|mediafire\.com|gofile\.io|pixeldrain\.com|1fichier\.com|anonfiles|bayfiles|workupload\.com|krakenfiles\.com|buzzheavier\.com|qiwi\.gg|catbox\.moe|terabox\.com|dropbox\.com|drive\.google\.com|docs\.google\.com\/uc|onedrive\.live\.com|1drv\.ms|sendspace\.com|uploadhaven\.com|rapidgator|nitroflare|filecrypt|zippyshare|wetransfer\.com|we\.tl|transfer\.sh|send\.cm|dbree|uptobox|ufile\.io|file\.io|fex\.net|disk\.yandex|cdn\.discordapp\.com\/attachments\/.*\.(exe|zip|rar|7z))/i;
const INVITES = /\b(discord\.(gg|com\/invite)|fluxer\.(gg|app\/invite)|t\.me|chat\.whatsapp\.com|guilded\.gg)\//i;
const SHORTENERS = /\b(bit\.ly|tinyurl\.com|is\.gd|cutt\.ly|rb\.gy|shorturl\.at|t\.ly|ow\.ly|rebrand\.ly|linktr\.ee|grabify|iplogger)\b/i;
const BAD_FILES = /\.(exe|msi|bat|cmd|com|scr|ps1|vbs|js|jar|dll|sys|zip|rar|7z|tar|gz|iso|img|apk|xex|xvc)$/i;
const ALLOWED_FOR_TESTERS = /\b(github\.com|gitlab\.com|portwatch-vi\.xyz|fluxer\.app\/channels|youtube\.com|youtu\.be|x\.com|twitter\.com|rumble\.com|reddit\.com|twitch\.tv|streamable\.com|imgur\.com)\b/i;
const URLS = /\b((?:https?:\/\/|www\.)[^\s<>]+|magnet:\?[^\s]+)/gi;
const strikes = new Map(); // userId → timestamps

function verdict(msg, member) {
  const roles = new Set(member?.roles || []);
  if ([...roles].some((r) => STAFF.has(r))) return null;
  const tester = env.TESTER_ROLE_ID ? roles.has(env.TESTER_ROLE_ID) : true;
  const trusted = env.TRUSTED_ROLE_ID ? roles.has(env.TRUSTED_ROLE_ID) : false;
  const text = msg.content || '';
  for (const a of msg.attachments || []) if (BAD_FILES.test(a.filename || '')) return 'Executables and archives can\'t be posted here.';
  // Blocked hosts are looked for anywhere in the text, so "mega.nz/…" without https:// is caught too.
  if (/magnet:\?/i.test(text)) return 'Magnet links aren\'t allowed.';
  if (FILE_HOSTS.test(text)) return 'Download and file-host links aren\'t allowed: builds are never shared here.';
  if (INVITES.test(text.replace(/fluxer\.app\/channels\/\S+/gi, ''))) return 'Invites to other servers aren\'t allowed.';
  if (SHORTENERS.test(text)) return 'Link shorteners aren\'t allowed: post the real link.';
  const links = text.match(URLS) || [];
  for (const l of links) {
    if (!tester) return 'Links unlock once you have the Tester role: log in at the Lab and add your PC.';
    if (!trusted && !ALLOWED_FOR_TESTERS.test(l)) return 'Testers can link GitHub, GitLab, PortWatch, YouTube, X, Rumble, Reddit, Twitch, Streamable and Imgur. Other links unlock at Trusted Tester.';
  }
  return null;
}

async function enforce(msg, reason) {
  await rest(`/channels/${msg.channel_id}/messages/${msg.id}`, { method: 'DELETE' }).catch((e) => log('delete failed', e.message));
  const uid = msg.author.id;
  const recent = (strikes.get(uid) || []).filter((t) => Date.now() - t < 864e5).concat(Date.now());
  strikes.set(uid, recent);
  let extra = '';
  if (recent.length >= 3) {
    const until = new Date(Date.now() + 3600e3).toISOString();
    await rest(`/guilds/${GUILD}/members/${uid}`, { method: 'PATCH', body: JSON.stringify({ communication_disabled_until: until }) }).catch((e) => log('timeout failed', e.message));
    extra = ' That\'s three today, so you\'re timed out for an hour.';
    strikes.set(uid, []);
  }
  await dm(uid, `Your message in the PortWatch Lab was removed. ${reason}${extra}`);
  if (env.LAB_MODLOG_CHANNEL) await send(env.LAB_MODLOG_CHANNEL, `🧹 Removed a message from <@${uid}> in <#${msg.channel_id}>: ${reason}${extra ? ' (timed out 1 h)' : ''}`);
}

// ---------- commands ----------

async function command(msg, member) {
  const [cmd, ...args] = msg.content.trim().split(/\s+/);
  const reply = (text) => send(msg.channel_id, text);
  const staff = (member?.roles || []).some((r) => STAFF.has(r));
  switch (cmd.toLowerCase()) {
    case '!help': return reply(HELP);
    case '!rule': case '!rules': return reply(RULE);
    case '!4k': case '!screenshot': case '!dsr': return reply(FOURK);
    case '!specs': return reply(`Add your PC here (needed for the Tester role): ${SITE}/lab/#specs`);
    case '!nominate': return reply(`Trusted Testers can nominate a build (public GitHub repo only): ${SITE}/lab/#nominate`);
    case '!report': return reply(`${RULE}\nReport here: ${SITE}/lab/#report${args[0] ? `/${encodeURIComponent(args[0].toLowerCase())}` : ''}`);
    case '!me': {
      try {
        const u = await lab(`/user/${msg.author.id}`);
        return reply(`**${u.name}**: ${u.level.name}, ${u.points} points, ${u.builds} builds tested (${u.reports} reports). Details: ${SITE}/lab/#me`);
      } catch { return reply(`No Lab profile yet. Start here: ${SITE}/lab/`); }
    }
    case '!builds': {
      try {
        const [{ builds }, community] = await Promise.all([lab('/builds'), fetch(`${SITE}/data/community.json`).then((r) => r.json()).catch(() => ({}))]);
        const open = builds.filter((b) => b.status === 'testing').slice(0, 10);
        if (!open.length) return reply('Nothing is open for testing right now.');
        return reply(['**Being tested** (trial scores, not PortWatch\'s main bar):', ...open.map((b) => {
          const c = community.builds?.[b.id];
          return `• **${b.name}** (\`${b.id}\`): ${c?.lab ? `${c.lab.score}%` : 'no score yet'}, ${c?.testers ?? b.testers} testers${c?.gta?.fps ? `, ${c.gta.fps} fps on the reference PC` : ''}`;
        }), `Report: ${SITE}/lab/#report`].join('\n'));
      } catch (e) { return reply(`Couldn't reach the Lab (${e.message}).`); }
    }
  }
  if (!staff) return;
  // Staff only. Each one calls the Lab API with the admin token.
  const act = (body, done) => lab('/admin/action', { method: 'POST', body: JSON.stringify(body) }).then(() => reply(done)).catch((e) => reply(`Failed: ${e.message}`));
  const user = (s) => String(s || '').replace(/\D/g, '');
  switch (cmd.toLowerCase()) {
    case '!open': return act({ action: 'build', id: args[0], name: args.slice(2).join(' ') || args[0], repo: args[1] && args[1] !== '-' ? args[1].replace(/^https?:\/\/github\.com\//, '') : null, status: 'testing' }, `Opened \`${args[0]}\` for testing.`);
    case '!hold': return act({ action: 'build', id: args[0], status: 'held' }, `\`${args[0]}\` is on hold: no new reports, scores frozen.`);
    case '!reject': return act({ action: 'build', id: args[0], status: 'rejected' }, `\`${args[0]}\` rejected.`);
    case '!retire': return act({ action: 'build', id: args[0], status: 'retired' }, `\`${args[0]}\` retired.`);
    case '!untrust': return act({ action: 'untrust', user: user(args[0]) }, 'Done. Their reports now count for nothing, and they keep at most the Tester role. They aren\'t told.');
    case '!trust': return act({ action: 'trust', user: user(args[0]) }, 'Done.');
    case '!grant': return act({ action: 'grant', user: user(args[0]), level: (args[1] || '').toLowerCase() }, `Done: they keep at least ${args[1] || '?'} until \`!grant <@user> none\`. Roles follow within a couple of minutes.`);
    case '!verify': return act({ action: 'verify', report: Number(args[0]) }, `Report ${args[0]} marked as checked by staff.`);
    case '!staffhelp': return reply('`!open <id> <owner/repo or -> <name>` · `!hold <id>` · `!reject <id>` · `!retire <id>` · `!untrust <@user>` · `!trust <@user>` · `!grant <@user> <tester|trusted|veteran|lead|none>` · `!verify <reportId>`');
  }
}

// A message's member (with roles) comes with the event on Discord; if Fluxer leaves it out, ask the API
// and keep the answer for five minutes, so staff are never treated as visitors.
const members = new Map();
async function memberOf(msg) {
  if (msg.member?.roles) return msg.member;
  const hit = members.get(msg.author.id);
  if (hit && Date.now() - hit.at < 300e3) return hit.m;
  const m = await rest(`/guilds/${GUILD}/members/${msg.author.id}`).catch(() => null);
  if (m) members.set(msg.author.id, { m, at: Date.now() });
  return m;
}

async function onMessage(msg) {
  if (!msg.author || msg.author.bot || msg.webhook_id) return;
  const inGuild = msg.guild_id === GUILD;
  const member = inGuild ? await memberOf(msg) : null;
  if (inGuild && !member) return; // couldn't tell who this is: leave the message alone
  if (inGuild) {
    const why = verdict(msg, member);
    if (why) return enforce(msg, why);
    if (env.LAB_EVIDENCE_CHANNEL && msg.channel_id === env.LAB_EVIDENCE_CHANNEL && !(member?.roles || []).some((r) => STAFF.has(r))) {
      const img = (msg.attachments || []).find((a) => /^image\//.test(a.content_type || '') || /\.(png|jpe?g|webp)$/i.test(a.filename || ''));
      if (!img) return enforce(msg, '#evidence is for screenshots only. Post one, then use "Copy message link" and paste it into your report.');
      // 3840×2160 give or take 3% (windowed title bars, small crops): the same margin as evidenceSizeOk in lab-engine.js.
      const right = Math.abs(img.width - 3840) <= 115 && Math.abs(img.height - 2160) <= 64;
      await rest(`/channels/${msg.channel_id}/messages/${msg.id}/reactions/${encodeURIComponent(right ? '✅' : '❌')}/@me`, { method: 'PUT' }).catch(() => {});
      if (!right && img.width) await dm(msg.author.id, `Your screenshot is ${img.width}×${img.height}, so the game wasn't outputting 4K (that's usually your screen's size). Evidence has to show the 4K output, 3840×2160, with your fps overlay.\n\n${FOURK}`);
      return;
    }
  }
  if (msg.content?.startsWith('!')) {
    const staff = (member?.roles || []).some((r) => STAFF.has(r));
    if (inGuild && env.LAB_BOTCMD_CHANNEL && msg.channel_id !== env.LAB_BOTCMD_CHANNEL && !staff) return; // only in #bot-commands and DMs
    return command(msg, member);
  }
}

async function onMemberAdd(m) {
  if (m.guild_id !== GUILD || m.user?.bot) return;
  await dm(m.user.id, [
    'Welcome to the **PortWatch Lab**. Here\'s how to start testing:',
    `1. Log in with Fluxer at ${SITE}/lab/ and add your PC's specs. That gives you the **Tester** role.`,
    '2. Pick a build in #now-testing, play it, and send a report from the Lab page.',
    `3. ${RULE}`,
    'Reports earn points; levels unlock images, private channels and more, but only if your reports hold up against everyone else\'s on similar PCs. Type `!help` in the server for commands.',
  ].join('\n'));
}

// ---------- gateway ----------

let seq = null, sessionId = null, resumeUrl = null, beat = null, acked = true, backoff = 1000;

async function connect() {
  let url = resumeUrl;
  if (!url) { const g = await rest('/gateway/bot'); url = g.url; }
  const ws = new WebSocket(`${url}${url.includes('?') ? '&' : '?'}v=1&encoding=json`);
  ws.onmessage = async (ev) => {
    const p = JSON.parse(typeof ev.data === 'string' ? ev.data : Buffer.from(ev.data).toString());
    if (p.s != null) seq = p.s;
    switch (p.op) {
      case 10: {
        clearInterval(beat); acked = true;
        beat = setInterval(() => { if (!acked) { log('no heartbeat ack, reconnecting'); ws.close(4000); return; } acked = false; ws.send(JSON.stringify({ op: 1, d: seq })); }, p.d.heartbeat_interval);
        if (sessionId) ws.send(JSON.stringify({ op: 6, d: { token: TOKEN, session_id: sessionId, seq } }));
        else ws.send(JSON.stringify({ op: 2, d: { token: TOKEN, properties: { os: process.platform, browser: 'portwatch-lab', device: 'portwatch-lab' }, ignored_events: ['TYPING_START', 'PRESENCE_UPDATE', 'VOICE_STATE_UPDATE', 'MESSAGE_REACTION_ADD', 'MESSAGE_REACTION_REMOVE'] } }));
        return;
      }
      case 11: acked = true; return;
      case 1: ws.send(JSON.stringify({ op: 1, d: seq })); return;
      case 7: ws.close(4000); return;
      case 9: sessionId = null; resumeUrl = null; await sleep(2000); ws.close(4000); return;
      case 0: break;
      default: log('unknown op', p.op); return;
    }
    try {
      if (p.t === 'READY') { sessionId = p.d.session_id; resumeUrl = p.d.resume_gateway_url || null; backoff = 1000; log('ready as', p.d.user?.username); }
      else if (p.t === 'RESUMED') { backoff = 1000; log('resumed'); }
      else if (p.t === 'MESSAGE_CREATE') await onMessage(p.d);
      else if (p.t === 'GUILD_MEMBER_ADD') await onMemberAdd(p.d);
    } catch (e) { log('handler error', p.t, e.message); }
  };
  ws.onclose = (ev) => {
    clearInterval(beat);
    log('gateway closed', ev.code, ev.reason || '');
    if ([4004, 4010, 4011, 4012, 4013, 4014].includes(ev.code)) { log('fatal close code; check the token and gateway version'); process.exit(1); }
    if (ev.code === 4007 || ev.code === 4009) { sessionId = null; resumeUrl = null; }
    setTimeout(() => connect().catch((e) => { log('reconnect failed', e.message); ws.onclose({ code: 0 }); }), backoff);
    backoff = Math.min(backoff * 2, 60_000);
  };
  ws.onerror = (e) => log('gateway error', e.message || '');
}

// Role changes queued by the Lab API (levels → roles), sent a few at a time.
setInterval(() => { if (env.LAB_ADMIN_TOKEN) lab('/admin/roles', { method: 'POST', body: '{}' }).then((r) => r.done && log('roles synced', r.done)).catch((e) => log('role sync failed', e.message)); }, 120_000);

connect().catch((e) => { log('could not connect', e.message); process.exit(1); });

// For tests.
export { verdict };
