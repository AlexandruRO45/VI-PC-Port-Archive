# Builds the PortWatch Lab server layout (fluxer/server-template.json) in an existing Fluxer server.
# Works in Windows PowerShell 5.1, no installs. Safe to re-run: it finds roles and channels by name and
# updates them instead of making copies.
#
#   Get the link that adds the bot to your server (no token needed, changes nothing):
#     powershell -ExecutionPolicy Bypass -File fluxer\setup-server.ps1 -InviteLink -ClientId <application id> -GuildId <server id>
#   See the plan without touching anything:
#     powershell -ExecutionPolicy Bypass -File fluxer\setup-server.ps1 -DryRun
#   Apply it (asks for the bot token if FLUXER_BOT_TOKEN isn't set):
#     powershell -ExecutionPolicy Bypass -File fluxer\setup-server.ps1 -GuildId 123456789012345678
#
# Before running it: create the server in Fluxer, create an application with a bot, and add the bot to
# the server with the permissions number this script prints in -DryRun. Drag the bot's own role to the
# top of the role list, or it can't manage the roles it creates.
# Afterwards: the ids and webhook addresses it prints go into Cloudflare and GitHub (see LAB.md). They are
# also saved to fluxer\server-ids.local.json, which git ignores: webhook addresses are passwords.
param(
  [string]$GuildId = $env:FLUXER_GUILD_ID,
  [string]$Api = $(if ($env:FLUXER_API) { $env:FLUXER_API } else { 'https://fluxer.com/api/v1' }),
  [switch]$DryRun,
  [switch]$NoPosts,
  [switch]$InviteLink,
  [string]$ClientId = $env:FLUXER_CLIENT_ID
)
$ErrorActionPreference = 'Stop'
$Api = $Api.TrimEnd('/')
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$template = [IO.File]::ReadAllText((Join-Path $here 'server-template.json'), [Text.Encoding]::UTF8) | ConvertFrom-Json

# Permission bits, from docs.fluxer.com/http-api/permissions (checked 2026-11-29).
$Bits = @{
  CREATE_INSTANT_INVITE = 0; KICK_MEMBERS = 1; BAN_MEMBERS = 2; ADMINISTRATOR = 3; MANAGE_CHANNELS = 4; MANAGE_GUILD = 5
  ADD_REACTIONS = 6; VIEW_AUDIT_LOG = 7; PRIORITY_SPEAKER = 8; STREAM = 9; VIEW_CHANNEL = 10; SEND_MESSAGES = 11
  SEND_TTS_MESSAGES = 12; MANAGE_MESSAGES = 13; EMBED_LINKS = 14; ATTACH_FILES = 15; READ_MESSAGE_HISTORY = 16
  MENTION_EVERYONE = 17; USE_EXTERNAL_EMOJIS = 18; CONNECT = 20; SPEAK = 21; MUTE_MEMBERS = 22; DEAFEN_MEMBERS = 23
  MOVE_MEMBERS = 24; USE_VAD = 25; CHANGE_NICKNAME = 26; MANAGE_NICKNAMES = 27; MANAGE_ROLES = 28; MANAGE_WEBHOOKS = 29
  MANAGE_EXPRESSIONS = 30; MANAGE_THREADS = 34; CREATE_PUBLIC_THREADS = 35; CREATE_PRIVATE_THREADS = 36
  USE_EXTERNAL_STICKERS = 37; SEND_MESSAGES_IN_THREADS = 38; MODERATE_MEMBERS = 40; CREATE_EXPRESSIONS = 43
  PIN_MESSAGES = 51; BYPASS_SLOWMODE = 52
}
function Get-Mask([string[]]$Names) {
  [uint64]$m = 0
  foreach ($n in $Names) {
    if (-not $Bits.ContainsKey($n)) { throw "Unknown permission name in the template: $n" }
    $m = $m -bor ([uint64]1 -shl $Bits[$n])
  }
  return $m
}

# What the bot itself needs when it's added to the server.
$botInstall = Get-Mask @('VIEW_CHANNEL', 'SEND_MESSAGES', 'READ_MESSAGE_HISTORY', 'EMBED_LINKS', 'ATTACH_FILES', 'ADD_REACTIONS',
  'MANAGE_MESSAGES', 'MANAGE_ROLES', 'MANAGE_CHANNELS', 'MANAGE_WEBHOOKS', 'MODERATE_MEMBERS')

# Roles in order, top first. "everyone" is the server's @everyone role (its id is the server id).
$levelOrder = @('everyone', 'tester', 'trusted', 'veteran', 'lead', 'staff')
$roleByKey = @{}
foreach ($r in $template.roles) { $roleByKey[$r.key] = $r }

# The permission overwrites a channel needs, as a list of { key, allow, deny } with role keys (ids come later).
function Get-Overwrites($ch) {
  $view = if ($ch.view) { $ch.view } else { 'everyone' }
  $send = if ($ch.send) { $ch.send } else { 'everyone' }
  $talk = if ($ch.type -eq 'voice') { @('CONNECT', 'SPEAK') } else { @('SEND_MESSAGES') }
  $acc = [ordered]@{}
  $add = {
    param($key, [string[]]$allow, [string[]]$deny)
    if (-not $acc.Contains($key)) { $acc[$key] = @{ allow = [uint64]0; deny = [uint64]0 } }
    if ($allow) { $acc[$key].allow = $acc[$key].allow -bor (Get-Mask $allow) }
    if ($deny) { $acc[$key].deny = $acc[$key].deny -bor (Get-Mask $deny) }
  }
  if ($ch.stage) {
    # A stage (Fluxer has no stage channel type): anyone can join and listen. Without Speak, Fluxer joins
    # them muted ("suppressed"). Only the Stage Speaker role and staff can talk, stream or use voice
    # activity. Veterans have Speak and Stream everywhere, so they're denied here; a role's allow beats
    # another role's deny, so a Veteran who is also a Stage Speaker can still talk.
    & $add 'everyone' @('CONNECT') @('SPEAK', 'STREAM', 'USE_VAD')
    & $add 'veteran' @() @('SPEAK', 'STREAM', 'USE_VAD')
    & $add 'stage' @('CONNECT', 'SPEAK', 'STREAM', 'USE_VAD', 'PRIORITY_SPEAKER') @()
    # Muting and moving people on stage comes from Lab Staff's own Mute and Move Members (ticked by hand).
    & $add 'staff' @('VIEW_CHANNEL', 'CONNECT', 'SPEAK', 'STREAM', 'USE_VAD', 'PRIORITY_SPEAKER') @()
    & $add 'bot' @('VIEW_CHANNEL', 'CONNECT', 'SPEAK') @()
    $list = New-Object System.Collections.ArrayList
    foreach ($k in $acc.Keys) { [void]$list.Add([pscustomobject]@{ key = $k; allow = $acc[$k].allow; deny = $acc[$k].deny }) }
    return , $list
  }
  if ($view -ne 'everyone') { & $add 'everyone' @() @('VIEW_CHANNEL'); & $add $view @('VIEW_CHANNEL') @() }
  if ($send -ne 'everyone') { & $add 'everyone' @() $talk }
  if ($send -ne 'everyone' -and $send -ne 'none') { & $add $send $talk @() }
  if ($ch.attach) { & $add $ch.attach @('ATTACH_FILES') @() }
  # Staff and the bot can always see and post where others can't.
  if ($view -ne 'everyone' -or $send -ne 'everyone') {
    & $add 'staff' (@('VIEW_CHANNEL') + $talk) @()
    & $add 'bot' (@('VIEW_CHANNEL', 'EMBED_LINKS', 'ATTACH_FILES') + $talk) @()
  }
  $list = New-Object System.Collections.ArrayList
  foreach ($k in $acc.Keys) { [void]$list.Add([pscustomobject]@{ key = $k; allow = $acc[$k].allow; deny = $acc[$k].deny }) }
  return , $list
}

# The browser link that adds the bot. Fluxer's API route /oauth2/authorize redirects to this consent page
# (checked 2026-11-29: https://fluxer.com/api/v1/oauth2/authorize -> 302 https://fluxer.com/oauth2/authorize).
# Installing needs Manage Server or Administrator in that server. A non-zero permissions value makes Fluxer
# create a role named after the application, with those permissions, and give it to the bot.
if ($InviteLink) {
  if (-not $ClientId) { throw 'Give your application id: -ClientId 123... (it is the part before the dot in the bot token).' }
  $link = "https://fluxer.com/oauth2/authorize?client_id=$ClientId&scope=bot&permissions=$botInstall"
  if ($GuildId) { $link += "&guild_id=$GuildId&disable_guild_select=true" }
  'Open this link in the browser where you are signed in to Fluxer, check the server, and approve:'
  $link
  return
}

if ($DryRun) {
  "Add the bot to your server with permissions = $botInstall"
  ''
  "@everyone: $(Get-Mask $template.everyone)  ($($template.everyone -join ', '))"
  foreach ($r in $template.roles) { "Role '$($r.name)'$(if ($r.level) { " (level $($r.level))" }): $(Get-Mask $r.permissions)" }
  ''
  foreach ($cat in $template.categories) {
    "[$($cat.name)]"
    foreach ($ch in $cat.channels) {
      $ows = Get-Overwrites $ch
      $desc = ($ows | ForEach-Object { "$($_.key) +$($_.allow)/-$($_.deny)" }) -join '; '
      "  #$($ch.name)$(if ($ch.type -eq 'voice') { ' (voice)' })  view=$(if ($ch.view) { $ch.view } else { 'everyone' }) send=$(if ($ch.send) { $ch.send } else { 'everyone' })$(if ($ch.slowmode) { " slowmode=$($ch.slowmode)s" })$(if ($ch.webhook) { " webhook=$($ch.webhook)" })$(if ($ch.post) { ' +pinned text' })"
      "      $desc"
    }
  }
  return
}

if (-not $GuildId) { throw 'Give the server id: -GuildId 123... (Fluxer: right-click the server, Copy ID).' }
$Token = $env:FLUXER_BOT_TOKEN
if (-not $Token) {
  $secure = Read-Host 'Bot token (input hidden)' -AsSecureString
  $Token = [Runtime.InteropServices.Marshal]::PtrToStringAuto([Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure))
}

function Invoke-Fluxer([string]$Method, [string]$Path, $Body = $null) {
  for ($i = 0; $i -lt 8; $i++) {
    try {
      $p = @{ Method = $Method; Uri = "$Api$Path"; Headers = @{ Authorization = "Bot $Token" }; UserAgent = 'PortWatchLabSetup (portwatch-vi.xyz, 1.0)'; UseBasicParsing = $true }
      if ($null -ne $Body) { $p.Body = [Text.Encoding]::UTF8.GetBytes((ConvertTo-Json -InputObject $Body -Depth 8 -Compress)); $p.ContentType = 'application/json; charset=utf-8' }
      $res = Invoke-WebRequest @p
      # Decode as UTF-8 ourselves: 5.1 may guess another encoding and garble names with accents.
      $text = [Text.Encoding]::UTF8.GetString($res.RawContentStream.ToArray())
      if ($text) { return ($text | ConvertFrom-Json) }
      return $null
    } catch [System.Net.WebException] {
      $resp = $_.Exception.Response
      if ($resp -and [int]$resp.StatusCode -eq 429) {
        $wait = 2.0
        try { $wait = [double]$resp.Headers['Retry-After'] } catch { }
        Write-Host "  (rate limited, waiting $wait s)"
        Start-Sleep -Milliseconds ([int](($wait + 0.25) * 1000))
        continue
      }
      $text = ''
      if ($resp) { $text = (New-Object IO.StreamReader($resp.GetResponseStream())).ReadToEnd() }
      throw "Fluxer answered $(if ($resp) { [int]$resp.StatusCode }) to $Method $Path : $text"
    }
  }
  throw "Still rate limited on $Method $Path"
}

$me = Invoke-Fluxer GET '/users/@me'
Write-Host "Signed in as bot $($me.username) ($($me.id))"

# ---- Roles ----
$existing = @(Invoke-Fluxer GET "/guilds/$GuildId/roles")
$ids = @{ everyone = $GuildId }

# Fluxer won't let a bot give a role a permission the bot doesn't have itself (403 MISSING_PERMISSIONS,
# seen 2026-11-29 on Lab Staff's kick and ban). So each role gets only what the bot may grant, permissions
# the bot can't control are left as they are (so ones you tick by hand survive a re-run), and the rest are
# listed at the end for you to tick in Server Settings > Roles.
$botMember = Invoke-Fluxer GET "/guilds/$GuildId/members/$($me.id)"
[uint64]$botPerms = 0
foreach ($role in $existing) {
  if ([string]$role.id -eq $GuildId -or $botMember.roles -contains $role.id) { $botPerms = $botPerms -bor [uint64]$role.permissions }
}
if (($botPerms -band ([uint64]1 -shl $Bits['ADMINISTRATOR'])) -ne 0) { $botPerms = [uint64]::MaxValue }
$notBot = [uint64]::MaxValue -bxor $botPerms
$byHand = [ordered]@{}
# The bot can only edit roles strictly below its own highest role. If a role from the template sits at or above
# that (say Lab Bot was dragged to the top), it's left exactly as it is.
$botTop = (@($existing | Where-Object { $botMember.roles -contains $_.id } | ForEach-Object { [int]$_.position }) + 0 | Measure-Object -Maximum).Maximum
foreach ($r in $template.roles) {
  $want = Get-Mask $r.permissions
  $can = $want -band $botPerms
  $found = $existing | Where-Object { $_.name -eq $r.name } | Select-Object -First 1
  if (-not $found) {
    Write-Host "Creating role $($r.name)"
    $found = Invoke-Fluxer POST "/guilds/$GuildId/roles" @{ name = $r.name; color = [int]$r.color; permissions = $can.ToString() }
  } elseif ([int]$found.position -ge $botTop) {
    $ids[$r.key] = [string]$found.id
    $missing = @($r.permissions | Where-Object { ([uint64]$found.permissions -band ([uint64]1 -shl $Bits[$_])) -eq 0 })
    if ($missing.Count) { $byHand[$r.name] = $missing }
    Write-Host "  $($r.name) is at or above the bot's highest role, so it's left as it is."
    continue
  }
  $cur = [uint64]$found.permissions
  $body = @{ name = $r.name; color = [int]$r.color; hoist = [bool]$r.hoist; mentionable = $false }
  # Only send permissions when the part the bot controls is wrong, and never touch the rest.
  if (($cur -band $botPerms) -ne $can) { $body.permissions = ($can -bor ($cur -band $notBot)).ToString() }
  [void](Invoke-Fluxer PATCH "/guilds/$GuildId/roles/$($found.id)" $body)
  $missing = @($r.permissions | Where-Object { $bit = [uint64]1 -shl $Bits[$_]; ($botPerms -band $bit) -eq 0 -and ($cur -band $bit) -eq 0 })
  if ($missing.Count) { $byHand[$r.name] = $missing }
  $ids[$r.key] = [string]$found.id
}
Write-Host 'Roles ready (@everyone is trimmed last, after the channels).'

# Put them in order just under the bot's own highest role (the bot can only manage roles below its own).
try {
  $botMember = Invoke-Fluxer GET "/guilds/$GuildId/members/$($me.id)"
  $all = @(Invoke-Fluxer GET "/guilds/$GuildId/roles")
  $top = (@($all | Where-Object { $botMember.roles -contains $_.id } | ForEach-Object { [int]$_.position }) + 0 | Measure-Object -Maximum).Maximum
  # Only the template roles the bot can move (below its highest role), in template order.
  $movable = @($template.roles | ForEach-Object { $id = $ids[$_.key]; $all | Where-Object { [string]$_.id -eq $id -and [int]$_.position -lt $top } })
  $inOrder = $true
  for ($i = 1; $i -lt $movable.Count; $i++) { if ([int]$movable[$i].position -ge [int]$movable[$i - 1].position) { $inOrder = $false } }
  if ($inOrder) { Write-Host 'Roles already in order.' }
  else {
    $order = New-Object System.Collections.ArrayList
    $pos = $top - 1
    foreach ($ro in $movable) { [void]$order.Add(@{ id = [string]$ro.id; position = [Math]::Max(1, $pos) }); $pos-- }
    [void](Invoke-Fluxer PATCH "/guilds/$GuildId/roles" $order.ToArray())
    Write-Host 'Roles ordered under the bot''s own role.'
  }
} catch { Write-Warning "Couldn't order the roles ($_). In Server Settings, drag the bot's role above Lab Staff, and the others into the template's order." }
if ($botMember.roles -notcontains $ids['bot']) { try { [void](Invoke-Fluxer PUT "/guilds/$GuildId/members/$($me.id)/roles/$($ids['bot'])") } catch { Write-Warning "Couldn't give the bot the Lab Bot role: $_" } }

# ---- Channels ----
# Channel overwrites, minus any permission the bot doesn't hold itself (Fluxer would refuse the whole channel).
# What's left out is listed at the end: give the Lab Bot role those permissions and re-run to finish.
$channelGaps = [ordered]@{}
function ConvertTo-FluxerOverwrites($ows, [string]$chName) {
  $list = New-Object System.Collections.ArrayList
  foreach ($o in $ows) {
    $lost = ($o.allow -bor $o.deny) -band $notBot
    if ($lost) {
      $names = @($Bits.GetEnumerator() | Where-Object { ($lost -band ([uint64]1 -shl $_.Value)) -ne 0 } | ForEach-Object { ($_.Key -replace '_', ' ').ToLower() })
      if (-not $channelGaps.Contains($chName)) { $channelGaps[$chName] = New-Object System.Collections.Generic.SortedSet[string] }
      foreach ($n in $names) { [void]$channelGaps[$chName].Add($n) }
    }
    [void]$list.Add(@{ id = $ids[$o.key]; type = 0; allow = ($o.allow -band $botPerms).ToString(); deny = ($o.deny -band $botPerms).ToString() })
  }
  return , $list.ToArray()
}
$channels = @(Invoke-Fluxer GET "/guilds/$GuildId/channels")
$out = [ordered]@{ roles = [ordered]@{}; channels = [ordered]@{}; webhooks = [ordered]@{} }
$idsFile = Join-Path $here 'server-ids.local.json'
$prevIds = if (Test-Path $idsFile) { [IO.File]::ReadAllText($idsFile) | ConvertFrom-Json } else { $null }
$catPos = 0
foreach ($cat in $template.categories) {
  $c = $channels | Where-Object { $_.type -eq 4 -and $_.name -eq $cat.name } | Select-Object -First 1
  if (-not $c) { Write-Host "Creating category $($cat.name)"; $c = Invoke-Fluxer POST "/guilds/$GuildId/channels" @{ type = 4; name = $cat.name } }
  $catPos++
  foreach ($ch in $cat.channels) {
    $type = if ($ch.type -eq 'voice') { 2 } else { 0 }
    $body = @{ name = $ch.name; parent_id = [string]$c.id; permission_overwrites = (ConvertTo-FluxerOverwrites (Get-Overwrites $ch) $ch.name) }
    if ($type -eq 0) { $body.topic = [string]$ch.topic; $body.rate_limit_per_user = [int]$ch.slowmode }
    if ($type -eq 2 -and $null -ne $ch.limit) { $body.user_limit = [int]$ch.limit } # 0 = no limit
    $x = $channels | Where-Object { $_.type -eq $type -and $_.name -eq $ch.name } | Select-Object -First 1
    if ($x) { $x = Invoke-Fluxer PATCH "/channels/$($x.id)" $body }
    else { Write-Host "Creating #$($ch.name)"; $body.type = $type; $x = Invoke-Fluxer POST "/guilds/$GuildId/channels" $body }
    $out.channels[$ch.name] = [string]$x.id
    if ($ch.post -and -not $NoPosts) {
      $last = @(Invoke-Fluxer GET "/channels/$($x.id)/messages?limit=1")
      if (-not $last.Count -or -not $last[0]) {
        $m = Invoke-Fluxer POST "/channels/$($x.id)/messages" @{ content = [string]$ch.post; allowed_mentions = @{ parse = @() } }
        try { [void](Invoke-Fluxer PUT "/channels/$($x.id)/pins/$($m.id)") } catch { }
        Write-Host "  posted the #$($ch.name) text"
      }
    }
    if ($ch.webhook) {
      $hooks = @(Invoke-Fluxer GET "/channels/$($x.id)/webhooks")
      $h = $hooks | Where-Object { $_.name -eq 'PortWatch Lab' } | Select-Object -First 1
      if (-not $h) { $h = Invoke-Fluxer POST "/channels/$($x.id)/webhooks" @{ name = 'PortWatch Lab' } }
      # A listed webhook may come back without its token: keep the address saved on the first run then.
      $out.webhooks[$ch.webhook] = if ($h.token) { "$Api/webhooks/$($h.id)/$($h.token)" } elseif ($prevIds.webhooks.($ch.webhook)) { [string]$prevIds.webhooks.($ch.webhook) } else { "(token not returned: delete the 'PortWatch Lab' webhook in #$($ch.name) and re-run)" }
    }
  }
}
# Last: @everyone (visitors) gets only view, read history and send. Done after the channels, because the bot
# needs some of @everyone's current permissions to set channel overwrites.
[void](Invoke-Fluxer PATCH "/guilds/$GuildId/roles/$GuildId" @{ permissions = (Get-Mask $template.everyone).ToString() })
Write-Host '@everyone trimmed to view, read history and send.'
foreach ($k in $ids.Keys) { $out.roles[$k] = $ids[$k] }

$labRoles = [ordered]@{ tester = $ids['tester']; trusted = $ids['trusted']; veteran = $ids['veteran']; lead = $ids['lead'] }
$file = Join-Path $here 'server-ids.local.json'
[IO.File]::WriteAllText($file, (ConvertTo-Json -InputObject $out -Depth 5), (New-Object Text.UTF8Encoding $false))
''
'Done. Copy these into Cloudflare (Pages project > Settings > Variables and secrets):'
"  FLUXER_GUILD_ID       = $GuildId"
"  LAB_ROLES             = $(ConvertTo-Json -InputObject $labRoles -Compress)"
"  LAB_EVIDENCE_CHANNEL  = $($out.channels['evidence'])"
"  LAB_WEBHOOK_TESTING   = (in $file)"
"  LAB_WEBHOOK_NOMINATIONS = (in $file)"
''
'And into the bot''s settings:'
"  STAFF_ROLE_IDS        = $($ids['staff'])"
"  TESTER_ROLE_ID        = $($ids['tester'])"
"  TRUSTED_ROLE_ID       = $($ids['trusted'])"
"  LAB_EVIDENCE_CHANNEL  = $($out.channels['evidence'])"
"  LAB_MODLOG_CHANNEL    = $($out.channels['mod-log'])"
"  LAB_BOTCMD_CHANNEL    = $($out.channels['bot-commands'])"
''
"Webhook addresses (LAB_WEBHOOK_RESULTS and LAB_WEBHOOK_STAFF also go into GitHub secrets) are saved in $file. Treat them like passwords."
if ($byHand.Count) {
  ''
  'The bot is not allowed to grant these, so tick them yourself in Server Settings > Roles:'
  foreach ($k in $byHand.Keys) { "  $k : $(($byHand[$k] | ForEach-Object { ($_ -replace '_', ' ').ToLower() }) -join ', ')" }
}
if ($channelGaps.Count) {
  ''
  'Some channel permissions were left out because the bot does not have them itself. Give the Lab Bot role these'
  'permissions in Server Settings > Roles, then run this script again to finish:'
  foreach ($k in $channelGaps.Keys) { "  #$k : $(@($channelGaps[$k]) -join ', ')" }
}
