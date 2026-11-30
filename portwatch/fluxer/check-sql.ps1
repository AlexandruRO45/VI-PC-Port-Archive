param([string]$Schema, [string]$Source)
# Compiles every SQL statement in the Lab API against the D1 schema, using Windows' own SQLite (winsqlite3.dll).
Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class Lite {
  [DllImport("winsqlite3.dll", CharSet = CharSet.Unicode)] public static extern int sqlite3_open16(string f, out IntPtr db);
  [DllImport("winsqlite3.dll", CharSet = CharSet.Unicode)] public static extern int sqlite3_prepare16_v2(IntPtr db, string sql, int n, out IntPtr stmt, IntPtr tail);
  [DllImport("winsqlite3.dll")] public static extern int sqlite3_step(IntPtr stmt);
  [DllImport("winsqlite3.dll")] public static extern int sqlite3_finalize(IntPtr stmt);
  [DllImport("winsqlite3.dll")] public static extern IntPtr sqlite3_errmsg16(IntPtr db);
  public static string Err(IntPtr db) { return Marshal.PtrToStringUni(sqlite3_errmsg16(db)); }
}
"@
$db = [IntPtr]::Zero
[void][Lite]::sqlite3_open16(':memory:', [ref]$db)
# Run the schema statement by statement (twice, to prove it's safe to re-run).
$schemaText = [IO.File]::ReadAllText($Schema) -replace '(?m)--.*$', ''
foreach ($pass in 1, 2) {
  foreach ($s in ($schemaText -split ';')) {
    if ($s.Trim() -eq '') { continue }
    $st = [IntPtr]::Zero
    $rc = [Lite]::sqlite3_prepare16_v2($db, $s, -1, [ref]$st, [IntPtr]::Zero)
    if ($rc -ne 0) { "SCHEMA ERROR (pass $pass): $([Lite]::Err($db)) in: $($s.Trim().Substring(0, [Math]::Min(80, $s.Trim().Length)))"; continue }
    [void][Lite]::sqlite3_step($st); [void][Lite]::sqlite3_finalize($st)
  }
}
$src = [IO.File]::ReadAllText($Source)
$found = [regex]::Matches($src, "prepare\(\s*(``([^``]*)``|'([^']*)'|""([^""]*)"")")
$ok = 0; $bad = 0
foreach ($m in $found) {
  $sql = @($m.Groups[2].Value, $m.Groups[3].Value, $m.Groups[4].Value) | Where-Object { $_ } | Select-Object -First 1
  if ($sql -match '\$\{') { "TEMPLATE (has interpolation, check by hand): $sql"; continue }
  $st = [IntPtr]::Zero
  $rc = [Lite]::sqlite3_prepare16_v2($db, $sql, -1, [ref]$st, [IntPtr]::Zero)
  if ($rc -ne 0) { $bad++; "ERROR: $([Lite]::Err($db))`n  in: $($sql -replace '\s+', ' ')" } else { $ok++ }
  [void][Lite]::sqlite3_finalize($st)
}
"Statements found: $($found.Count), compiled: $ok, failed: $bad"
