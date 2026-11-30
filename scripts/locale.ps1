# PowerShell 5.1 needs an explicit encoding when it reads the language packs.
param([string]$Message, [string]$Language)

$foxhoundLocales = @{}
foreach ($file in (Get-ChildItem -LiteralPath (Join-Path $PSScriptRoot '..\locales') -Filter '*.json' -File)) {
    $locale = Get-Content -LiteralPath $file.FullName -Raw -Encoding UTF8 | ConvertFrom-Json
    $foxhoundLocales[$locale.tag] = $locale
}

function Get-FoxhoundSetting([string]$Key) {
    if (-not $env:LOCALAPPDATA) { return }
    $path = Join-Path $env:LOCALAPPDATA 'foxhound\launcher.ini'
    $prefix = "$Key="
    $value = $null
    foreach ($line in (Get-Content -LiteralPath $path -Encoding UTF8 -ErrorAction SilentlyContinue)) {
        if ($line.StartsWith($prefix, [StringComparison]::Ordinal)) { $value = $line.Substring($prefix.Length) }
    }
    return $value
}

function Resolve-FoxhoundLanguage([string]$Language) {
    $choice = $Language
    if ([string]::IsNullOrWhiteSpace($choice)) { $choice = $env:VICTORY_MENU_LANGUAGE }
    if ([string]::IsNullOrWhiteSpace($choice)) { $choice = Get-FoxhoundSetting 'language' }

    $preferences = @($choice)
    if ([string]::IsNullOrWhiteSpace($choice) -or $choice.Trim() -in 'auto', 'system') {
        $preferences = @([Globalization.CultureInfo]::CurrentUICulture.Name)
        if (Get-Command Get-WinUserLanguageList -ErrorAction SilentlyContinue) {
            $preferences += @(Get-WinUserLanguageList -ErrorAction SilentlyContinue | ForEach-Object LanguageTag)
        }
    }
    foreach ($preferred in $preferences) {
        $tag = $preferred.Trim().Replace('_', '-')
        while ($tag) {
            if ($foxhoundLocales.ContainsKey($tag)) { return $foxhoundLocales[$tag].tag }
            foreach ($locale in $foxhoundLocales.Values) {
                if ($tag -in $locale.aliases) { return $locale.tag }
            }
            $i = $tag.LastIndexOf('-')
            if ($i -lt 0) { break }
            $tag = $tag.Substring(0, $i)
        }
    }
    return 'en'
}

$foxhoundLanguage = Resolve-FoxhoundLanguage $Language
function Get-FoxhoundText([string]$Id) {
    $template = $foxhoundLocales[$foxhoundLanguage].messages.$Id
    if ($null -eq $template) { $template = $foxhoundLocales['en'].messages.$Id }
    if ($null -eq $template) { return "[$Id]" }
    return $template -f $args
}

# Windows PowerShell decodes a native program's UTF-8 through this setting.
function Invoke-FoxhoundNative([string]$Program, [string[]]$Arguments) {
    $encoding = [Console]::OutputEncoding
    $language = $env:VICTORY_MENU_LANGUAGE
    try {
        [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
        $env:VICTORY_MENU_LANGUAGE = $foxhoundLanguage
        & $Program @Arguments
    } finally {
        [Console]::OutputEncoding = $encoding
        $env:VICTORY_MENU_LANGUAGE = $language
    }
}

if ($Message) {
    $encoding = [Console]::OutputEncoding
    try {
        if ([Console]::IsErrorRedirected) { [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false) }
        [Console]::Error.WriteLine((Get-FoxhoundText $Message))
    } finally {
        [Console]::OutputEncoding = $encoding
    }
}
