$ErrorActionPreference = 'Stop'
& (Join-Path $PSScriptRoot 'build-launcher.ps1')
$exe = Join-Path (Split-Path $PSScriptRoot -Parent) 'target\launcher\Foxhound.exe'
$settings = [Reflection.Assembly]::Load([IO.File]::ReadAllBytes($exe)).GetType('Foxhound.Settings', $true)
$stamp = $settings.GetMethod('ShaderSwitchStamp')

$switches = [Collections.Generic.Dictionary[string,string]]::new([StringComparer]::OrdinalIgnoreCase)
$switches['VICTORY_NATIVE_ULTRAWIDE'] = '5120x1440'
$switches['VICTORY_DLSS'] = '1'
$switches['VICTORY_DLSS_MODE'] = 'quality'
$quality = $stamp.Invoke($null, (, $switches))
$switches['VICTORY_DLSS_MODE'] = 'dlaa'
if ($quality -ceq $stamp.Invoke($null, (, $switches))) { throw 'At 5120x1440 DLAA must prepare shaders again after Quality.' }

$switches['VICTORY_DLSS'] = '0'
$switches['VICTORY_DLSS_MODE'] = 'quality'
$switches['VICTORY_FSR_UPSCALE'] = '0'
$noUpscaler = $stamp.Invoke($null, (, $switches))
$switches['VICTORY_FSR_UPSCALE'] = '1'
if ($noUpscaler -ceq $stamp.Invoke($null, (, $switches))) { throw 'At 5120x1440 the upscaler route must invalidate shader preparation.' }

$switches['VICTORY_DLSS'] = '1'
$switches['VICTORY_FSR_UPSCALE'] = '0'
foreach ($resolution in @('3840x1080', '3440x1440')) {
    $switches['VICTORY_NATIVE_ULTRAWIDE'] = $resolution
    $switches['VICTORY_DLSS_MODE'] = 'quality'
    $quality = $stamp.Invoke($null, (, $switches))
    $switches['VICTORY_DLSS_MODE'] = 'dlaa'
    if ($quality -cne $stamp.Invoke($null, (, $switches))) { throw "At $resolution the upscaler mode must reuse shader preparation." }
}

'Launcher shader preparation stamp tests passed.'
