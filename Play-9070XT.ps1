param(
    [switch]$FourK,
    [string]$Exe = (Join-Path $PSScriptRoot '..\..\Game\game_scarlett_master.exe')
)

$play = Join-Path $PSScriptRoot 'scripts\play.ps1'

# Microsoft GDK tools, when installed: the title does not need them to run,
# but the shader checks and PIX do. The newest Scarlett dxc is used, and the
# GDK tools are put ahead on PATH for this process and the game.
$gdk = 'C:\Program Files (x86)\Microsoft GDK'
$gdk_more = @{}
if (Test-Path -LiteralPath $gdk) {
    $gdk_more.VICTORY_GDK_ROOT = $gdk
    $dxc = Get-ChildItem -Path (Join-Path $gdk '*\GXDK\bin\Scarlett\dxc.exe') -ErrorAction SilentlyContinue |
        Sort-Object FullName -Descending |
        Select-Object -First 1
    if ($dxc) {
        $gdk_more.VICTORY_CONSOLE_DXC = $dxc.FullName
        $env:PATH = "$($dxc.DirectoryName);$(Join-Path $gdk 'bin');$env:PATH"
    }
}

if ($FourK) {
    $more = @{
        VICTORY_PORT_CONSTANTS = '0'
        VICTORY_PANEL = '1'
        VICTORY_PANEL_LOG = '1'
        VICTORY_LOG = 'warn,victory_gpu::perf=info'
    }
    foreach ($k in $gdk_more.Keys) { $more[$k] = $gdk_more[$k] }
    & $play -Build diag -Log -Exe $Exe -More $more
    return
}

$settings = @{
    VICTORY_OUTPUT = '1920x1080'
    VICTORY_D3D12_ADAPTER = 'Radeon RX 9070'
    VICTORY_FRAME_INTERVAL_MS = '16.667'
    VICTORY_PANEL = '1'
    VICTORY_PANEL_LOG = '1'
    VICTORY_LOG = 'warn,victory_gpu::perf=info'
    VICTORY_UPLOAD_AHEAD = '0'
    VICTORY_TEXTURE_ONCE = '0'
    VICTORY_PORT_DESCRIPTORS = '1'
}
foreach ($k in $gdk_more.Keys) { $settings[$k] = $gdk_more[$k] }

& $play -Build diag -NoFast -NoStream -NoSoftPages -Log -Exe $Exe -More $settings
