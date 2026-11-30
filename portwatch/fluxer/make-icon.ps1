param([string]$Out, [int]$Size = 1024)
# Draws the PortWatch Lab icon (the flask badge from the site's Lab bar) as a PNG, using WPF (built into Windows).
Add-Type -AssemblyName PresentationCore, PresentationFramework, WindowsBase
$S = [double]$Size
$dv = New-Object System.Windows.Media.DrawingVisual
$dc = $dv.RenderOpen()

# Background: the Lab gradient, teal (top left) to blue to violet (bottom right), full bleed for round crops.
$grad = New-Object System.Windows.Media.LinearGradientBrush
$grad.StartPoint = New-Object System.Windows.Point 0, 0
$grad.EndPoint = New-Object System.Windows.Point 1, 1
$grad.GradientStops.Add((New-Object System.Windows.Media.GradientStop ([System.Windows.Media.ColorConverter]::ConvertFromString('#00C2A8')), 0))
$grad.GradientStops.Add((New-Object System.Windows.Media.GradientStop ([System.Windows.Media.ColorConverter]::ConvertFromString('#2F8CFF')), 0.55))
$grad.GradientStops.Add((New-Object System.Windows.Media.GradientStop ([System.Windows.Media.ColorConverter]::ConvertFromString('#7A5CFF')), 1))
$dc.DrawRectangle($grad, $null, (New-Object System.Windows.Rect 0, 0, $S, $S))

# A soft light in the top-left corner, for depth.
$glow = New-Object System.Windows.Media.RadialGradientBrush
$glow.Center = New-Object System.Windows.Point 0.25, 0.2
$glow.GradientOrigin = $glow.Center
$glow.RadiusX = 0.7; $glow.RadiusY = 0.7
$glow.GradientStops.Add((New-Object System.Windows.Media.GradientStop ([System.Windows.Media.Color]::FromArgb(70, 255, 255, 255)), 0))
$glow.GradientStops.Add((New-Object System.Windows.Media.GradientStop ([System.Windows.Media.Color]::FromArgb(0, 255, 255, 255)), 1))
$dc.DrawRectangle($glow, $null, (New-Object System.Windows.Rect 0, 0, $S, $S))

# The flask, from the site's 24x24 icon, scaled so it fills about 56% of the badge and sits in the middle.
$k = $S * 0.56 / 18
$tg = New-Object System.Windows.Media.TransformGroup
$tg.Children.Add((New-Object System.Windows.Media.ScaleTransform $k, $k))
$tg.Children.Add((New-Object System.Windows.Media.TranslateTransform ($S / 2 - 12 * $k), ($S / 2 - 12 * $k)))
$dc.PushTransform($tg)
$white = [System.Windows.Media.Brushes]::White
$pen = New-Object System.Windows.Media.Pen $white, 1.8
$pen.StartLineCap = 'Round'; $pen.EndLineCap = 'Round'; $pen.LineJoin = 'Round'
# Liquid: a translucent fill inside the flask's lower part.
$liquid = [System.Windows.Media.Geometry]::Parse('M7.6 14.5h8.8L18.3 18.2A1.9 1.9 0 0 1 17.4 21H6.6A1.9 1.9 0 0 1 5.7 18.2Z')
$dc.DrawGeometry((New-Object System.Windows.Media.SolidColorBrush ([System.Windows.Media.Color]::FromArgb(90, 255, 255, 255))), $null, $liquid)
$dc.DrawGeometry($null, $pen, [System.Windows.Media.Geometry]::Parse('M9.5 3h5M10.5 3v6.1L5 18.2A1.9 1.9 0 0 0 6.6 21h10.8a1.9 1.9 0 0 0 1.6-2.8L13.5 9.1V3'))
$dc.DrawGeometry($null, $pen, [System.Windows.Media.Geometry]::Parse('M7.6 14.5h8.8'))
$dc.DrawEllipse($white, $null, (New-Object System.Windows.Point 10.4, 17.4), 0.9, 0.9)
$dc.DrawEllipse($white, $null, (New-Object System.Windows.Point 13.8, 16.6), 0.6, 0.6)
$dc.Pop()
$dc.Close()

$bmp = New-Object System.Windows.Media.Imaging.RenderTargetBitmap $Size, $Size, 96, 96, ([System.Windows.Media.PixelFormats]::Pbgra32)
$bmp.Render($dv)
$enc = New-Object System.Windows.Media.Imaging.PngBitmapEncoder
$enc.Frames.Add([System.Windows.Media.Imaging.BitmapFrame]::Create($bmp))
$fs = [IO.File]::Create($Out)
$enc.Save($fs)
$fs.Close()
"Saved $Out ($((Get-Item $Out).Length) bytes)"
