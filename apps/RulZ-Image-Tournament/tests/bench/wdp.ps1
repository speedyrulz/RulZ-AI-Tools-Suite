param($Dir)
Add-Type -AssemblyName PresentationCore, WindowsBase
$i = [IO.File]::OpenRead("$Dir\12mp-0.jpg"); $f = [Windows.Media.Imaging.BitmapFrame]::Create($i, 'None', 'OnLoad'); $i.Close()
$e = New-Object Windows.Media.Imaging.WmpBitmapEncoder; $e.ImageQualityLevel = 0.9; $e.Frames.Add([Windows.Media.Imaging.BitmapFrame]::Create($f)); $o = [IO.File]::Create("$Dir\12mp-0.wdp"); $e.Save($o); $o.Close()
