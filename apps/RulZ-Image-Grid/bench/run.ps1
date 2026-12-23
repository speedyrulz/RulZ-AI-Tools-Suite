# TEMPORARY: builds main's sources and this branch's and measures them in turns.
param($csc, $refs, $root)
$ErrorActionPreference = 'Stop'
$env:RULZ_BACKGROUND = ''
$repo = (Resolve-Path "$root\..\..").Path
$old = Join-Path $env:TEMP 'grid-old'
git -C $repo worktree add --detach $old '2175326e' 2>&1 | Out-Null
$sides = [ordered]@{ old = "$old\apps\RulZ-Image-Grid"; new = $root }
$b = Join-Path $env:TEMP 'grid-bench'; New-Item -ItemType Directory -Force $b | Out-Null
Write-Host "BENCH CPU $((Get-CimInstance Win32_Processor | Select-Object -First 1).Name); GPU $((Get-CimInstance Win32_VideoController).Name -join ', '); $((Get-CimInstance Win32_OperatingSystem).Caption)"
foreach ($k in $sides.Keys) {
    $d = $sides[$k]
    $res = @("-resource:$d\src\Theme.xaml,RulZ.ImageGrid.Theme.xaml", "-resource:$d\src\NewUi\NewTheme.xaml,RulZ.ImageGrid.NewTheme.xaml") +
        ('mark.png','mark-light.png','logo.png','logo-light.png','app.ico' | ForEach-Object { "-resource:$d\assets\$_,RulZ.ImageGrid.$_" })
    $src = Get-ChildItem "$d\src" -Filter *.cs -Recurse | ForEach-Object FullName
    New-Item -ItemType Directory -Force "$b\$k" | Out-Null
    & $csc -nologo -target:exe -platform:anycpu -optimize+ -langversion:latest -main:Bench "-out:$b\$k\Bench.exe" $res $refs $src "$root\bench\Bench.cs"
    if ($LASTEXITCODE) { throw 'bench build failed' }
    & $csc -nologo -target:winexe -platform:anycpu -optimize+ -langversion:latest "-out:$b\$k\RulZ Image Grid.exe" "-win32manifest:$d\src\app.manifest" "-win32icon:$d\assets\app.ico" $res $refs $src
    if ($LASTEXITCODE) { throw 'app build failed' }
}
$data = "$b\data"
& "$b\new\Bench.exe" new $data make
$lines = @()
if (Test-Path "$root\bench\probe") { & "$b\new\Bench.exe" new $data probe | ForEach-Object { Write-Host $_ } }

# Start-up: from starting the process to its window being up and idle.
foreach ($look in 'old', 'new') {
    foreach ($k in 'old', 'new') {
        $s = "$b\set-$look-$k\RulZ Image Grid"; New-Item -ItemType Directory -Force $s | Out-Null
        Set-Content "$s\settings.ini" "theme=dark`nui=$look"
    }
    for ($i = 0; $i -lt 23; $i++) {
        foreach ($k in $(if ($i % 2) { 'old', 'new' } else { 'new', 'old' })) {
            $env:RULZ_IMAGEGRID_DATA = "$b\set-$look-$k"
            $w = [Diagnostics.Stopwatch]::StartNew()
            $p = Start-Process "$b\$k\RulZ Image Grid.exe" -PassThru
            [void]$p.WaitForInputIdle(30000)
            while ($p.MainWindowHandle -eq 0 -and $w.ElapsedMilliseconds -lt 30000) { Start-Sleep -Milliseconds 2; $p.Refresh() }
            $ms = $w.Elapsed.TotalMilliseconds
            Start-Sleep -Milliseconds 500; $p.Refresh(); $cpu = $p.TotalProcessorTime.TotalMilliseconds
            [void]$p.CloseMainWindow()
            if (-not $p.WaitForExit(10000)) { $p.Kill(); $p.WaitForExit(); Write-Host 'BENCH had to kill' }
            if ($i -ge 3) { $lines += "BENCH|$k|start-up ($look look): window idle|$($ms.ToString('0.0'))|"; $lines += "BENCH|$k|start-up ($look look): CPU|$($cpu.ToString('0.0'))|" }
        }
    }
    Write-Host "BENCH files: $((Get-ChildItem "$b\set-$look-new" -Recurse -File).Name -join ', ')"
}
Remove-Item Env:RULZ_IMAGEGRID_DATA
foreach ($what in 'io', 'export', 'ui') {
    for ($i = 0; $i -lt 3; $i++) {
        foreach ($k in $(if ($i % 2) { 'old', 'new' } else { 'new', 'old' })) {
            $r = & "$b\$k\Bench.exe" $k $data $what
            if ($LASTEXITCODE) { Write-Host "BENCH $k $what exit $LASTEXITCODE" }
            $lines += $r
        }
    }
}
$rows = $lines | Where-Object { $_ -like 'BENCH|*' } | ForEach-Object { $f = $_.Split('|'); [pscustomobject]@{ side = $f[1]; name = $f[2]; v = [double]$f[3]; note = $f[4] } }
function Med($x) { $s = @($x | Sort-Object); $s[[int][Math]::Floor($s.Count / 2)] }
foreach ($g in $rows | Group-Object name) {
    $o = @($g.Group | Where-Object side -eq old); $n = @($g.Group | Where-Object side -eq new)
    Write-Host ("BENCH {0,-55} old {1,9:0.0} [{2:0.0}-{3:0.0}]  new {4,9:0.0} [{5:0.0}-{6:0.0}]  {7} | {8}" -f $g.Name, (Med $o.v), ($o.v | Measure-Object -Min).Minimum, ($o.v | Measure-Object -Max).Maximum, (Med $n.v), ($n.v | Measure-Object -Min).Minimum, ($n.v | Measure-Object -Max).Maximum, $o[0].note, $n[0].note)
}
git -C $repo worktree remove --force $old 2>&1 | Out-Null
