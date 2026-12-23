# Builds "bin\RulZ Image Tournament.exe" with the C# compiler that ships with Windows (.NET Framework 4.8).
# No SDK or Visual Studio needed. Pass -Test to also build and run the bracket logic tests.
param([switch]$Test)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot # a folder name may have [ ] in it

$fx = "$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319"
$csc = "$fx\csc.exe"
$wpf = "$fx\WPF"
New-Item -ItemType Directory -Force bin | Out-Null

if ($Test) {
    (Get-CimInstance Win32_Processor).Name; (Get-CimInstance Win32_VideoController).Name; (Get-CimInstance Win32_OperatingSystem).Caption
    foreach ($v in 'old', 'new') {
        & $csc /nologo /optimize+ /unsafe /main:Bench2 "/out:bin\B2$v.exe" /win32manifest:app.manifest `
            "/resource:assets\logo.png,RulZ.ImageTournament.logo.png" "/resource:assets\logo-light.png,RulZ.ImageTournament.logo-light.png" `
            "/resource:assets\mark.png,RulZ.ImageTournament.mark.png" "/resource:assets\mark-light.png,RulZ.ImageTournament.mark-light.png" `
            /r:System.dll /r:System.Core.dll /r:System.Drawing.dll /r:System.Windows.Forms.dll `
            "/r:$wpf\PresentationCore.dll" "/r:$wpf\WindowsBase.dll" /r:System.Xaml.dll /recurse:tests\$v\*.cs tests\Bench2.cs
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    $old = & .\bin\B2old.exe hashes tests\fx; $new = & .\bin\B2new.exe hashes tests\fx
    "RESULT fixtures: old $($old.Count), new $($new.Count) files"
    Compare-Object $old $new | ForEach-Object { "RESULT DIFF $($_.SideIndicator) $($_.InputObject)" }
    $old | Where-Object { $_ -notmatch 'x\d+:' } | ForEach-Object { "RESULT error text: $_" }
    $d = Join-Path $env:TEMP 'rulz-b2files'; & .\bin\B2new.exe make $d
    foreach ($f in Get-ChildItem $d\one) { foreach ($k in 1..3) { foreach ($v in 'old', 'new') { "$v " + (& ".\bin\B2$v.exe" load $f.FullName) } } }
    foreach ($s in 'png24mp', 'jpg24mp', 'jpg121mp') { foreach ($k in 1..2) { foreach ($v in 'old', 'new') { "$v " + (& ".\bin\B2$v.exe" app "$d\$s") } } }
    exit 1 # measurement only
    # System.Web.Extensions reads the suite's shared test cases (tests\fixtures\send-to.json in the repository root).
    & $csc /nologo /unsafe /out:bin\TournamentTests.exe /r:System.Core.dll /r:System.Drawing.dll /r:System.Windows.Forms.dll `
        /r:System.Web.Extensions.dll "/r:$wpf\PresentationCore.dll" "/r:$wpf\WindowsBase.dll" /r:System.Xaml.dll `
        src\Tournament.cs src\KeyRouting.cs src\Support.cs src\LoadedImage.cs src\SingleInstance.cs src\SendTo.cs `
        tests\SendToTests.cs tests\TournamentTests.cs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    # The Send to tests must never look at the real send folder: RULZ_SEND_DIR set to a blank means "none". (A truly empty
    # value deletes a variable in .NET, so it is one space.)
    $oldSend = $env:RULZ_SEND_DIR
    $env:RULZ_SEND_DIR = ' '
    try { & .\bin\TournamentTests.exe; $testExit = $LASTEXITCODE } finally { $env:RULZ_SEND_DIR = $oldSend }
    if ($testExit -ne 0) { exit $testExit }
}

& $csc /nologo /target:winexe /platform:anycpu /optimize+ /unsafe `
    "/out:bin\RulZ Image Tournament.exe" `
    /win32icon:assets\app.ico /win32manifest:app.manifest `
    "/resource:assets\logo.png,RulZ.ImageTournament.logo.png" `
    "/resource:assets\logo-light.png,RulZ.ImageTournament.logo-light.png" `
    "/resource:assets\mark.png,RulZ.ImageTournament.mark.png" `
    "/resource:assets\mark-light.png,RulZ.ImageTournament.mark-light.png" `
    /r:System.dll /r:System.Core.dll /r:System.Drawing.dll /r:System.Windows.Forms.dll `
    "/r:$wpf\PresentationCore.dll" "/r:$wpf\WindowsBase.dll" /r:System.Xaml.dll `
    /recurse:src\*.cs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
if ($Test) {
    # Run in its own process, so the check doesn't keep the .exe open in this PowerShell session.
    & .\bin\TournamentTests.exe --exe "bin\RulZ Image Tournament.exe"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    # The window itself, driven on a data folder of its own, and the .bat files.
    & $csc /nologo /unsafe /main:AppTests /out:bin\AppTests.exe /win32manifest:app.manifest `
        "/resource:assets\logo.png,RulZ.ImageTournament.logo.png" `
        "/resource:assets\logo-light.png,RulZ.ImageTournament.logo-light.png" `
        "/resource:assets\mark.png,RulZ.ImageTournament.mark.png" `
        "/resource:assets\mark-light.png,RulZ.ImageTournament.mark-light.png" `
        /r:System.dll /r:System.Core.dll /r:System.Drawing.dll /r:System.Windows.Forms.dll `
        "/r:$wpf\PresentationCore.dll" "/r:$wpf\WindowsBase.dll" /r:System.Xaml.dll `
        /recurse:src\*.cs tests\AppTests.cs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & .\bin\AppTests.exe | Out-Host
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
Write-Host "Built bin\RulZ Image Tournament.exe"
