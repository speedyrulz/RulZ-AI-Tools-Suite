# Builds RulZ Image Tournament into a folder outside the repo, for the screenshots. The app keeps settings.ini
# and tournament.txt (the resumable tournament) in %APPDATA%\RulZ Image Tournament and rewrites both on exit;
# since 1.2.0 it reads them from <RULZ_TOURNAMENT_DATA>\RulZ Image Tournament instead when that variable is set, so
# capture_image_tournament.py points it at a workspace folder. The repo is only read: the compiler runs in the app's
# folder with the same options as its build.ps1, but writes the .exe to -Out, so no bin\ folder appears in the repo.
# tests\image-tournament-screenshots.test.ts compares the options with build.ps1's and, on Windows, runs this script.
param(
    [string]$Repo = "",  # default: apps\RulZ-Image-Tournament in this repository
    [Parameter(Mandatory)] [string]$Out
)
$ErrorActionPreference = 'Stop'
if (-not $Repo) { $Repo = Join-Path $PSScriptRoot "..\..\apps\RulZ-Image-Tournament" }
$Repo = (Resolve-Path -LiteralPath $Repo).ProviderPath.TrimEnd('\')
if (-not (Select-String -Quiet -SimpleMatch "RULZ_TOURNAMENT_DATA" -LiteralPath "$Repo\src\Support.cs")) {
    throw "Support.cs doesn't read RULZ_TOURNAMENT_DATA: the capture would use the real %APPDATA% folder"
}
# A full path, because the compiler runs in another folder than the caller's.
$Out = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Out).TrimEnd('\')
$suite = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..\..")).ProviderPath.TrimEnd('\')
foreach ($folder in $suite, $Repo) {
    if ("$Out\".StartsWith("$folder\", [StringComparison]::OrdinalIgnoreCase)) {
        throw "-Out must be outside the repository: $Out"
    }
}
New-Item -ItemType Directory -Force "$Out\" | Out-Null

$fx = "$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319"
$csc = "$fx\csc.exe"
$wpf = "$fx\WPF"
Push-Location -LiteralPath $Repo
try {
    & $csc /nologo /target:winexe /platform:anycpu /optimize+ /unsafe `
        "/out:$Out\RulZ Image Tournament.exe" `
        /win32icon:assets\app.ico /win32manifest:app.manifest `
        "/resource:assets\logo.png,RulZ.ImageTournament.logo.png" `
        "/resource:assets\logo-light.png,RulZ.ImageTournament.logo-light.png" `
        "/resource:assets\mark.png,RulZ.ImageTournament.mark.png" `
        "/resource:assets\mark-light.png,RulZ.ImageTournament.mark-light.png" `
        /r:System.dll /r:System.Core.dll /r:System.Drawing.dll /r:System.Windows.Forms.dll `
        "/r:$wpf\PresentationCore.dll" "/r:$wpf\WindowsBase.dll" /r:System.Xaml.dll `
        /recurse:src\*.cs
    if ($LASTEXITCODE -ne 0) { throw "csc failed" }
} finally { Pop-Location }
Write-Host "Built $Out\RulZ Image Tournament.exe"
