# Builds "RulZ Image Grid.exe" into .\bin using the Roslyn C# compiler that ships with
# Visual Studio / Build Tools, targeting the .NET Framework 4.8 built into Windows 10/11.
# Pass -Test to also build and run the tests in tests\ first.
param([switch]$Test)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot

$csc = $null
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (Test-Path $vswhere) {
    $vs = & $vswhere -latest -products * -property installationPath
    if ($vs) {
        $c = Join-Path $vs 'MSBuild\Current\Bin\Roslyn\csc.exe'
        if (Test-Path $c) { $csc = $c }
    }
}
if (-not $csc) {
    $c = Get-ChildItem "$env:ProgramFiles\Microsoft Visual Studio", "${env:ProgramFiles(x86)}\Microsoft Visual Studio" `
        -Recurse -Filter csc.exe -ErrorAction SilentlyContinue | Where-Object FullName -like '*Roslyn*' | Select-Object -First 1
    if ($c) { $csc = $c.FullName }
}
if (-not $csc) { throw 'Roslyn csc.exe not found. Install Visual Studio or "Build Tools for Visual Studio".' }

$fw  = "$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319"
$wpf = "$fw\WPF"
$out = Join-Path $root 'bin'
New-Item -ItemType Directory -Force $out | Out-Null

$refs = @(
    "$fw\System.dll", "$fw\System.Core.dll", "$fw\System.Xaml.dll",
    "$wpf\WindowsBase.dll", "$wpf\PresentationCore.dll", "$wpf\PresentationFramework.dll"
) | ForEach-Object { "-r:$_" }
# src\OldUi and src\NewUi hold the two looks while the new one is a preview.
$sources = Get-ChildItem (Join-Path $root 'src') -Filter *.cs -Recurse | ForEach-Object { $_.FullName }
$exe = Join-Path $out 'RulZ Image Grid.exe'

$assets = Join-Path $root 'assets'
$resources = @(
    "-resource:$(Join-Path $root 'src\Theme.xaml'),RulZ.ImageGrid.Theme.xaml",
    "-resource:$(Join-Path $root 'src\NewUi\NewTheme.xaml'),RulZ.ImageGrid.NewTheme.xaml",
    "-resource:$assets\mark.png,RulZ.ImageGrid.mark.png",
    "-resource:$assets\mark-light.png,RulZ.ImageGrid.mark-light.png",
    "-resource:$assets\logo.png,RulZ.ImageGrid.logo.png",
    "-resource:$assets\logo-light.png,RulZ.ImageGrid.logo-light.png",
    "-resource:$assets\app.ico,RulZ.ImageGrid.app.ico"
)

if ($Test) {
    # Every file in tests\ is compiled in, with the app's resources, so the window tests can load the theme.
    $testExe = Join-Path $out 'ImageGridTests.exe'
    $testSources = Get-ChildItem (Join-Path $root 'tests') -Filter *.cs | ForEach-Object { $_.FullName }
    & $csc -nologo -target:exe -platform:anycpu -optimize+ -langversion:latest -main:ImageGridTests `
        "-out:$testExe" $resources $refs $sources $testSources
    if ($LASTEXITCODE -ne 0) { throw "Test build failed ($LASTEXITCODE)" }
    & $testExe
    if ($LASTEXITCODE -ne 0) { throw "Tests failed ($LASTEXITCODE)" }
    & (Join-Path $root 'bench\run.ps1') -csc $csc -refs $refs -root $root # TEMPORARY
}

& $csc -nologo -target:winexe -platform:anycpu -optimize+ -langversion:latest `
    "-out:$exe" "-win32manifest:$(Join-Path $root 'src\app.manifest')" "-win32icon:$assets\app.ico" `
    $resources $refs $sources
if ($LASTEXITCODE -ne 0) { throw "Build failed ($LASTEXITCODE)" }
Write-Host "Built $exe"
