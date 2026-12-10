# Build the portable folder dist\RulZ Pose and Body Match\ with PyInstaller.
#
#   .\build.ps1          build the folder
#   .\build.ps1 -Test    run the full test suite first and stop if it fails
#
# Installs nothing: it uses .venv and the packages already installed. The folder models\ inside
# the destination is never deleted or changed by a rebuild.
param(
    [switch]$Test
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

$appName = 'RulZ Pose and Body Match'
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    throw "The project environment is missing: $python"
}

# PyInstaller must already be installed; this script never installs anything.
$ErrorActionPreference = 'Continue'
& $python -c "import PyInstaller"
$importExit = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
$LASTEXITCODE = $importExit
if ($LASTEXITCODE -ne 0) {
    throw 'PyInstaller cannot be imported by .venv. Install it yourself (this script installs nothing), then run build.ps1 again.'
}

$started = Get-Date

# The tests and the self-check run with every GPU hidden. The variable is put back afterwards, even
# on failure, so the PowerShell window that ran this script can still use its cards.
$cudaWasSet = Test-Path -LiteralPath 'Env:CUDA_VISIBLE_DEVICES'
$cudaBefore = $env:CUDA_VISIBLE_DEVICES
function Restore-CudaVisibleDevices {
    if ($cudaWasSet) { $env:CUDA_VISIBLE_DEVICES = $cudaBefore }
    else { Remove-Item -LiteralPath 'Env:CUDA_VISIBLE_DEVICES' -ErrorAction SilentlyContinue }
}

if ($Test) {
    Write-Host 'Running the full test suite...'
    $env:CUDA_VISIBLE_DEVICES = '-1'
    try {
        $ErrorActionPreference = 'Continue'
        & $python -m pytest -q -p no:cacheprovider
        $testExit = $LASTEXITCODE
        $ErrorActionPreference = 'Stop'
    }
    finally {
        Restore-CudaVisibleDevices
    }
    $LASTEXITCODE = $testExit
    if ($LASTEXITCODE -ne 0) { throw 'Tests failed; nothing was built.' }
}

$stageRoot = Join-Path $PSScriptRoot 'build\stage'
$workPath = Join-Path $PSScriptRoot 'build\work'
$stage = Join-Path $stageRoot $appName
$dest = Join-Path $PSScriptRoot "dist\$appName"
$models = Join-Path $dest 'models'

foreach ($folder in @($stageRoot, $workPath)) {
    if (Test-Path -LiteralPath $folder) { Remove-Item -LiteralPath $folder -Recurse -Force }
}

Write-Host 'Running PyInstaller (this takes several minutes)...'
# PyInstaller writes its log to stderr; Windows PowerShell 5.1 would turn that into an error
# when the output is redirected, so the exit code decides, not the stderr text.
$ErrorActionPreference = 'Continue'
& $python -m PyInstaller --noconfirm --distpath $stageRoot --workpath $workPath (Join-Path $PSScriptRoot 'packaging\posematch.spec')
$pyInstallerExit = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
$LASTEXITCODE = $pyInstallerExit
if ($LASTEXITCODE -ne 0) { throw 'Packaging failed.' }
if (-not (Test-Path -LiteralPath (Join-Path $stage "$appName.exe"))) {
    throw "PyInstaller did not produce $appName.exe in $stage"
}

# Replace everything in dist\ except its models\ folder, which is never deleted or changed:
# remove the old top-level items other than models, then copy the staged folder over.
New-Item -ItemType Directory -Force -Path $dest | Out-Null
New-Item -ItemType Directory -Force -Path $models | Out-Null
Get-ChildItem -LiteralPath $dest -Force | Where-Object { $_.Name -ne 'models' } |
    ForEach-Object { Remove-Item -LiteralPath $_.FullName -Recurse -Force }
$stageModels = Join-Path $stage 'models'
& robocopy $stage $dest /E /XD $stageModels /NFL /NDL /NJH /NJS /NP /R:2 /W:2
if ($LASTEXITCODE -ge 8) { throw "Copying into dist failed (robocopy exit code $LASTEXITCODE)." }
New-Item -ItemType Directory -Force -Path $models | Out-Null

# The built folder must start its worker and load its libraries, with every GPU hidden.
Write-Host 'Running the self-check...'
$env:CUDA_VISIBLE_DEVICES = '-1'
try {
    $ErrorActionPreference = 'Continue'
    & (Join-Path $dest 'posematch.exe') self-check
    $selfCheckExit = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
}
finally {
    Restore-CudaVisibleDevices
}
$LASTEXITCODE = $selfCheckExit
if ($LASTEXITCODE -ne 0) { throw "The self-check failed (exit code $LASTEXITCODE)." }

$bytes = (Get-ChildItem -LiteralPath $dest -Recurse -Force -File -ErrorAction SilentlyContinue |
    Where-Object { $_.FullName -notlike "$models*" } | Measure-Object -Property Length -Sum).Sum
$elapsed = (Get-Date) - $started
Write-Host ''
Write-Host "Built: $dest"
Write-Host ('Size (without models): {0:N2} GB' -f ($bytes / 1GB))
Write-Host ('Time: {0:N1} minutes' -f $elapsed.TotalMinutes)
Write-Host 'Next step: run "Setup models.cmd" in that folder once, to download the model files.'
