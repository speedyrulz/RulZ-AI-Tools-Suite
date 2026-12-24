# Builds dist\RulZ Image Organizer\RulZ Image Organizer.exe
# Usage:  powershell -ExecutionPolicy Bypass -File .\build.ps1 [-Test]
# -Test runs the test suite first. It is also on in GitHub Actions, where a failure stops the release, unless the workflow
# says this code already passed (TESTED_BEFORE, see .github/scripts/tested_before.py).
param([switch]$Test)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Test-Path .venv)) {
    python -m venv .venv
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
}
.\.venv\Scripts\python.exe -m pip install --quiet -r requirements.txt pyinstaller
if ($LASTEXITCODE) { exit $LASTEXITCODE }

$models = "models"
New-Item -ItemType Directory -Force $models | Out-Null
$base = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models"
if (-not (Test-Path "$models\face_detection_yunet_2023mar.onnx")) {
    Invoke-WebRequest "$base/face_detection_yunet/face_detection_yunet_2023mar.onnx" -OutFile "$models\face_detection_yunet_2023mar.onnx"
}
if (-not (Test-Path "$models\face_recognition_sface_2021dec.onnx")) {
    Invoke-WebRequest "$base/face_recognition_sface/face_recognition_sface_2021dec.onnx" -OutFile "$models\face_recognition_sface_2021dec.onnx"
}

foreach ($m in @("person_detection_mediapipe", "pose_estimation_mediapipe")) {
    if (-not (Test-Path "$models\${m}_2023mar.onnx")) {
        Invoke-WebRequest "$base/$m/${m}_2023mar.onnx" -OutFile "$models\${m}_2023mar.onnx"
    }
}
if (-not (Test-Path "$models\emotion-ferplus-8.onnx")) {
    Invoke-WebRequest "https://media.githubusercontent.com/media/onnx/models/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx" -OutFile "$models\emotion-ferplus-8.onnx"
}

if ($Test -or ($env:GITHUB_ACTIONS -eq "true" -and $env:TESTED_BEFORE -ne "true")) {
    .\.venv\Scripts\python.exe -m pip install --quiet pytest
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    .\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
}

.\.venv\Scripts\python.exe -m PyInstaller --noconfirm --clean RulZImageOrganizer.spec
if ($LASTEXITCODE) { exit $LASTEXITCODE }
Write-Host "`nBuilt: $PSScriptRoot\dist\RulZ Image Organizer\RulZ Image Organizer.exe"
