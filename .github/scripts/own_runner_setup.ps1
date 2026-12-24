# Sets up a test job on one of the owner's own runners (an everyday PC), in place of actions/setup-python: that action
# runs Python's Windows installer, which also removes the registry entries of a Python of the same version that is
# already on the PC. This keeps mistakes apart, it is no security barrier: the job still has the rights of the runner's
# Windows account. Nothing here touches the PC's own Python, packages, settings or registry:
# - Python 3.12 is uv's standalone build, kept in the runner's tool folder (downloaded once per runner);
# - the packages go into a virtual environment in the runner's temp folder, which the runner empties for every job;
# - the tests get an empty home, app data and temp folder there too, so they do not find the real ones.
$ErrorActionPreference = 'Stop'
$version = '0.14.0'
# uv's own wheel on PyPI (a zip); the hash is the one PyPI lists for it.
$url = 'https://files.pythonhosted.org/packages/bf/58/06a44d31faa6c149eb8ff52b5f8788a1a7ab49a99600d648c49c96d0f53d/uv-0.14.0-py3-none-win_amd64.whl'
$sha256 = 'bf2aa77b0798ddc74520593c4a89f37deca603761eec08a792587a934f42ecb3'

$tools = Join-Path $env:RUNNER_TOOL_CACHE 'rulz-own-runner'
$uv = Join-Path $tools "uv-$version/uv-$version.data/scripts/uv.exe"
if (-not (Test-Path $uv)) {
  $zip = Join-Path $env:RUNNER_TEMP 'uv.zip'
  Invoke-WebRequest $url -OutFile $zip -MaximumRetryCount 3 -RetryIntervalSec 10
  $sum = (Get-FileHash -Algorithm SHA256 $zip).Hash.ToLower()
  if ($sum -ne $sha256) { throw "uv's SHA-256 is $sum, expected $sha256" }
  Expand-Archive $zip (Join-Path $tools "uv-$version") -Force
}

$env:UV_PYTHON_INSTALL_DIR = Join-Path $tools 'python'
$env:UV_CACHE_DIR = Join-Path $tools 'uv-cache'
$env:UV_NO_CONFIG = '1'
& $uv python install 3.12 --no-registry --no-bin
if ($LASTEXITCODE) { exit $LASTEXITCODE }
$venv = Join-Path $env:RUNNER_TEMP 'venv'
& $uv venv --managed-python --python 3.12 --seed --clear $venv
if ($LASTEXITCODE) { exit $LASTEXITCODE }
Join-Path $venv 'Scripts' >> $env:GITHUB_PATH

$own = Join-Path $env:RUNNER_TEMP 'home'
$roaming = Join-Path $own 'AppData/Roaming'
$local = Join-Path $own 'AppData/Local'
$temp = Join-Path $local 'Temp'
New-Item -ItemType Directory -Force $roaming, $temp | Out-Null
@(
  "VIRTUAL_ENV=$venv"
  "HOME=$own"
  "USERPROFILE=$own"
  "APPDATA=$roaming"
  "LOCALAPPDATA=$local"
  "TEMP=$temp"
  "TMP=$temp"
  "HF_HOME=$(Join-Path $own 'hf')"
  "HF_TOKEN_PATH=$(Join-Path $own 'hf/token')"
  'HF_TOKEN='
  'HUGGING_FACE_HUB_TOKEN='
  'PYTHONPATH='
  'PYTHONHOME='
  'PYTHONNOUSERSITE=1'
  'PIP_CONFIG_FILE=nul'
  "PIP_CACHE_DIR=$(Join-Path $tools 'pip-cache')"
) >> $env:GITHUB_ENV
