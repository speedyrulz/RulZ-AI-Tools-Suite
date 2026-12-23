# One-click launcher: starts llama-server (unless it's already running), waits for the model to load,
# starts the crawler app, and opens it in the browser. Closing this window or pressing Ctrl+C stops
# everything it started. With -Hidden (Start Image Crawler.bat runs it that way under the tray icon, see
# rulz_tray.py) there is no console window: Quit in the tray menu ends this script and everything it started.
#
#   powershell -ExecutionPolicy Bypass -File start_app.ps1
#   powershell -ExecutionPolicy Bypass -File start_app.ps1 -Gpu 1 -NoBrowser
#
# By default the model is loaded once per GPU (ports 8080, 8081, ...) and the app spreads images over them.

param(
    [int]$Port        = 8000,
    [int]$LlamaPort   = 8080,
    [string]$Gpu      = "all",   # "all", or nvidia-smi indexes like "0" or "0,1"; one model per GPU
    [int]$TimeoutSec  = 180,     # how long to wait for the model to load
    [switch]$NoBrowser,
    [switch]$Hidden              # no console window (tray mode): children get no window of their own
)

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot

# RULZ_BACKGROUND (1, true, yes or on): a coding agent is testing the app, so it opens no browser tab, as with -NoBrowser.
function Test-BackgroundMode { return @("1", "true", "yes", "on") -contains "$env:RULZ_BACKGROUND".Trim().ToLowerInvariant() }
if (Test-BackgroundMode) { $NoBrowser = [switch]$true }
$logDir = Join-Path $root "logs"
New-Item -ItemType Directory -Force $logDir | Out-Null

# Windows job object with KILL_ON_JOB_CLOSE: every process assigned to it (and their children) dies
# when this launcher exits, however it exits - Ctrl+C, closing the window, or a crash.
Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class LauncherJob {
    [StructLayout(LayoutKind.Sequential)]
    struct BASIC { public long a, b; public uint LimitFlags; public UIntPtr c, d; public uint e; public UIntPtr f; public uint g, h; }
    [StructLayout(LayoutKind.Sequential)]
    struct IO { public ulong a, b, c, d, e, f; }
    [StructLayout(LayoutKind.Sequential)]
    struct EXT { public BASIC Basic; public IO Io; public UIntPtr p, q, r, s; }
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode)] static extern IntPtr CreateJobObject(IntPtr a, string n);
    [DllImport("kernel32.dll")] static extern bool SetInformationJobObject(IntPtr j, int c, ref EXT i, uint l);
    [DllImport("kernel32.dll")] static extern bool AssignProcessToJobObject(IntPtr j, IntPtr p);
    static IntPtr job = IntPtr.Zero;
    public static void Add(IntPtr process) {
        if (job == IntPtr.Zero) {
            job = CreateJobObject(IntPtr.Zero, null);
            var info = new EXT();
            info.Basic.LimitFlags = 0x2000; // JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            SetInformationJobObject(job, 9, ref info, (uint)Marshal.SizeOf(typeof(EXT)));
        }
        AssignProcessToJobObject(job, process);
    }
}
"@

# Stops a process this launcher started, and its children first: llama-server runs as a child of the
# PowerShell wrapper, and stopping only the wrapper would leave it holding the card's memory.
function Stop-Started([System.Diagnostics.Process]$p) {
    if (-not $p -or $p.HasExited) { return }
    Get-CimInstance Win32_Process -Filter "ParentProcessId=$($p.Id)" -ErrorAction SilentlyContinue |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
}

function Test-Url([string]$url) {
    try { return (Invoke-WebRequest $url -UseBasicParsing -TimeoutSec 2).StatusCode -eq 200 } catch { return $false }
}

function Wait-Url([string]$url, [int]$seconds, [System.Diagnostics.Process]$proc, [string]$what, [string]$log) {
    $deadline = (Get-Date).AddSeconds($seconds)
    while ((Get-Date) -lt $deadline) {
        if (Test-Url $url) { return }
        if ($proc -and $proc.HasExited) {
            Write-Host "`n$what stopped unexpectedly. Last lines of ${log}:" -ForegroundColor Red
            if (Test-Path $log) { Get-Content $log -Tail 15 | ForEach-Object { Write-Host "  $_" } }
            throw "$what failed to start"
        }
        Start-Sleep -Milliseconds 500
        Write-Host "." -NoNewline
    }
    throw "$what did not become ready within $seconds s (see $log)"
}

# "all" = every NVIDIA card with room for the model (~11.5 GB with start_llama_server.ps1's default
# -c 8192 and q8_0 KV cache), else a list like "0" or "0,1". Returns objects with the card's Index and
# its free memory in MiB (FreeMiB; -1 when not known).
function Get-ModelGpus([string]$spec) {
    if ($spec -ne "all") {
        return @($spec -split "," | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne "" } |
            ForEach-Object { [pscustomobject]@{ Index = $_; FreeMiB = -1 } })
    }
    $fallback = @([pscustomobject]@{ Index = "0"; FreeMiB = -1 })
    if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { return $fallback }
    try {
        # In PowerShell 5.1 with ErrorActionPreference Stop, any stderr line from a program throws even
        # with 2>$null, losing the good rows too (e.g. one card nvidia-smi warns about): not here.
        $rows = @(& {
            $ErrorActionPreference = "Continue"
            & nvidia-smi --query-gpu=index,memory.total,memory.free --format=csv,noheader,nounits 2>$null
        })
    } catch {
        $rows = @()
    }
    # Chosen on total memory, not free: a 12 GB card that also drives the display has a little less
    # free and still holds the model. Rows nvidia-smi can't fill in (e.g. "[N/A]") are skipped.
    $gpus = @(foreach ($row in $rows) {
        $cols = @("$row" -split "," | ForEach-Object { $_.Trim() })
        $idx = 0; $total = 0; $free = 0
        if ($cols.Count -lt 2) { continue }
        if (-not [int]::TryParse($cols[0], [ref]$idx)) { continue }
        if (-not [int]::TryParse($cols[1], [ref]$total)) { continue }
        if ($total -lt 12000) { continue }
        if ($cols.Count -lt 3 -or -not [int]::TryParse($cols[2], [ref]$free)) { $free = -1 }
        [pscustomobject]@{ Index = "$idx"; FreeMiB = $free }
    })
    if ($gpus.Count -eq 0) { return $fallback }
    return $gpus
}

# Something already answers on a model server's port. Reuse it only if it is a llama-server (its
# /props names the model file) whose model can read images; anything else would fail every image.
function Assert-ReusableServer([string]$url, [int]$port) {
    $props = $null
    try { $props = Invoke-RestMethod "$url/props" -UseBasicParsing -TimeoutSec 3 } catch { }
    $path = $null
    if ($props -is [System.Management.Automation.PSCustomObject]) { $path = [string]$props.model_path }
    if ([string]::IsNullOrWhiteSpace($path)) {
        throw "Port $port is used by another program. Close it, or start with -LlamaPort <another port>."
    }
    if ($props.modalities -and $props.modalities.vision -eq $false) {
        $file = ($path -split '[\\/]')[-1]
        throw "Port $port runs a llama-server whose model can't read images ($file). Stop it, or start with -LlamaPort <another port>."
    }
}

# When the app already answers on its port: says so, opens it, and the caller has nothing more to do.
function Test-AppRunning([string]$appUrl) {
    if (-not (Test-Url "${appUrl}api/health")) { return $false }
    Write-Host "The app is already running on port $Port."
    if (-not $NoBrowser) { Start-Process $appUrl }
    return $true
}

# Child programs run without a window of their own: in tray mode this script has no console to share, and a
# child that made one would show a console window.
$childWindow = if ($Hidden) { @{ NoNewWindow = $true } } else { @{ WindowStyle = "Hidden" } }

$started = @()
$appUrl = "http://127.0.0.1:$Port/"
try {
    # Before a model is loaded for nothing. (Under the tray icon, the tray has just looked.)
    if (-not $Hidden -and (Test-AppRunning $appUrl)) { return }

    # The app's own environment (made by the RulZ AI Tools Suite launcher) when there is one, else Python on PATH.
    $python = Join-Path $root ".venv\Scripts\python.exe"
    if (-not (Test-Path $python)) {
        if (-not (Get-Command python -ErrorAction SilentlyContinue)) { throw "Python is not on PATH." }
        $python = "python"
    }

    # ---- 1. model servers: one per GPU, on consecutive ports ---------------------------------
    $gpus = @(Get-ModelGpus $Gpu)  # @(): one card comes back as a single object, not an array
    $servers = @()
    for ($k = 0; $k -lt $gpus.Count; $k++) {
        $g = $gpus[$k].Index
        $gpuPort = $LlamaPort + $k
        $url = "http://127.0.0.1:$gpuPort"
        $log = Join-Path $logDir "llama-server-gpu$g.log"
        if (Test-Url "$url/health") {
            Assert-ReusableServer $url $gpuPort
            Write-Host "Model server already running on port $gpuPort - reusing it."
            $servers += [pscustomobject]@{ Gpu = $g; Url = $url; Proc = $null; Log = $log }
            continue
        }
        # Only for cards it starts a model on: a reused server's own model would count as "another program".
        $free = $gpus[$k].FreeMiB
        if ($free -ge 0 -and $free -lt 11500) {
            Write-Host "GPU $g has only $free MiB free: another program is using it; the model may fail to load there or run slowly." -ForegroundColor Yellow
        }
        Write-Host "Starting the model on GPU $g (port $gpuPort, log: $log)"
        $proc = Start-Process powershell -PassThru @childWindow `
            -RedirectStandardOutput $log -RedirectStandardError "$log.err" `
            -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                            "`"$root\image_detection\scripts\start_llama_server.ps1`"", "-Gpu", $g, "-Port", $gpuPort)
        [LauncherJob]::Add($proc.Handle)
        $started += $proc
        $servers += [pscustomobject]@{ Gpu = $g; Url = $url; Proc = $proc; Log = $log }
    }
    Write-Host "Waiting for the model to load" -NoNewline
    $ready = @()
    foreach ($s in $servers) {
        try {
            Wait-Url "$($s.Url)/health" $TimeoutSec $s.Proc "The model server on GPU $($s.Gpu)" "$($s.Log).err"
            $ready += $s
        } catch {
            if ($servers.Count -eq 1) { throw }
            # e.g. the card is busy with another program: carry on with the others
            Write-Host "`nGPU $($s.Gpu) is not available ($($_.Exception.Message)); continuing without it." -ForegroundColor Yellow
            Stop-Started $s.Proc
        }
    }
    if ($ready.Count -eq 0) { throw "No model server could be started." }
    Write-Host " ready on GPU $(($ready | ForEach-Object { $_.Gpu }) -join ' and ')."

    # ---- 2. crawler app --------------------------------------------------------------------
    if (Test-AppRunning $appUrl) { return }  # started by someone else while the model loaded
    $appLog = Join-Path $logDir "crawler-app.log"
    Write-Host "Starting the app (log: $appLog)" -NoNewline
    $env:LLAMA_URLS = ($ready | ForEach-Object { $_.Url }) -join ","
    $app = Start-Process $python -PassThru @childWindow -WorkingDirectory $root `
        -RedirectStandardOutput "$appLog.out" -RedirectStandardError $appLog `
        -ArgumentList @("-m", "crawler_app", "--port", $Port)
    [LauncherJob]::Add($app.Handle)
    $started += $app
    Wait-Url "${appUrl}api/health" 60 $app "The app" $appLog
    Write-Host " ready."

    if (-not $NoBrowser) { Start-Process $appUrl }
    Write-Host ""
    Write-Host "RulZ Image Crawler is running at $appUrl" -ForegroundColor Green
    Write-Host "Matched images are saved under $root\output"
    if ($Hidden) { Write-Host "Quit it from its tray icon (right-click) to stop everything." }
    else { Write-Host "Close this window or press Ctrl+C to stop everything." }
    Wait-Process -Id $app.Id
    # An error exit code (1, from this throw) makes the tray show its error box and the .bat keep its window open.
    if ($null -ne $app.ExitCode -and $app.ExitCode -ne 0) {
        throw "The app stopped with an error (exit code $($app.ExitCode)). See $appLog"
    }
    Write-Host "The app stopped. See $appLog"
}
finally {
    # Normal exit / Ctrl+C. (If the window is closed instead, the job object does the same.)
    foreach ($p in $started) { Stop-Started $p }
}
