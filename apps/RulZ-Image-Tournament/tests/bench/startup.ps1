# Time from starting each .exe until its window answers, the runs of the two taking turns. startup.ps1 a.exe b.exe ...
param([string[]]$Exe, [int]$Runs = 15, [string]$Images = '')
Add-Type @'
using System; using System.Diagnostics; using System.Runtime.InteropServices; using System.Threading;
public static class W {
  [DllImport("user32.dll")] static extern IntPtr SendMessageTimeout(IntPtr h, uint m, IntPtr w, IntPtr l, uint f, uint t, out IntPtr r);
  [DllImport("user32.dll")] static extern bool IsWindowVisible(IntPtr h);
  public static double[] Time(string exe, string args) {
    var c = Stopwatch.StartNew(); var p = Process.Start(new ProcessStartInfo(exe, args) { UseShellExecute = false });
    double shown = 0; IntPtr r;
    while (c.ElapsedMilliseconds < 30000) { p.Refresh(); if (p.MainWindowHandle != IntPtr.Zero && IsWindowVisible(p.MainWindowHandle)) { SendMessageTimeout(p.MainWindowHandle, 0, IntPtr.Zero, IntPtr.Zero, 0, 20000, out r); shown = c.Elapsed.TotalMilliseconds; break; } Thread.Sleep(1); }
    double titled = 0;
    if (args != "") while (c.ElapsedMilliseconds < 30000) { p.Refresh(); if (p.MainWindowTitle.Contains("Round")) { titled = c.Elapsed.TotalMilliseconds; break; } Thread.Sleep(1); }
    p.WaitForInputIdle(10000); Thread.Sleep(300);
    double cpu = p.TotalProcessorTime.TotalMilliseconds;
    p.CloseMainWindow(); if (!p.WaitForExit(10000)) p.Kill(); return new[] { shown, titled, cpu };
  }
}
'@
foreach ($ui in 'old', 'new') {
  $all = @{}; foreach ($e in $Exe) { $all[$e] = @() }
  for ($i = 0; $i -lt $Runs + 1; $i++) { foreach ($e in $Exe) {
    $data = Join-Path $env:TEMP ("rulz-start-" + [IO.Path]::GetFileNameWithoutExtension($e)); $env:RULZ_TOURNAMENT_DATA = $data
    New-Item -ItemType Directory -Force "$data\RulZ Image Tournament" | Out-Null
    Remove-Item "$data\RulZ Image Tournament\tournament.txt" -ErrorAction SilentlyContinue
    Set-Content "$data\RulZ Image Tournament\settings.ini" "theme=dark", "ui=$ui"
    $t = [W]::Time($e, $(if ($Images) { "`"$Images`"" } else { '' })); if ($i -gt 0) { $all[$e] += , $t } } }
  foreach ($e in $Exe) {
    $m = 0..2 | ForEach-Object { $k = $_; $s = @($all[$e] | ForEach-Object { $_[$k] } | Sort-Object); $s[[int][Math]::Floor($s.Count / 2)] }
    '{0,-10} {1,-14} window {2:0} ms, first pair named {3:0} ms, processor time {4:0} ms (median of {5})' -f "ui=$ui", [IO.Path]::GetFileNameWithoutExtension($e), $m[0], $m[1], $m[2], $Runs
  }
}
