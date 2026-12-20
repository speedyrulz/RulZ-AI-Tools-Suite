// Asks a llama-server on this PC to shut down normally, so it can write its prompt cache to disk (promptCache.ts). On
// Windows that takes a Ctrl+Break in the server's own hidden console. A process has only one console, and the app must not
// give up its own or receive the event itself, so a hidden PowerShell does it.
import { spawn, type ChildProcess } from 'node:child_process'
import { join } from 'node:path'
import { killTree } from './process'

/** Windows PowerShell compiles a few lines of C# first: 3 to 5 s were seen on a busy PC. */
export const BREAK_HELPER_TIMEOUT_MS = 10_000

/** Exit code 0: the event was sent. 2: the pid is not a llama-server. 10000+ and 20000+: Windows error numbers. */
export function breakScript(pid: number): string {
  return `$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class CtrlBreak {
  public delegate bool Handler(uint t);
  [DllImport("kernel32.dll", SetLastError=true)] static extern bool FreeConsole();
  [DllImport("kernel32.dll", SetLastError=true)] static extern bool AttachConsole(uint pid);
  [DllImport("kernel32.dll", SetLastError=true)] static extern bool SetConsoleCtrlHandler(Handler h, bool add);
  [DllImport("kernel32.dll", SetLastError=true)] static extern bool GenerateConsoleCtrlEvent(uint e, uint group);
  static Handler keep = t => true;
  public static int Send(int pid) {
    try {
      string name = System.Diagnostics.Process.GetProcessById(pid).ProcessName;
      if (!string.Equals(name, "llama-server", StringComparison.OrdinalIgnoreCase)) return 2;
    } catch (Exception) { return 2; }
    FreeConsole();
    if (!AttachConsole((uint)pid)) return 10000 + Marshal.GetLastWin32Error();
    if (!SetConsoleCtrlHandler(keep, true)) return 3;
    if (!GenerateConsoleCtrlEvent(1, 0)) return 20000 + Marshal.GetLastWin32Error();
    System.Threading.Thread.Sleep(100);
    FreeConsole();
    return 0;
  }
}
'@
exit [CtrlBreak]::Send(${Math.trunc(pid)})
`
}

export interface BreakOptions {
  timeoutMs?: number
  /** Starts the helper; injectable for tests. */
  spawnHelper?: (exe: string, args: string[]) => ChildProcess
  /** Ends a helper that took too long; injectable for tests. */
  killHelper?: (proc: ChildProcess) => void
}

/**
 * Sends one Ctrl+Break to the llama-server with this pid. True once it was sent; false when it could not be sent or the
 * helper took too long (it is ended then). Never rejects. Call it once per server: a second break ends llama-server at once.
 */
export function sendCtrlBreak(pid: number, opts: BreakOptions = {}): Promise<boolean> {
  // By full path, so nothing else on PATH can take its place.
  const exe = join(process.env.SystemRoot ?? 'C:\\Windows', 'System32', 'WindowsPowerShell', 'v1.0', 'powershell.exe')
  const args = ['-NoProfile', '-NonInteractive', '-EncodedCommand', Buffer.from(breakScript(pid), 'utf16le').toString('base64')]
  return new Promise((resolve) => {
    let settled = false
    let timer: ReturnType<typeof setTimeout> | undefined
    const finish = (ok: boolean): void => {
      if (settled) return
      settled = true
      clearTimeout(timer)
      resolve(ok)
    }
    try {
      const proc = (opts.spawnHelper ?? ((e, a) => spawn(e, a, { windowsHide: true, stdio: 'ignore' })))(exe, args)
      timer = setTimeout(() => {
        ;(opts.killHelper ?? ((p) => killTree(p.pid)))(proc)
        finish(false)
      }, opts.timeoutMs ?? BREAK_HELPER_TIMEOUT_MS)
      proc.on('error', () => finish(false))
      proc.on('exit', (code) => finish(code === 0))
    } catch {
      finish(false)
    }
  })
}
