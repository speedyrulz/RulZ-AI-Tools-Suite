// Ends a process this app started, with everything it started itself.
import { spawn, spawnSync, type ChildProcess } from 'node:child_process'
import { win32 } from 'node:path'

export function system32(env: Record<string, string | undefined> = process.env): string {
  const root = env.SystemRoot ?? env.SYSTEMROOT ?? env.windir
  return win32.join(root && /^[A-Za-z]:\\/.test(root) ? root : 'C:\\Windows', 'System32')
}

export function killTree(child: Pick<ChildProcess, 'pid' | 'kill' | 'exitCode' | 'signalCode'>, sync = false): void {
  // Its number may belong to another program once it has ended.
  if (child.pid === undefined || child.exitCode !== null || child.signalCode !== null) return
  if (process.platform !== 'win32') {
    child.kill('SIGKILL')
    return
  }
  const program = win32.join(system32(), 'taskkill.exe')
  const args = ['/pid', String(child.pid), '/T', '/F']
  if (sync) spawnSync(program, args, { windowsHide: true, stdio: 'ignore', timeout: 10_000 })
  else spawn(program, args, { windowsHide: true, stdio: 'ignore' }).on('error', () => child.kill())
}
