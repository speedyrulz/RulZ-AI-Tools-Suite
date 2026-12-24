// Temporary: what a PowerShell that another program kills looks like. Not part of the change.
import { spawnSync, execFile } from 'node:child_process'
import { it } from 'vitest'
it('killed', async () => {
  const text = await new Promise((r) => {
    const c = execFile('powershell.exe', ['-NoProfile', '-Command', 'Start-Sleep 60'], (e, o, s) => r(JSON.stringify({ code: e?.code, signal: e?.signal, killed: e?.killed, o, s })))
    setTimeout(() => spawnSync(process.execPath, ['-e', `process.kill(${c.pid})`]), 2000)
  })
  console.log('KILLED', text)
}, 60_000)
