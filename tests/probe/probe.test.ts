// Temporary: measures on GitHub's Windows runners what CI's two flaky tests ran into. Not part of the change.
import { spawn, execFile } from 'node:child_process'
import { cpus } from 'node:os'
import { afterAll, beforeAll, expect, it } from 'vitest'
import { actOnProcesses, powershell } from '../../src/main/process'
import { listAll } from '../../src/runner/processes'

const kids: ReturnType<typeof spawn>[] = []
const node = (code: string): ReturnType<typeof spawn> => {
  const c = spawn(process.execPath, ['-e', code], { stdio: 'ignore', windowsHide: true, detached: true })
  kids.push(c)
  return c
}
const alive = (pid: number): boolean => { try { process.kill(pid, 0); return true } catch { return false } }
const sleep = (ms: number): Promise<void> => new Promise((r) => setTimeout(r, ms))
const count = new Map<string, number>()
const add = (k: string): void => void count.set(k, (count.get(k) ?? 0) + 1)
beforeAll(() => { for (let i = 0; i < cpus().length + 2; i++) node('for(;;);') })
afterAll(() => { for (const c of kids) if (c.exitCode === null) c.kill(); console.log('RESULT', JSON.stringify(Object.fromEntries([...count].sort()), null, 1)) })

const until = Date.now() + 200_000
it.concurrent('listing against the end of programs', async () => {
  while (Date.now() < until) {
    const some = Array.from({ length: 6 }, () => node('setTimeout(()=>0,120000)'))
    await sleep(300)
    const all = await listAll([])
    if (!all) { add('A list null'); continue }
    const mine = all.filter((p) => some.some((c) => c.pid === p.pid))
    if (mine.some((p) => !p.created || !p.path)) add('A live but blank')
    const said = await actOnProcesses(mine.map((p) => ({ pid: p.pid, path: p.path, created: p.created, mode: 'kill' as const })), (l) => console.log('ACT FAILED', l))
    for (const o of said ?? []) add(`A act ${o.status}`)
    for (let look = 0; look < 3; look++) {
      const before = some.map((c) => alive(c.pid!))
      const rows = await listAll([])
      const after = some.map((c) => alive(c.pid!))
      some.forEach((c, i) => {
        const r = rows?.find((p) => p.pid === c.pid)
        add(`A look${look} alive ${before[i]}>${after[i]} ${!rows ? 'nolist' : !r ? 'absent' : `listed${r.created ? '' : ' blank-time'}${r.path ? '' : ' blank-file'}`}`)
      })
    }
    for (const c of some) if (alive(c.pid!)) c.kill()
  }
}, 300_000)

it.concurrent('the states of an ending program, seen closely', async () => {
  const script = "$ErrorActionPreference='Stop'; for ($n=0; $n -lt 12; $n++) { $ps = @(1..4 | % { Start-Process -FilePath $env:PROBE_NODE -ArgumentList '-e','setTimeout(()=>0,60000)' -WindowStyle Hidden -PassThru }); Start-Sleep -Milliseconds 400; " +
    "$q = 'SELECT ProcessId,ExecutablePath,CreationDate FROM Win32_Process WHERE ' + (($ps | % { 'ProcessId=' + $_.Id }) -join ' OR '); $ps | % { $_.Kill() }; $sw=[Diagnostics.Stopwatch]::StartNew(); " +
    "for ($k=0; $k -lt 25; $k++) { $b = @($ps | % { $_.WaitForExit(0) }); $rows = @(Get-CimInstance -Query $q); $a = @($ps | % { $_.WaitForExit(0) }); $j=0; foreach ($p in $ps) { $r = $rows | ? { $_.ProcessId -eq $p.Id }; " +
    "$s = if (-not $r) { 'absent' } else { 'listed' + $(if (-not $r.CreationDate) {' blank-time'}) + $(if (-not $r.ExecutablePath) {' blank-file'}) }; 'B ended ' + $b[$j] + '>' + $a[$j] + ' ' + $s; $j++ } } }"
  while (Date.now() < until) {
    const out = await powershell(script, 120_000, { PROBE_NODE: process.execPath }, (w) => console.log('B FAILED', w))
    for (const l of out?.split(/\r?\n/) ?? []) add(l)
  }
}, 400_000)

it.concurrent('runs of PowerShell that fail', async () => {
  const one = async (): Promise<void> => {
    while (Date.now() < until) {
      const r = await actOnProcesses([{ pid: process.pid, path: process.execPath, created: '', mode: 'kill' }], (l) => console.log('C FAILED', new Date().toISOString(), l))
      add(`C ${r ? r[0].status : 'null'}`)
    }
  }
  await Promise.all([one(), one(), one()])
  expect(count.size).toBeGreaterThan(0)
}, 400_000)
void execFile
