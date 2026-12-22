// Regression tests for running commands and "Run my app" (audit of 22 December 2026).
import { spawnSync } from 'node:child_process'
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, describe, expect, it } from 'vitest'
import { BackgroundCommands, cleanOutput, headTail, powershellArgs, runCommand } from '../src/main/agent/commands'
import { AppRunner, detectRunCommand } from '../src/main/project/runApp'

const cwd = mkdtempSync(join(tmpdir(), 'rulz-audit-cmd-'))
// Killed processes can hold the folder for a moment.
afterAll(() => rmSync(cwd, { recursive: true, force: true, maxRetries: 10, retryDelay: 300 }))

const T = 60_000
const hasShell = process.platform === 'win32' || spawnSync('pwsh', ['-NoProfile', '-Command', '1'], { stdio: 'ignore' }).status === 0
const sleep = (ms: number): Promise<void> => new Promise((r) => setTimeout(r, ms))
async function until(done: () => boolean, ms = 30_000): Promise<void> {
  for (const end = Date.now() + ms; !done() && Date.now() < end; ) await sleep(100)
}

describe('command output', () => {
  it('keeps lines that end in two carriage returns', () => {
    expect(cleanOutput('hello\r\r\nworld\r\r\n')).toBe('hello\nworld\n')
    expect(cleanOutput('10%\r100%\r\r\ndone')).toBe('100%\ndone')
  })

  it('keeps the text between terminal links', () => {
    const link = (url: string, text: string): string => `\x1b]8;;${url}\x1b\\${text}\x1b]8;;\x1b\\`
    expect(cleanOutput(`${link('http://a', 'one')}\nERROR: broken\n${link('http://b', 'two')}`)).toBe('one\nERROR: broken\ntwo')
    expect(cleanOutput('\x1b]0;title\x07text')).toBe('text')
  })

  it('never cuts an emoji in half', () => {
    for (const pad of ['', 'x']) {
      const text = pad + '😀'.repeat(600)
      for (const max of [100, 101, 102, 103]) {
        const out = headTail(text, max)
        expect(Buffer.from(out, 'utf8').toString('utf8')).toBe(out)
        const omitted = Number(/([\d,]+) characters omitted/.exec(out)![1].replace(',', ''))
        expect(out.replace(/\n\[….*…\]\n/, '').length + omitted).toBe(text.length)
      }
    }
    expect(headTail('abcdefghij', 5)).toBe('ab\n[… 5 characters omitted …]\nhij')
  })
})

describe('PowerShell settings', () => {
  it('asks for errors as text, and pipes text without a byte-order mark', () => {
    const args = powershellArgs('x')
    // Windows PowerShell 5.1 writes errors as XML when it is given -EncodedCommand, also with -OutputFormat Text.
    expect(args.join(' ')).not.toMatch(/-enc/i)
    const text = /FromBase64String\('([^']+)'\)/.exec(args[args.length - 1])?.[1] ?? ''
    expect(Buffer.from(text, 'base64').toString('utf16le')).toContain('$OutputEncoding = New-Object System.Text.UTF8Encoding $false')
  })
})

describe.runIf(hasShell)('with a real PowerShell', { timeout: T }, () => {
  it('reports errors as plain text', async () => {
    const r = await runCommand('Get-Item nope-not-here', { cwd, timeoutMs: T })
    expect(r.exitCode).toBe(1)
    expect(r.output).toContain('nope-not-here')
    expect(r.output).not.toMatch(/CLIXML|<Objs|_x001B_|_x000A_/)
  })

  it.each([
    ['exit 3', 3, ''],
    ['node -e "process.exit(4)"', 4, ''],
    ["Write-Output 'é \"x\" $5'; Get-Item nope-not-here; Write-Output fine", 0, 'é "x" $5'],
    ['throw "went wrong"', 1, 'went wrong'],
    ['if ($true) {', 1, "'}'"]
  ])('keeps the exit code and the text of %s', async (command, code, text) => {
    const r = await runCommand(command, { cwd, timeoutMs: T })
    expect(r.exitCode, r.output).toBe(code)
    expect(r.output).toContain(text)
  })

  it('pipes text to a program as it is', async () => {
    writeFileSync(join(cwd, 'read.cjs'), "let all = ''; process.stdin.on('data', (d) => (all += d.toString('hex'))).on('end', () => console.log('hex ' + all))")
    const r = await runCommand('"5" | node read.cjs', { cwd, timeoutMs: T })
    expect(r.output).toMatch(/hex 35(0d)?0a/)
  })

  // PowerShell doesn't wait for a program started like this, or for one with a window.
  it.runIf(process.platform === 'win32')('an app PowerShell does not wait for counts as running, and Stop ends it', async () => {
    writeFileSync(join(cwd, 'own.cjs'), "require('fs').writeFileSync('own.pid', String(process.pid)); setTimeout(() => {}, 60000)")
    const alive = (pid: number): boolean => {
      try {
        process.kill(pid, 0)
        return true
      } catch {
        return false
      }
    }
    const run = new AppRunner(cwd, () => undefined, async () => undefined)
    await run.start('Start-Process -WindowStyle Hidden node -ArgumentList own.cjs', true)
    await expect.poll(() => existsSync(join(cwd, 'own.pid')) && readFileSync(join(cwd, 'own.pid'), 'utf8').length > 0, { timeout: 30_000 }).toBe(true)
    const pid = Number(readFileSync(join(cwd, 'own.pid'), 'utf8'))
    await new Promise((r) => setTimeout(r, 3000))
    expect(run.get().running).toBe(true)
    await run.stop()
    expect(run.get().running).toBe(false)
    await expect.poll(() => alive(pid), { timeout: 10_000 }).toBe(false)
  })

  it('Stop ends an app that PowerShell started and left behind', async () => {
    writeFileSync(join(cwd, 'app.cjs'), "console.log('app ' + 'is up'); setTimeout(() => {}, 25000)")
    const run = new AppRunner(cwd, () => undefined, async () => undefined)
    // `exit` ends PowerShell at once, before it can wait for what it started.
    await run.start('Start-Process -NoNewWindow node -ArgumentList app.cjs; Start-Sleep 1; exit 0', true)
    const child = (run as unknown as { child: { exitCode: number | null } }).child
    await until(() => child.exitCode !== null && run.get().output.includes('app is up'))
    expect(child.exitCode).toBe(0)
    expect(run.get().running).toBe(true)
    expect(await run.stop()).toMatchObject({ running: false, stoppedByOwner: true })
    // And it can be started again.
    expect(await run.start('Write-Output again', true)).toMatchObject({ running: true })
    await until(() => !run.get().running)
    expect(run.get().output).toContain('again')
  })

  it('Stop still ends a background command left behind the same way', async () => {
    const bg = new BackgroundCommands()
    const id = bg.run('Start-Process -NoNewWindow node -ArgumentList app.cjs; Start-Sleep 1; exit 0', cwd)
    await until(() => bg.peek(id)!.output.includes('app is up'))
    await sleep(2000)
    expect((await bg.stop(id)).isError).toBe(false)
    expect(bg.running()).toEqual([])
  })
})

// PowerShell can only wait for what it started through Windows' own process list.
describe.runIf(process.platform === 'win32')('a program in its own window', { timeout: T }, () => {
  it('shows as running until Stop closes it', async () => {
    const run = new AppRunner(cwd, () => undefined, async () => undefined)
    await run.start("Start-Process -FilePath ping -ArgumentList '-n','60','127.0.0.83' -WindowStyle Hidden; Write-Output opened", true)
    await until(() => run.get().output.includes('opened'))
    await sleep(3000)
    expect(run.get().running).toBe(true)
    expect((await run.stop()).running).toBe(false)
    await sleep(500)
    const left = spawnSync('powershell.exe', ['-NoProfile', '-Command', `@(Get-CimInstance Win32_Process -Filter "Name='ping.exe'" | Where-Object { $_.CommandLine -like '*127.0.0.83*' }).Count`], { encoding: 'utf8' })
    expect(left.stdout.trim()).toBe('0')
  })
})

describe('finding the start command', () => {
  it('reads a package.json with a byte-order mark', async () => {
    const root = mkdtempSync(join(tmpdir(), 'rulz-audit-bom-'))
    try {
      writeFileSync(join(root, 'package.json'), '\ufeff{"scripts":{"dev":"vite"}}')
      writeFileSync(join(root, 'index.html'), '<div id=root></div>')
      expect(await detectRunCommand(root)).toContain('npm run dev')
    } finally {
      rmSync(root, { recursive: true, force: true, maxRetries: 10, retryDelay: 300 })
    }
  })
})
