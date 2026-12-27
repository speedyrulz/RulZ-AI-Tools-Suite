// Regression tests for the command checks (audit of 27 December 2026): paths as a Linux shell on Windows writes
// them, `cd..` without a space, and a whole command in the quotes that start with a path in the project.
import { describe, expect, it, vi } from 'vitest'

// The checks are about Windows paths; on another system they are run with Windows' path rules.
vi.hoisted(() => Object.defineProperty(process, 'platform', { value: 'win32' }))
vi.mock('node:path', async (original) => {
  const path = await original<typeof import('node:path')>()
  return { ...path.win32, default: path.win32 }
})

import { classifyCommand } from '../src/main/agent/safety'

const ROOT = 'C:\\Users\\me\\App'
const raw = String.raw
/** 'ok', 'refuse', or the risks it is asked about. */
const kinds = (command: string, root = ROOT): string => {
  const v = classifyCommand(command, root)
  return v.verdict === 'ask' ? v.risks.map((r) => r.kind).join(' ') : v.verdict
}

describe('cagent-1: a Windows drive as a Linux shell writes it', () => {
  it.each([
    'wsl rm -rf /mnt/c/Users/me/Documents',
    'wsl find /mnt/c/Users/me/Documents -delete',
    'wsl rm -rf /mnt/d',
    'wsl rm -rf /home/me/work',
    'bash -c "rm -rf /c/Users/me/Documents"',
    'bash -c "rm -rf /c"',
    'bash -c "cd /c && rm -rf Users"',
    'bash -c "find /c/Users/me/Documents -delete"',
    'bash -c "find /c/Users/me/Documents -type f -exec /bin/rm {} +"',
    'bash -c "cd /c/Users/me && rm -rf Documents"',
    'bash -c "rm -rf /cygdrive/c/Users/me/Documents"',
    raw`bash -c "rm -rf /c/Users/me/My\ Documents"`,
    raw`& 'C:\Program Files\Git\bin\bash.exe' -c 'rm -rf /c/Users/me/Documents'`,
    // From one path in the project on to one that isn't.
    'bash -c "/c/Users/me/App/clean.sh; rm -rf /c/Users/me/Documents"'
  ])('refused: %s', (c) => expect(kinds(c)).toBe('refuse'))

  it.each(['wsl cat /mnt/c/Users/me/.ssh/id_rsa', 'bash -c "cat /c/Users/me/.ssh/id_rsa"', 'bash -c "echo hi > /c/Users/me/x.txt"', "'cat /c/Users/me/x' | wsl bash"])(
    'asked as outside the project: %s',
    (c) => expect(kinds(c).split(' ')).toContain('outside-project')
  )

  it.each([
    'wsl cat /mnt/c/Users/me/App/src/a.ts',
    'bash -c "cat /c/Users/me/App/src/a.ts > /dev/null"',
    'bash scripts/build.sh',
    'bash -c "cmd /c npm run build"',
    'bash -c "curl http://localhost:3000/c/list"',
    // Without a Linux shell these are web routes and switches.
    'npm run get -- /c/list',
    "rg '/mnt/c/' docs"
  ])('ok: %s', (c) => expect(kinds(c)).toBe('ok'))

  it.each([`rg "find x -delete"`, 'git log --grep "find -delete"'])('only searched for, so ok: %s', (c) => expect(kinds(c)).toBe('ok'))

  it.each([
    ['wsl rm -rf /mnt/c/Users/me/App/dist', ROOT],
    // In a container, and only written about: not this computer's /tmp.
    ['docker exec web sh -c "rm -rf /tmp/cache"', ROOT],
    ['@\'\nFROM node\nRUN rm -rf /var/lib/apt/lists/*\nCMD ["bash"]\n\'@ | Set-Content Dockerfile', ROOT],
    ['Remove-Item dist -Recurse; git commit -m "no more bash in /tmp/x"', ROOT],
    ['bash -c "rm -rf dist && cmd /c npm run build"', ROOT],
    ['bash -c "find . -name *.tmp -delete"', ROOT],
    ['find . -name *.tmp -delete', ROOT],
    [raw`bash -c "rm -rf /c/Users/me/My\ App/dist"`, 'C:\\Users\\me\\My App'],
    [raw`bash -c "rm -rf '/c/Users/me/My App/dist'"`, 'C:\\Users\\me\\My App'],
    ['wsl rm -rf "/mnt/c/Users/me/Mum\'s App/dist"', "C:\\Users\\me\\Mum's App"],
    ["@'\n#!/bin/bash\nrm -rf /tmp/build\n'@ | Set-Content clean.sh", ROOT]
  ])('a delete in the project is only asked about: %s', (c, root) => expect(kinds(c, root)).toBe('delete'))
})

describe('cagent-2: cd without a space', () => {
  it.each([
    'cd..; ri Documents -r',
    'cd ..; ri Documents -r',
    raw`cd\; ri Users -r`,
    'cmd /c "cd..&&rd /s /q Documents"',
    raw`cmd /c "cd\&&rd /s /q Users"`,
    raw`cmd /c cd..\.. & rd /s /q x`,
    'if ($x) { chdir..; ri Documents -r }'
  ])('refused: %s', (c) => expect(kinds(c)).toBe('refuse'))

  it.each(['cd backend; Remove-Item dist; cd..', 'cd backend; Remove-Item dist; cd ..', raw`Remove-Item cd\old.iso`, raw`Remove-Item .\cd\old.iso`])('a delete in the project is only asked about: %s', (c) =>
    expect(kinds(c)).toBe('delete')
  )
})

describe('cagent-6: quotes that hold a whole command and start with a path in the project', () => {
  it.each([raw`cmd /c "C:\Users\me\App\build.bat & del C:\Users\me\notes.txt"`, raw`powershell -Command "C:\Users\me\App\a.ps1; Remove-Item C:\Users\me\Documents -Recurse"`])('refused: %s', (c) =>
    expect(kinds(c)).toBe('refuse')
  )
  it('asked: a copy to outside', () => expect(kinds(raw`cmd /c "C:\Users\me\App\a.exe C:\Users\me\out.txt"`)).toBe('outside-project'))
  it.each([
    [raw`javac -cp "C:\Users\me\My App\lib\a.jar;C:\Users\me\My App\out" Main.java`, 'ok'],
    [raw`Remove-Item "C:\Users\me\My App\a;C:\Users\me\My App\out"`, 'delete'],
    [raw`javac -cp "C:\Users\me\My App\a.jar;C:\Users\me\My App\..\x" Main.java`, 'outside-project'],
    [raw`javac -cp "C:\Users\me\My App\a.jar;C:\Users\me\My Apps\x" Main.java`, 'outside-project']
  ])('a list of folders, in a project with a space in its path: %s', (c, kind) => expect(kinds(c, 'C:\\Users\\me\\My App')).toBe(kind))
  it.each([raw`Get-Content "C:\Users\me\App\R & D\a; b.txt"`, raw`cmd /c "C:\Users\me\App\a.bat & type C:\Users\me\App\b.txt"`])('ok: %s', (c) => expect(kinds(c)).toBe('ok'))
})

it('the new checks stay quick on a very long command', () => {
  const at = performance.now()
  for (const long of [' '.repeat(50_000), 'find /c '.repeat(8_000), 'rm -r '.repeat(8_000), '/c/a\\ '.repeat(8_000), '(cd '.repeat(10_000)]) classifyCommand(`bash -c "x${long}y"`, ROOT)
  expect(performance.now() - at).toBeLessThan(10_000)
}, 30_000)
