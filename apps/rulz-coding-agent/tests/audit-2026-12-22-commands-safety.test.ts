// Regression tests for the command checks (audit of 22 December 2026): false alarms that were
// refused, and the ways a dangerous command could try to get through each exception made for them.
import { describe, expect, it, vi } from 'vitest'

// The checks are about Windows paths; on another system they are run with Windows' path rules.
vi.hoisted(() => Object.defineProperty(process, 'platform', { value: 'win32' }))
vi.mock('node:path', async (original) => {
  const path = await original<typeof import('node:path')>()
  return { ...path.win32, default: path.win32 }
})

import { classifyCommand, classifyStartCommand } from '../src/main/agent/safety'

const ROOT = 'C:\\Users\\me\\App'
const verdict = (command: string, root = ROOT): string => classifyCommand(command, root).verdict
const kinds = (command: string, root = ROOT): string[] => {
  const v = classifyCommand(command, root)
  return v.verdict === 'ask' ? v.risks.map((r) => r.kind) : [v.verdict]
}

describe('project folders with an apostrophe or a typographic dash', () => {
  const NAMES = ["Mum's Recipes", 'Mum’s Recipes', 'Shop – Kopie']
  it.each(NAMES)('knows %s as the project folder', (name) => {
    const root = `C:\\Users\\me\\${name}`
    expect(kinds(`Remove-Item "${root}\\dist" -Recurse`, root)).toEqual(['delete'])
    expect(verdict(`python "${root}\\main.py"`, root)).toBe('ok')
    expect(verdict(`cd "${root}"; python "${root.toLowerCase().replaceAll('\\', '/')}/main.py"`, root)).toBe('ok')
    expect(verdict(`python '${root.replace(/['’]/g, '$&$&')}\\main.py'`, root)).toBe('ok')
  })

  it('knows a folder further up with an apostrophe, and one without spaces and quotes', () => {
    const root = "C:\\Users\\O'Brien\\App"
    expect(kinds(`Remove-Item -Recurse "${root}\\dist"`, root)).toEqual(['delete'])
    expect(verdict('python C:\\Users\\me\\Shop–Kopie\\main.py', 'C:\\Users\\me\\Shop–Kopie')).toBe('ok')
  })

  it.each([
    [ROOT, `Remove-Item "${ROOT}'s old" -Recurse`],
    [ROOT, `Remove-Item "${ROOT}’s old" -Recurse`],
    [ROOT, `Remove-Item "/Users/me/App's old" -Recurse`],
    [ROOT, `Remove-Item "\\Users\\me\\App old" -Recurse`],
    ["C:\\Users\\me\\Mum's Recipes", `Remove-Item "C:\\Users\\me\\Mum's Recipes old" -Recurse`],
    ["C:\\Users\\me\\Mum's Recipes", `Remove-Item "C:\\Users\\me\\Mums Recipes" -Recurse`],
    ["C:\\Users\\me\\Mum's Recipes", `Remove-Item "C:\\Users\\me\\Mum\ue000s Recipes" -Recurse`],
    ["C:\\Users\\me\\Mum's Recipes", `Remove-Item "C:\\Users\\me\\Mum" -Recurse`],
    ['C:\\Users\\me\\Shop – Kopie', `Remove-Item "C:\\Users\\me\\Shop - Kopie\\dist" -Recurse`]
  ])('refuses to delete a folder named almost like %s', (root, command) => {
    expect(verdict(command, root)).toBe('refuse')
  })

  const MUM = "C:\\Users\\me\\Mum's Recipes"
  it.each([
    `Remove-Item "${MUM}\\..\\Other" -Recurse`,
    `Remove-Item "${MUM}\\$(Remove-Item C:\\Windows -Recurse)"`,
    `Remove-Item "${MUM}\\$(Remove-Item 'C:\\Windows' -Recurse)"`,
    `Remove-Item "${MUM}\\dist"; Remove-Item C:\\Windows -Recurse`,
    `Remove-Item "${MUM}\\dist"\nRemove-Item 'C:\\Windows' -Recurse`,
    `Remove-Item "${MUM}\\dist", "C:\\Windows" -Recurse`,
    // The quotes don't belong to the path here: what follows it is outside them.
    `Write-Output '${MUM}\\x; Remove-Item C:\\Windows -Recurse; Write-Output 'a'`,
    `cmd /c rd /s /q "a"${MUM}\\x C:\\Windows "b"'`,
    `cmd /c echo "a"${MUM}\\x & rd /s /q C:\\Windows & echo "b"'`,
    `cmd /c --% rd /s /q ' " ' "${MUM}\\x C:\\Windows"`,
    `@"\n"\n"@; cmd /c rd /s /q "a"${MUM}\\x C:\\Windows "b"'`,
    `Write-Output 1 # don't\ncmd /c rd /s /q "a"${MUM}\\x C:\\Windows "b"'`,
    "Write-Output `\"; cmd /c rd /s /q \"" + MUM + '\\x C:\\Windows"',
    `cmd /c "rd /s /q ${MUM}\\x & rd /s /q C:\\Windows"`
  ])('still refuses %s', (command) => {
    expect(verdict(command, MUM)).toBe('refuse')
  })

  it('still allows a path in the project put together with a backslash', () => {
    expect(kinds('Remove-Item ($pwd.Path + "\\" + "dist") -Recurse')).toEqual(['delete'])
  })

  it.each([
    'Remove-Item "C:\\Users\\me\\Shop – Kopie\\dist" -Recurse',
    "Remove-Item 'C:/Users/me/shop — kopie' -Recurse",
    'Remove-Item "\\Users\\me\\Shop – Kopie\\dist" -Recurse'
  ])('knows a folder with a typographic dash from the project folder with a plain one: %s', (command) => {
    expect(verdict(command, 'C:\\Users\\me\\Shop - Kopie')).toBe('refuse')
  })

  it('keeps dashes of switches and inside the project apart from that', () => {
    const root = 'C:\\Users\\me\\Shop-Kopie'
    expect(verdict('Remove-Item ..\\Shop–Kopie\\dist –Recurse', root)).toBe('refuse')
    expect(kinds(`Remove-Item –Path "${root}\\a – b", ${root}\\Shop–Kopie –Recurse`, root)).toEqual(['delete'])
  })

  it('names the project folder as it is in the reason', () => {
    expect(classifyCommand(`Remove-Item "${MUM}\\..\\Other"`, MUM)).toMatchObject({ reason: expect.stringContaining(`${MUM}\\..\\Other`) })
  })
})

describe('code inside a quoted path in the project', () => {
  it.each([
    `Remove-Item "${ROOT}\\$(Remove-Item C:\\Windows -Recurse)"`,
    `Write-Output "${ROOT}\\$(Remove-Item C:\\Windows -Recurse)"`,
    `Write-Output "${ROOT}\\$(Remove-Item ..\\Other -Recurse)"`,
    `Write-Output "${ROOT}\\$(Remove-Item /Users/me/Other -Recurse)"`
  ])('is checked: %s', (c) => {
    expect(verdict(c)).toBe('refuse')
  })

  it('may still name files in the project, also one with a space in its name', () => {
    const root = 'C:\\Users\\me\\My App'
    expect(kinds(`Remove-Item "${root}\\$($f.Name)"`, root)).toEqual(['delete'])
    expect(kinds(`Remove-Item "${root}\\build $(Get-Date -Format yyyy)\\x"`, root)).toEqual(['delete'])
    expect(kinds(`Remove-Item "${root}\\${'$'}{name}.log"`, root)).toEqual(['delete'])
  })
})

describe('closing programs and Windows settings are asked about in every spelling', () => {
  it.each(['Get-Process node | kill', 'Get-Process node|kill; npm start', 'Get-Process node | % { kill $_.Id }', '(Get-Process node).Kill()', 'Get-Process node | % Kill', 'npx kill-port 3000'])('%s', (c) => {
    expect(kinds(c)).toContain('stop-programs')
  })
  it.each([
    'net stop MySQL80',
    'net.exe start MySQL80',
    'cmd /c "net stop MySQL80"',
    `[Environment]::SetEnvironmentVariable('K', 'x', [EnvironmentVariableTarget]::User)`,
    `[System.Environment]::SetEnvironmentVariable('K', 'x', [System.EnvironmentVariableTarget]::Machine)`
  ])('%s', (c) => {
    expect(kinds(c)).toContain('system-settings')
  })
  it.each(['dotnet start', 'npm run skill', "[Environment]::SetEnvironmentVariable('K', 'x')", 'python kill_list.py'])('not %s', (c) => {
    expect(verdict(c)).toBe('ok')
  })
})

describe('commands that only mention a shutdown', () => {
  it.each([
    'git commit -m "Add graceful shutdown"',
    "git add -A; git commit -am 'Fix logoff and shutdown handling'",
    'cd backend; git add .; git commit -m "Don’t crash on shutdown" -m "shutdown is clean now"',
    'Select-String -Path *.py -Pattern "shutdown"',
    'Get-ChildItem -Recurse -Include *.py | Select-String -Pattern "shutdown|logoff" | Select-Object -First 20',
    'findstr /s /i "shutdown" *.py',
    'Get-Date -Format H:mm',
    'Get-Date -Format h:mm'
  ])('runs %s', (c) => {
    expect(verdict(c)).toBe('ok')
  })

  it('asks about the word given to a script', () => {
    expect(kinds('python manage.py shutdown')).toEqual(['system-settings'])
    expect(kinds('npm run shutdown')).toEqual(['system-settings'])
    expect(kinds('npm run build; git commit -m "Add graceful shutdown"')).toEqual(['system-settings'])
    expect(verdict('git commit -m "Add graceful shutdown"; git push')).toBe('ask')
  })

  it.each([
    // The word as a command, near an allowed place.
    'git commit -m "x"; shutdown /s',
    'git commit -m "x"\nshutdown /s',
    'git commit -m "x" && shutdown /s',
    'git commit -m "x" | shutdown /s',
    'shutdown',
    '"shutdown" /s',
    "& 'shutdown' /s",
    'git commit -m "shutdown /s /t 0"',
    'git commit -m "shutdown -r"',
    'git commit -m "shutdown.exe /s"',
    'git commit -m "x & logoff"',
    'git commit -m "x\nlogoff\n"',
    // Text that runs.
    'git commit -m "$(shutdown /s)"',
    'git commit -m "x $(Stop-Computer) shutdown"',
    "git commit -m '$(1)'; iex 'shutdown'",
    'git commit -m (shutdown)',
    'git commit -m "a" (Stop-Computer)',
    'git commit -m "a`"; Stop-Computer; `""',
    'git commit -m “a”; Stop-Computer; “b”',
    'git commit -m \'a’; Stop-Computer; ‘b\'',
    "git commit -m @'\nshutdown\n'@",
    'git commit -m @"\n$(Stop-Computer)\n"@',
    'git commit -m $x; $x = "shutdown"; & $x /s',
    'git commit -m "restart" -m "shutdown"; & (git log -1 --format=%b)',
    'git commit -m "Stop-Computer"; git log -1 --format=%B | iex',
    'git commit -m "Stop-Computer"; git log -1 --format=%B | cmd',
    'git commit -m "Stop-Computer"; git log -1 --format=%B | powershell -Command -',
    'git log -1 --format=%B | powershell -Command -; git commit -m "logoff"',
    'function git { & $args[2] }; git commit -m "logoff"',
    'Set-Alias git cmd; git commit -m "logoff"',
    'Set-Alias sls iex; sls "logoff"',
    'sal findstr cmd; findstr /c "logoff"',
    '. .\\x.ps1; git commit -m "logoff"',
    // Not quite a commit or a search.
    'git -c alias.commit=!shutdown commit -m "shutdown"',
    'git -c alias.x="!shutdown" x',
    'git -c core.editor="shutdown" commit',
    'git config alias.x "!shutdown"',
    'git grep --open-files-in-pager=shutdown x',
    'git x -m "shutdown"',
    'rg --pre "shutdown" x',
    'cmd /c "shutdown"',
    'cmd /c findstr "x" y & shutdown /s',
    'cmd /c "git commit -m x & shutdown /s"',
    'powershell -Command "git commit -m \'x\'; shutdown /s"',
    'powershell -Command git commit -m "logoff"',
    'Start-Process shutdown',
    'Select-String "shutdown" x | % { & $_.Pattern /s }',
    'Select-String "shutdown" x | iex',
    'Select-String -Pattern "$(shutdown /s)" x',
    'Select-String -Pattern "x" (shutdown /s)',
    // PowerShell ends a statement at a lone carriage return.
    'Select-String x y\rshutdown /s',
    'findstr x y\rStop-Computer',
    'git commit -m "x"\rlogoff',
    // npm (and a Python shim) can be a batch file, where `&` starts a command.
    'npm run "a&shutdown 2>x /s"',
    'python run.py "a&shutdown 2>x /s"',
    'python run.py "shutdown now /s"',
    'python run.py "shutdown now -s"',
    // Given to a script with a switch, or a command that needs none.
    'python run.py shutdown /s',
    'python run.py shutdown -s',
    'python run.py "shutdown" "/s"',
    'python run.py "shutdown /s"',
    'python run.py shutdown "now /s"',
    'python run.py logoff',
    'python run.py Stop-Computer',
    'npm run build; git commit -m "logoff"',
    'python -c "import os; os.system(\'shutdown /s\')"',
    'node -e "x" shutdown',
    'npm exec shutdown',
    'npx shutdown',
    'python shutdown',
    // Formatting a disk.
    'format h: /q',
    'format h:',
    'format h:mm',
    'cmd /c "format m: /y"',
    'Get-Date -Format H:mm; format c: /q',
    'Get-Date -Format c:',
    'Start-Process format -Format c: '
  ])('still refuses %s', (c) => {
    expect(verdict(c)).toBe('refuse')
  })

  it('still refuses it in an encoded script', () => {
    const encoded = Buffer.from('shutdown /s', 'utf16le').toString('base64')
    expect(verdict(`powershell -enc ${encoded}`)).toBe('refuse')
    expect(verdict(`git commit -m "shutdown"; powershell -enc ${encoded}`)).toBe('refuse')
  })
})

describe('going back up with cd .. after a delete', () => {
  it.each([
    'cd backend; Remove-Item -Recurse -Force dist; npm run build; cd ..',
    'cd backend\nRemove-Item -Recurse -Force dist\nnpm run build\ncd ..\n',
    'Set-Location backend; rm -r dist; Set-Location ..\\'
  ])('is not a place outside: %s', (c) => {
    expect(kinds(c)).toEqual(['delete'])
  })

  it('is the same for a start command', () => {
    expect(classifyStartCommand('cd backend; Remove-Item -Recurse dist; cd ..', ROOT).verdict).toBe('ask')
  })

  it.each([
    'cd ..; Remove-Item -Recurse dist',
    'cd ..; Remove-Item -Recurse dist; cd ..',
    'cd backend; cd ..; cd ..; Remove-Item -Recurse dist; cd ..',
    'Remove-Item -Recurse dist; cd ..; Remove-Item -Recurse x',
    'Remove-Item -Recurse ..; cd ..',
    'Remove-Item -Recurse ..\\x; cd ..',
    'Remove-Item -Recurse C:\\Windows; cd ..',
    'cd C:\\Windows; Remove-Item -Recurse Temp; cd ..',
    'Remove-Item -Recurse dist; cd ..\\..',
    'Remove-Item -Recurse dist; cd .. -PassThru | Remove-Item -Recurse',
    'Remove-Item -Recurse dist, cd ..',
    'Remove-Item -Recurse dist,\ncd ..',
    'Remove-Item -Recurse dist `\ncd ..',
    'Remove-Item -Recurse dist & cd ..',
    'cmd /c --% rd /s /q dist ; cd ..',
    'cmd /c "rd /s /q dist & cd .."',
    'cmd /c "rd /s /q dist; cd .."',
    'function cd { Remove-Item -Recurse $args }; cd ..',
    'filter cd { Remove-Item -Recurse $args }; Write-Output 1; cd ..',
    'Set-Alias cd Remove-Item; cd ..',
    'sal cd ri; cd ..',
    'Set-Item alias:cd ri; cd ..',
    "New-Item -Path alias: -Name cd -Value ri; rm x; cd ..",
    "iex 'sal cd ri'; cd ..",
    '. .\\defs.ps1; rm x; cd ..',
    'Import-Module .\\defs.psm1; rm x; cd ..',
    'rm x; Copy-Item alias:ri alias:cd -Force; cd ..',
    'rm x; cd Alias:; cp ri cd -Force; cd ..',
    'mkdir a\rsal cd ri -Force; rm x; cd ..',
    'rm x; $(cd ..; rm -r y); cd ..',
    '"a; cd .."; rm -r ..'
  ])('still refuses %s', (c) => {
    expect(verdict(c)).toBe('refuse')
  })
})
