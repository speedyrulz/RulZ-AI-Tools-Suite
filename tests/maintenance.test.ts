import { describe, expect, it } from 'vitest'
import { CATALOG, findApp } from '@shared/catalog'
import {
  cacheFolders,
  canonPath,
  classifyTopLevel,
  cleanDiskReport,
  cleanupVerdict,
  cudaFit,
  decodeWslList,
  driveOf,
  findDistInfo,
  formatSize,
  freeSpaceLevel,
  GB,
  hasDistro,
  insideOrSame,
  JOBS_RUNNING,
  leftoverPaths,
  matchLeftover,
  onnxFix,
  onnxruntimeClash,
  overlapsAny,
  parseDriverCuda,
  parsePythonProbe,
  parseTorchVersion,
  PY_MARKER,
  PY_PROBE_ARGS,
  redactHome,
  reportText,
  usableInstallDir,
  venvNames,
  worstLevel,
  WSL_APPS,
  type CheckRow,
  type CleanupContext,
  type Install
} from '@shared/maintenance'

describe('parseTorchVersion', () => {
  it('reads the CUDA of a +cuNNN build', () => {
    expect(parseTorchVersion('Metadata-Version: 2.1\nName: torch\nVersion: 2.9.0+cu128\nSummary: x')).toEqual({
      version: '2.9.0+cu128',
      build: 'cuda',
      cuda: { major: 12, minor: 8 }
    })
    expect(parseTorchVersion('Version: 2.4.1+cu118\n')?.cuda).toEqual({ major: 11, minor: 8 })
    expect(parseTorchVersion('Version: 2.10.0+cu130\n')?.cuda).toEqual({ major: 13, minor: 0 })
    expect(parseTorchVersion('Version: 2.6.0+cu126\r\n')?.cuda).toEqual({ major: 12, minor: 6 })
  })

  it('knows a CPU build, another tag and no tag at all', () => {
    expect(parseTorchVersion('Version: 2.9.0+cpu\n')).toEqual({ version: '2.9.0+cpu', build: 'cpu', cuda: null })
    expect(parseTorchVersion('Version: 2.9.0+rocm6.3\n')).toMatchObject({ build: 'other', cuda: null })
    expect(parseTorchVersion('Version: 2.9.0\n')).toEqual({ version: '2.9.0', build: 'plain', cuda: null })
  })

  it('gives null without a Version line, and takes only a line that starts with it', () => {
    expect(parseTorchVersion('Name: torch\nSummary: a Version: 1.0 inside text')).toBeNull()
    expect(parseTorchVersion('')).toBeNull()
  })
})

describe('parseDriverCuda and the comparison', () => {
  const header = `Sun Dec 14 10:00:00 2026
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 576.80                 Driver Version: 576.80         CUDA Version: 12.9     |
+-----------------------------------------+------------------------+----------------------+`

  it('reads the CUDA version of the nvidia-smi header', () => {
    expect(parseDriverCuda(header)).toEqual({ major: 12, minor: 9 })
  })

  it('reads the label newer drivers print', () => {
    // The label comes from OneTrainer's fix (its commit cb08c51), not from a real driver's output.
    expect(parseDriverCuda('CUDA UMD Version: 13.2')).toEqual({ major: 13, minor: 2 })
    expect(parseDriverCuda(header.replace('CUDA Version: 12.9', 'CUDA UMD Version: 13.2'))).toEqual({ major: 13, minor: 2 })
  })

  it('gives null for nothing, an error text or a header without it', () => {
    expect(parseDriverCuda(null)).toBeNull()
    expect(parseDriverCuda('NVIDIA-SMI has failed because it could not communicate with the NVIDIA driver.')).toBeNull()
  })
})

describe('dist-info and the onnxruntime clash', () => {
  it('finds a package whatever the separator in its name', () => {
    const entries = ['torch-2.9.0+cu128.dist-info', 'torchvision-0.24.0.dist-info', 'onnxruntime_gpu-1.20.1.dist-info', 'numpy']
    expect(findDistInfo(entries, 'torch')).toBe('torch-2.9.0+cu128.dist-info')
    expect(findDistInfo(entries, 'onnxruntime-gpu')).toBe('onnxruntime_gpu-1.20.1.dist-info')
    expect(findDistInfo(entries, 'onnxruntime')).toBeNull()
    expect(findDistInfo(entries, 'torchaudio')).toBeNull()
  })

  it('flags the CPU and GPU packages together, and nothing else', () => {
    expect(onnxruntimeClash(['onnxruntime-1.20.1.dist-info', 'onnxruntime_gpu-1.20.1.dist-info'])).toBe(true)
    expect(onnxruntimeClash(['onnxruntime_gpu-1.20.1.dist-info'])).toBe(false)
    expect(onnxruntimeClash(['onnxruntime-1.20.1.dist-info'])).toBe(false)
    expect(onnxruntimeClash(['onnxruntime_directml-1.20.1.dist-info', 'onnxruntime_gpu-1.20.1.dist-info'])).toBe(false)
    expect(onnxruntimeClash([])).toBe(false)
  })
})

describe('WSL list', () => {
  const utf16 = (text: string): Buffer => Buffer.from(text, 'utf16le')

  it('decodes the UTF-16 output of wsl -l -q', () => {
    expect(decodeWslList(utf16('Ubuntu-24.04\r\ndocker-desktop\r\n'))).toEqual(['Ubuntu-24.04', 'docker-desktop'])
  })

  it('drops a byte order mark, NULs and the (Default) mark', () => {
    expect(decodeWslList(Buffer.concat([Buffer.from([0xff, 0xfe]), utf16('Ubuntu-24.04 (Default)\r\n\r\nDebian\r\n')]))).toEqual(['Ubuntu-24.04', 'Debian'])
  })

  it('reads plain text as it is, and an empty answer as no distros', () => {
    expect(decodeWslList(Buffer.from('Ubuntu\n', 'utf8'))).toEqual(['Ubuntu'])
    expect(decodeWslList(Buffer.alloc(0))).toEqual([])
    expect(decodeWslList('Ubuntu-24.04\r\n')).toEqual(['Ubuntu-24.04'])
  })

  it('finds the distro regardless of case, and only the whole name', () => {
    expect(hasDistro(['ubuntu-24.04'])).toBe(true)
    expect(hasDistro(['Ubuntu-24.04-old'])).toBe(false)
    expect(hasDistro([])).toBe(false)
  })

  it('names apps that exist in the catalog', () => {
    for (const id of WSL_APPS) expect(findApp(id), id).toBeDefined()
  })
})

describe('free space levels', () => {
  it('warns below 20 GB and is a problem below 5 GB', () => {
    expect(freeSpaceLevel(500 * GB)).toBe('ok')
    expect(freeSpaceLevel(20 * GB)).toBe('ok')
    expect(freeSpaceLevel(20 * GB - 1)).toBe('warn')
    expect(freeSpaceLevel(5 * GB)).toBe('warn')
    expect(freeSpaceLevel(5 * GB - 1)).toBe('danger')
    expect(freeSpaceLevel(0)).toBe('danger')
  })

  it('names the drive', () => {
    expect(driveOf('d:\\Apps\\X')).toBe('D:')
    expect(driveOf('C:/Users')).toBe('C:')
    expect(driveOf('\\\\server\\share')).toBeNull()
  })

  it('writes sizes like the rest of the launcher', () => {
    expect(formatSize(null)).toBe('—')
    expect(formatSize(512)).toBe('512 B')
    expect(formatSize(1536 * 1024)).toBe('1.5 MB')
    expect(formatSize(3.5 * GB)).toBe('3.5 GB')
  })
})

describe('venvNames', () => {
  it('reads the folder from the catalog setup steps and the launch target', () => {
    expect(venvNames(findApp('model-library')!)[0]).toBe('.venv')
    expect(venvNames(findApp('image-preparer')!)[0]).toBe('.venv')
  })

  it('tries both names for apps whose install.bat makes the environment', () => {
    expect(venvNames(findApp('rulz-trainer')!)).toEqual(['.venv', 'venv'])
  })

  it('gives none for apps that are not source installs', () => {
    expect(venvNames(findApp('image-organizer')!)).toEqual([])
    expect(venvNames(findApp('llm-suite')!)).toEqual([])
  })

  it('looks for the .venv that setup.bat makes for Workflow to Bucket, which runs on Windows now', () => {
    expect(venvNames(findApp('workflow-to-bucket')!)[0]).toBe('.venv')
    expect(WSL_APPS.has('workflow-to-bucket')).toBe(false)
  })

  it('does not mistake the venv module for a folder', () => {
    for (const app of CATALOG) for (const n of venvNames(app)) expect(['.venv', 'venv']).toContain(n)
  })
})

describe('classifyTopLevel and the shared caches', () => {
  it('sorts the folders the apps use', () => {
    expect(classifyTopLevel('.venv', true)).toBe('venv')
    expect(classifyTopLevel('venv', true)).toBe('venv')
    expect(classifyTopLevel('Models', true)).toBe('models')
    expect(classifyTopLevel('output', true)).toBe('outputs')
    expect(classifyTopLevel('runs', true)).toBe('outputs')
    expect(classifyTopLevel('datasets', true)).toBe('other')
    expect(classifyTopLevel('rulztrainer', true)).toBe('program')
    expect(classifyTopLevel('run_webui.bat', false)).toBe('program')
    // A file named like a folder is still the program's.
    expect(classifyTopLevel('models', false)).toBe('program')
  })

  it('finds the caches under the home folder, or where the variables say', () => {
    const none = cacheFolders({}, 'C:\\Users\\sam')
    expect(none.map((c) => c.path)).toEqual([
      'C:\\Users\\sam\\.cache\\huggingface',
      'C:\\Users\\sam\\AppData\\Local\\pip\\Cache',
      'C:\\Users\\sam\\.cache\\torch'
    ])
    const set = cacheFolders({ HF_HOME: 'D:\\hf', TORCH_HOME: 'D:\\torch', LOCALAPPDATA: 'E:\\Local' }, 'C:\\Users\\sam')
    expect(set.map((c) => c.path)).toEqual(['D:\\hf', 'E:\\Local\\pip\\Cache', 'D:\\torch'])
  })

  it('keeps a saved report that is whole and drops what is not', () => {
    const good = {
      measuredAt: 5,
      apps: [{ appId: 'a', name: 'A', dir: 'D:\\A', total: 10, program: 4, venv: 3, models: 2, outputs: 1, other: 0 }, { nope: true }],
      caches: [{ id: 'pip', label: 'pip cache', path: 'p', bytes: null }, { id: 'zzz', label: 'x', path: 'p', bytes: 1 }]
    }
    const cleaned = cleanDiskReport(good)!
    expect(cleaned.apps).toHaveLength(1)
    expect(cleaned.caches).toHaveLength(1)
    expect(cleanDiskReport(null)).toBeNull()
    expect(cleanDiskReport({ measuredAt: 'x', apps: [], caches: [] })).toBeNull()
  })
})

describe('the Clean up rule', () => {
  const installs: Install[] = [
    { appId: 'rulz-trainer', dir: 'D:\\Apps\\RulzTrainer', managed: true },
    { appId: 'image-grid', dir: 'D:\\Apps\\Grid\\', managed: true },
    { appId: 'found', dir: 'D:\\Found\\App', managed: false }
  ]
  const ctx = (over: Partial<CleanupContext> = {}): CleanupContext => ({
    installs,
    realDirs: [],
    pipCache: 'C:\\Users\\sam\\AppData\\Local\\pip\\Cache',
    anyBusy: () => false,
    ...over
  })

  it('lists the two leftover folders next to a launcher-made install only', () => {
    expect(leftoverPaths(installs[0])).toEqual([
      { path: 'D:\\Apps\\RulzTrainer.rulz-old', kind: 'old' },
      { path: 'D:\\Apps\\RulzTrainer.rulz-new', kind: 'new' }
    ])
    expect(leftoverPaths(installs[1])[0].path).toBe('D:\\Apps\\Grid.rulz-old')
    expect(leftoverPaths(installs[2])).toEqual([])
  })

  it('gives no leftovers for a drive root, a relative, a network or a dotted install folder', () => {
    for (const dir of ['D:\\', 'D:', 'Apps\\X', '\\\\server\\share\\X', 'D:\\Apps\\..\\X', '', '  ']) {
      expect(leftoverPaths({ appId: 'x', dir, managed: true }), dir).toEqual([])
    }
    expect(usableInstallDir('d:/Apps/X')).toBe(true)
  })

  it('allows the exact ".rulz-new" name, in any case and with either slash', () => {
    expect(cleanupVerdict('D:\\Apps\\RulzTrainer.rulz-new', ctx())).toEqual({ ok: true, kind: 'new', appId: 'rulz-trainer' })
    expect(cleanupVerdict('d:/apps/rulztrainer.RULZ-NEW', ctx())).toEqual({ ok: true, kind: 'new', appId: 'rulz-trainer' })
    expect(cleanupVerdict('D:\\Apps\\Grid.rulz-new\\', ctx())).toMatchObject({ ok: true, appId: 'image-grid' })
  })

  it('never allows a ".rulz-old": it can be the only copy of an app or hold its old models', () => {
    expect(cleanupVerdict('D:\\Apps\\RulzTrainer.rulz-old', ctx())).toMatchObject({ ok: false })
    expect(matchLeftover('D:\\Apps\\RulzTrainer.rulz-old', installs)).toEqual({ kind: 'old', appId: 'rulz-trainer' })
    expect(matchLeftover('D:\\Found\\App.rulz-old', installs)).toBeNull()
  })

  it('allows the pip cache folder while no job runs', () => {
    expect(cleanupVerdict('C:\\Users\\sam\\AppData\\Local\\pip\\Cache', ctx())).toEqual({ ok: true, kind: 'pip', appId: null })
  })

  it('refuses everything while ANY job runs, and says to try again', () => {
    const busy = ctx({ anyBusy: () => true })
    for (const p of ['D:\\Apps\\RulzTrainer.rulz-new', 'D:\\Apps\\Grid.rulz-new', 'C:\\Users\\sam\\AppData\\Local\\pip\\Cache']) {
      expect(cleanupVerdict(p, busy)).toEqual({ ok: false, reason: JOBS_RUNNING })
    }
    expect(JOBS_RUNNING).toMatch(/try again when it is done/)
  })

  it('refuses a candidate that is, holds or lies inside any known install, found ones and real paths included', () => {
    // A found install placed exactly where a leftover would be, one inside it, and one around it.
    const same = ctx({ installs: [...installs, { appId: 'odd', dir: 'D:\\Apps\\RulzTrainer.rulz-new', managed: false }] })
    expect(cleanupVerdict('D:\\Apps\\RulzTrainer.rulz-new', same)).toMatchObject({ ok: false })
    const inside = ctx({ installs: [...installs, { appId: 'odd', dir: 'D:\\Apps\\RulzTrainer.rulz-new\\Inner', managed: false }] })
    expect(cleanupVerdict('D:\\Apps\\RulzTrainer.rulz-new', inside)).toMatchObject({ ok: false })
    const around = ctx({ installs: [...installs, { appId: 'odd', dir: 'D:\\Apps', managed: false }] })
    expect(cleanupVerdict('D:\\Apps\\RulzTrainer.rulz-new', around)).toMatchObject({ ok: false })
    // A found install recorded at a link: only its resolved path shows that it lies inside the leftover.
    const linked = [...installs, { appId: 'odd', dir: 'D:\\Link', managed: false }]
    expect(cleanupVerdict('D:\\Apps\\RulzTrainer.rulz-new', ctx({ installs: linked }))).toMatchObject({ ok: true })
    expect(cleanupVerdict('D:\\Apps\\RulzTrainer.rulz-new', ctx({ installs: linked, realDirs: ['D:\\Apps\\RulzTrainer.rulz-new\\Inner'] }))).toMatchObject({ ok: false })
    expect(cleanupVerdict('D:\\Apps\\RulzTrainer.rulz-new', ctx({ installs: linked, realDirs: ['D:\\'] }))).toMatchObject({ ok: false })
    // A sibling whose name only starts the same is not "inside".
    const sibling = ctx({ installs: [...installs, { appId: 'odd', dir: 'D:\\Apps\\RulzTrainer.rulz-new2', managed: false }] })
    expect(cleanupVerdict('D:\\Apps\\RulzTrainer.rulz-new', sibling)).toMatchObject({ ok: true })
    // The pip cache is held to the same rule.
    expect(cleanupVerdict('C:\\Users\\sam\\AppData\\Local\\pip\\Cache', ctx({ installs: [{ appId: 'odd', dir: 'C:\\Users\\sam\\AppData\\Local', managed: false }] }))).toMatchObject({ ok: false })
  })

  it('compares paths by whole folder names', () => {
    expect(insideOrSame('D:\\Apps\\X', 'd:/apps/x/y')).toBe(true)
    expect(insideOrSame('D:\\Apps\\X', 'D:\\Apps\\X2')).toBe(false)
    expect(insideOrSame('D:\\Apps\\X', 'D:\\Apps\\Y\\..\\X\\z')).toBe(true)
    expect(canonPath('D:\\a\\.\\b\\')).toBe('d:\\a\\b')
    expect(overlapsAny('D:\\a', [])).toBe(false)
  })

  it('refuses everything else', () => {
    for (const p of [
      '',
      'D:\\Apps\\RulzTrainer',
      'D:\\Apps\\RulzTrainer.old',
      'D:\\Apps\\RulzTrainer.rulz-new.bak',
      'D:\\Apps\\RulzTrainer.rulz-new\\models',
      'D:\\Apps\\Other.rulz-new',
      'D:\\Found\\App.rulz-new',
      'C:\\Users\\sam\\AppData\\Local\\pip',
      'C:\\Users\\sam\\AppData\\Local\\pip\\Cache\\http',
      'C:\\Users\\sam\\.cache\\huggingface',
      'D:\\Apps\\RulzTrainer\\models'
    ]) {
      expect(cleanupVerdict(p, ctx()), p).toMatchObject({ ok: false })
    }
  })
})

describe('CUDA fit, the Python probe and the onnxruntime fix text', () => {
  it('separates a newer major (problem) from a newer minor (warning)', () => {
    const d = { major: 12, minor: 9 }
    expect(cudaFit({ major: 13, minor: 0 }, d)).toBe('major')
    expect(cudaFit({ major: 12, minor: 10 }, d)).toBe('minor')
    expect(cudaFit({ major: 12, minor: 9 }, d)).toBe('ok')
    expect(cudaFit({ major: 12, minor: 8 }, d)).toBe('ok')
    expect(cudaFit({ major: 11, minor: 8 }, d)).toBe('ok')
  })

  it('reads only the marked line of the probe', () => {
    expect(parsePythonProbe('rulz-python-ok 3.12.4\r\n')).toBe('3.12.4')
    expect(parsePythonProbe('warning\nrulz-python-ok 3.11.9\n')).toBe('3.11.9')
    expect(parsePythonProbe('Python 3.12.4 (main)')).toBeNull()
    expect(parsePythonProbe('3.12.4')).toBeNull()
    expect(parsePythonProbe(null)).toBeNull()
    expect(PY_PROBE_ARGS.slice(0, 3)).toEqual(['-I', '-S', '-c'])
    expect(PY_PROBE_ARGS[3]).toContain(PY_MARKER)
  })

  it('names the environment\'s own Python in the fix', () => {
    const t = onnxFix('D:\\Apps\\T\\venv\\Scripts\\python.exe')
    expect(t).toContain("& 'D:\\Apps\\T\\venv\\Scripts\\python.exe' -m pip uninstall -y onnxruntime")
    expect(t).toContain("& 'D:\\Apps\\T\\venv\\Scripts\\python.exe' -m pip install --force-reinstall onnxruntime-gpu")
    // A quote in the path is doubled, so the pasted line still runs the right program.
    expect(onnxFix("C:\\Users\\O'Neil\\venv\\Scripts\\python.exe")).toContain("& 'C:\\Users\\O''Neil\\venv\\Scripts\\python.exe' -m pip uninstall")
  })
})

describe('the report', () => {
  const rows: CheckRow[] = [
    {
      appId: 'a',
      name: 'App A',
      level: 'danger',
      repair: true,
      items: [
        { level: 'ok', text: 'Install folder found: C:\\Users\\Sam Smith\\Apps\\A' },
        { level: 'danger', text: 'Python in .venv does not start: c:/users/sam smith/apps/a/.venv' }
      ]
    },
    { appId: 'b', name: 'App B', level: 'ok', repair: false, items: [{ level: 'ok', text: 'Setup finished' }] }
  ]

  it('replaces the home folder with %USERPROFILE%, whatever the slash or case', () => {
    const text = reportText(rows, 'C:\\Users\\Sam Smith', new Date('2026-12-14T10:30:00Z'))
    expect(text).toContain('%USERPROFILE%\\Apps\\A')
    expect(text).toContain('%USERPROFILE%/apps/a/.venv')
    expect(text.toLowerCase()).not.toContain('sam smith')
    expect(text).not.toContain('C:\\Users')
    expect(text).toContain('App A: Problem')
    expect(text).toContain('  Problem: Python in .venv')
    expect(text).toContain('App B: OK')
    expect(text).toContain('2026-12-14 10:30')
  })

  it('also redacts the PowerShell spelling of a home folder with an apostrophe', () => {
    const home = "C:\\Users\\O'Neil"
    const fix = onnxFix(home + '\\Apps\\T\\venv\\Scripts\\python.exe')
    expect(fix).toContain("O''Neil")
    const row: CheckRow = { appId: 'a', name: 'App A', level: 'warn', repair: false, items: [{ level: 'warn', text: 'Fix: ' + fix + ' and ' + home + '\\x' }] }
    const text = reportText([row], home, new Date('2026-12-14T10:30:00Z'))
    expect(text).not.toMatch(/Neil/)
    expect(text).toContain('%USERPROFILE%')
  })

  it('leaves paths outside the home folder alone, and handles a home with regex characters', () => {
    expect(redactHome('D:\\Apps\\X and C:\\Users\\a.b+c\\f', 'C:\\Users\\a.b+c')).toBe('D:\\Apps\\X and %USERPROFILE%\\f')
    expect(redactHome('C:\\Users\\axb+c\\f', 'C:\\Users\\a.b+c')).toBe('C:\\Users\\axb+c\\f')
    expect(redactHome('text', '')).toBe('text')
  })

  it('says so when nothing is installed', () => {
    expect(reportText([], 'C:\\Users\\x')).toContain('No apps are installed.')
  })

  it('takes the worst level of the items', () => {
    expect(worstLevel([])).toBe('ok')
    expect(worstLevel([{ level: 'ok', text: '' }, { level: 'warn', text: '' }])).toBe('warn')
    expect(worstLevel([{ level: 'danger', text: '' }, { level: 'warn', text: '' }])).toBe('danger')
  })
})
