import { describe, expect, it } from 'vitest'
import { DEFAULT_SETTINGS, type OwnServerSettings } from '@shared/types'
import { buildServerArgs, extraPathsYaml, pythonOf, yamlQuote } from '../src/main/server/launch'
import { bashPath } from '../src/main/server/scripts'
import { argvHasBase, argvHasMain, argvHasPort, parseServerRecord, staleMismatch, type ServerRecord } from '../src/main/server/serverRecord'
import { shellQuote, toWslPath } from '../src/main/server/wsl'
import { splitCommandLine } from '../src/main/win/processInfo'

const base: OwnServerSettings = { ...DEFAULT_SETTINGS.ownServer, baseDir: 'C:\\Users\\x\\AppData\\Roaming\\rulz-model-merger\\comfy', comfyDir: 'C:\\ai\\ComfyUI' }
const BASE = base.baseDir

describe('wsl path helpers', () => {
  it('converts windows paths', () => {
    expect(toWslPath('C:\\a b\\c')).toBe('/mnt/c/a b/c')
    expect(toWslPath('D:/x/y.sh')).toBe('/mnt/d/x/y.sh')
    expect(toWslPath('\\\\wsl.localhost\\Ubuntu-24.04\\home\\user\\x')).toBe('/home/user/x')
  })
  it('single-quotes for bash', () => {
    expect(shellQuote('a b')).toBe("'a b'")
    expect(shellQuote("it's")).toBe("'it'\\''s'")
    expect(shellQuote('')).toBe("''")
  })
  it('leaves a leading tilde unquoted', () => {
    expect(bashPath('~/ComfyUI')).toBe("~/'ComfyUI'")
    expect(bashPath('~/my dir/x')).toBe("~/'my dir/x'")
    expect(bashPath('/opt/a b')).toBe("'/opt/a b'")
    expect(bashPath('~')).toBe('~')
  })
})

describe('buildServerArgs', () => {
  it('starts on the CPU by default, with the absolute base folder, PCI bus order and unbuffered output', () => {
    const l = buildServerArgs(base, 8288)
    expect(l.python).toBe('C:\\ai\\ComfyUI\\venv\\Scripts\\python.exe')
    expect(l.cwd).toBe('C:\\ai\\ComfyUI')
    expect(l.baseDir).toBe(BASE)
    expect(l.args).toEqual([
      'C:\\ai\\ComfyUI\\main.py',
      '--base-directory',
      BASE,
      '--port',
      '8288',
      '--listen',
      '127.0.0.1',
      '--disable-auto-launch',
      '--cpu',
      '--models-directory',
      'C:\\ai\\ComfyUI\\models'
    ])
    expect(l.env.CUDA_DEVICE_ORDER).toBe('PCI_BUS_ID')
    expect(l.env.CUDA_VISIBLE_DEVICES).toBe('-1')
    expect(l.env.PYTHONUNBUFFERED).toBe('1')
    expect(l.env.PYTHONUTF8).toBe('1')
    expect(l.env.PIP_NO_INDEX).toBe('1')
    expect(l.extraPathsYaml).toBeNull()
  })
  it('passes --cuda-device for a gpu and drops an inherited CUDA_VISIBLE_DEVICES', () => {
    const before = process.env.CUDA_VISIBLE_DEVICES
    process.env.CUDA_VISIBLE_DEVICES = '0'
    try {
      const l = buildServerArgs({ ...base, device: { kind: 'gpu', index: 1, name: 'X' } }, 8290)
      expect(l.args.join(' ')).toContain('--cuda-device 1')
      expect(l.args).not.toContain('--cpu')
      expect(Object.keys(l.env).some((k) => k.toUpperCase() === 'CUDA_VISIBLE_DEVICES')).toBe(false)
    } finally {
      if (before === undefined) delete process.env.CUDA_VISIBLE_DEVICES
      else process.env.CUDA_VISIBLE_DEVICES = before
    }
  })
  it('uses the models folder setting, paths with spaces and apostrophes as single arguments, and an absolute Python', () => {
    const l = buildServerArgs({ ...base, comfyDir: "D:\\o'neil\\Comfy UI", baseDir: 'E:\\my base', modelsDir: 'F:\\My Models', python: 'C:\\Python312\\python.exe' }, 9000)
    expect(l.cwd).toBe("D:\\o'neil\\Comfy UI")
    expect(l.args[0]).toBe("D:\\o'neil\\Comfy UI\\main.py")
    expect(l.args[l.args.indexOf('--base-directory') + 1]).toBe('E:\\my base')
    expect(l.args[l.args.indexOf('--models-directory') + 1]).toBe('F:\\My Models')
    expect(l.python).toBe('C:\\Python312\\python.exe')
  })
  it('resolves a relative Python against the ComfyUI folder', () => {
    expect(pythonOf({ comfyDir: 'C:\\ai\\ComfyUI', python: 'venv\\Scripts\\python.exe' })).toBe('C:\\ai\\ComfyUI\\venv\\Scripts\\python.exe')
    expect(pythonOf({ comfyDir: 'C:\\ai\\ComfyUI', python: 'D:\\py\\python.exe' })).toBe('D:\\py\\python.exe')
  })
  it('adds the custom_nodes yaml with a single-quoted scalar', () => {
    const l = buildServerArgs({ ...base, comfyDir: "C:\\o'neil\\ComfyUI", loadCustomNodes: true }, 8288)
    expect(l.extraPathsYaml).toBe("rulz_custom_nodes:\n  base_path: 'C:\\o''neil\\ComfyUI'\n  custom_nodes: custom_nodes\n")
    expect(l.args.slice(-2)).toEqual(['--extra-model-paths-config', `${BASE}\\rulz_extra_model_paths.yaml`])
    expect(yamlQuote("a'b")).toBe("'a''b'")
    expect(extraPathsYaml('C:\\x')).not.toContain('base_path: "')
  })
  it('splits extra args on whitespace, each one argument', () => {
    const l = buildServerArgs({ ...base, extraArgs: "  --fast   --x=a'b  " }, 8288)
    expect(l.args.slice(-2)).toEqual(['--fast', "--x=a'b"])
  })
  it('expands a leading ~ to the home folder', () => {
    const l = buildServerArgs({ ...base, baseDir: '~\\rulz' }, 8288)
    expect(l.baseDir.endsWith('\\rulz')).toBe(true)
    expect(l.baseDir.startsWith('~')).toBe(false)
  })
})

describe('server identity', () => {
  const rec: ServerRecord = { pid: 123, creationDate: '2026-12-20T10:00:00.0000000Z', port: 8288, baseDir: BASE }
  const cmd = `"C:\\ai\\ComfyUI\\venv\\Scripts\\python.exe" C:\\ai\\ComfyUI\\main.py --base-directory "${BASE}" --port 8288`
  const info = (over: Partial<{ creationDate: string; commandLine: string; pid: number }> = {}) => ({ pid: 123, creationDate: rec.creationDate, commandLine: cmd, ...over })

  it('reads the command line as whole arguments and compares whole values', () => {
    const argv = splitCommandLine(cmd)
    expect(argvHasMain(argv)).toBe(true)
    expect(argvHasBase(argv, BASE)).toBe(true)
    expect(argvHasBase(argv, `${BASE}-backup`)).toBe(false)
    expect(argvHasBase(argv, BASE.toUpperCase().replace(/\\/g, '/') + '/')).toBe(true)
    expect(argvHasBase([`--base-directory=${BASE}`], BASE)).toBe(true)
    expect(argvHasPort(argv, 8288)).toBe(true)
    expect(argvHasPort(argv, 828)).toBe(false)
    expect(argvHasPort(['--port=8288'], 8288)).toBe(true)
  })
  it('takes a process as the recorded server only when pid, creation date, main.py, base folder and port all match', () => {
    expect(staleMismatch(rec, BASE, info())).toBeNull()
    expect(staleMismatch(rec, BASE, info({ creationDate: '2026-12-20T11:00:00.0000000Z' }))).toContain('another program')
    expect(staleMismatch(rec, BASE, info({ commandLine: cmd.replace('main.py', 'other.py') }))).toContain('main.py')
    expect(staleMismatch(rec, BASE, info({ commandLine: cmd.replace(`"${BASE}"`, `"${BASE}-backup"`) }))).toContain('base folder')
    expect(staleMismatch(rec, BASE, info({ commandLine: cmd.replace('--port 8288', '--port 8289') }))).toContain('port')
    expect(staleMismatch(rec, BASE, info({ commandLine: '' }))).toContain('cannot be read')
    expect(staleMismatch(rec, 'C:\\elsewhere', info())).toContain('another base folder')
    expect(staleMismatch({ ...rec, port: 8188 }, BASE, info({ commandLine: cmd.replace('8288', '8188') }))).toContain('8188')
  })
  it('reads only a complete server.json', () => {
    expect(parseServerRecord(JSON.stringify(rec))).toEqual(rec)
    expect(parseServerRecord(String.fromCharCode(0xfeff) + JSON.stringify(rec))).toEqual(rec)
    expect(parseServerRecord('{"pid":0,"port":1,"creationDate":"x","baseDir":"y"}')).toBeNull()
    expect(parseServerRecord('{"pid":5,"port":70000,"creationDate":"x","baseDir":"y"}')).toBeNull()
    expect(parseServerRecord('{"pid":5,"port":8288,"baseDir":"y"}')).toBeNull()
    expect(parseServerRecord('not json')).toBeNull()
  })
})
