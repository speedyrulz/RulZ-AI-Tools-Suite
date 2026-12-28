// The app's file system calls with "C:\x" kept in <a temporary folder>/C/x: drive roots, and Windows paths on any system.
import * as fs from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join, relative, sep } from 'node:path'
import { afterEach } from 'vitest'
import { nodeFileSystem, type FileSystem } from '../../src/main/fileSystem'
import { failure } from './helpers'

const made: string[] = []
afterEach(() => {
  for (const dir of made.splice(0)) fs.rmSync(dir, { recursive: true, force: true })
})

export interface Drives {
  fs: FileSystem
  /** Where a path really is. */
  at(path: string): string
  write(path: string, content?: string): string
}

export function drives(): Drives {
  const root = fs.realpathSync.native(fs.mkdtempSync(join(tmpdir(), 'rulz-fm-')))
  made.push(root)
  for (const letter of ['C', 'D']) fs.mkdirSync(join(root, letter))
  const real = nodeFileSystem()
  const at = (path: string): string => {
    const m = /^([A-Za-z]):\\(.*)$/.exec(path)
    if (!m) throw failure('ENOENT')
    return join(root, m[1].toUpperCase(), ...m[2].split('\\'))
  }
  const back = (path: string): string => {
    const [letter, ...rest] = relative(root, path).split(sep)
    return `${letter}:\\${rest.join('\\')}`
  }
  return {
    at,
    write: (path, content = path) => {
      fs.mkdirSync(dirname(at(path)), { recursive: true })
      fs.writeFileSync(at(path), content)
      return path
    },
    fs: {
      lstat: async (p) => real.lstat(at(p)),
      stat: async (p) => real.stat(at(p)),
      readdir: async (p) => real.readdir(at(p)),
      realpath: async (p) => back(await real.realpath(at(p))),
      mkdir: async (p) => real.mkdir(at(p)),
      rmdir: async (p) => real.rmdir(at(p)),
      unlink: async (p) => real.unlink(at(p)),
      rename: async (from, to) => real.rename(at(from), at(to)),
      link: async (from, to) => real.link(at(from), at(to)),
      copyFile: async (from, to) => real.copyFile(at(from), at(to)),
      open: async (p, flags) => real.open(at(p), flags),
      chmod: async (p, mode) => real.chmod(at(p), mode),
      utimes: async (p, accessed, modified) => real.utimes(at(p), accessed, modified),
      readFile: async (p) => real.readFile(at(p)),
      writeFile: async (p, data) => real.writeFile(at(p), data),
      space: async (p) => real.space(at(p))
    }
  }
}
