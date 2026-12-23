// The LoRAs of this PC as files: what a rented card can be sent. They are found in the ComfyUI folders of the servers
// in the list (a Windows folder, or a WSL one over \\wsl.localhost) and in RulZ Model Library's index, so no ComfyUI has to run for it.
import { createHash } from 'node:crypto'
import { createReadStream, existsSync } from 'node:fs'
import { readdir, stat } from 'node:fs/promises'
import { isAbsolute, join, relative } from 'node:path'
import { DatabaseSync } from 'node:sqlite'
import type { ServerConfig } from '@shared/types'
import type { ComfyClient, ServerHandle } from './contracts'
import { modelsDirOf, rootKeyOf, toUncPath } from './integrations/wslFiles'
import { modelFile } from './validate'

/** What ComfyUI lists as a model file. */
const LORA_EXT = /\.(?:safetensors|sft|ckpt|pt|pt2|bin|pth|pkl)$/i
/** Deepest folder looked into, so a link that points back up cannot go on for ever. */
const MAX_DEPTH = 8

export interface LocalLoras {
  /** RentalDeps.localLora: the Windows path of a LoRA by the name a job uses, or null when this PC does not have it. */
  path(file: string): Promise<string | null>
  /** One stand-in server per ComfyUI folder of this PC that can be read: it lists the LoRAs of that folder, so the
   *  LoRA catalog can describe them while the real server is off. */
  folders(): Promise<ServerHandle[]>
}

export interface LocalLorasDeps {
  /** Every server of the list, also those that are off. */
  servers: () => ServerConfig[]
  /** modelLibraryIndexPath(appData); without it Model Library is not asked. */
  modelLibraryIndexPath?: string
  /** Replaceable for tests. */
  uncPath?: (distro: string, linuxPath: string) => string
}

/** A LoRA's name with forward slashes, or null when it is not a name inside the LoRA folder. */
function cleanName(file: string): string | null {
  try {
    const s = modelFile(file).replace(/\\/g, '/')
    // a colon would open another stream of a file on Windows
    return s.includes(':') || s.split('/').some((part) => part === '' || part === '.') ? null : s
  } catch {
    return null
  }
}

/** Throws when the path cannot be looked at: a WSL that does not answer is not a missing file. */
async function isFile(path: string): Promise<boolean> {
  try {
    return (await stat(path)).isFile()
  } catch (e) {
    const code = (e as NodeJS.ErrnoException).code
    if (code === 'ENOENT' || code === 'ENOTDIR') return false
    throw e
  }
}

/** Answers by the two files' paths, sizes and dates: a LoRA is asked about every few seconds while a job waits for it. */
const compared = new Map<string, boolean>()

/** Throws when one of them cannot be read: that is not an answer. */
async function sameContent(a: string, b: string): Promise<boolean> {
  const [x, y] = await Promise.all([stat(a), stat(b)])
  if (x.size !== y.size) return false
  const key = JSON.stringify([a, x.size, x.mtimeMs, b, y.mtimeMs])
  const known = compared.get(key)
  if (known !== undefined) return known
  const hash = async (path: string): Promise<string> => {
    const h = createHash('sha256')
    for await (const part of createReadStream(path)) h.update(part as Buffer)
    return h.digest('hex')
  }
  // LoRAs of one kind are often equally large
  const same = (await hash(a)) === (await hash(b))
  if (compared.size >= 500) compared.clear()
  compared.set(key, same)
  return same
}

async function namesIn(dir: string, prefix = '', depth = 0): Promise<string[]> {
  const out: string[] = []
  for (const e of await readdir(dir, { withFileTypes: true })) {
    const full = join(dir, e.name)
    const name = `${prefix}${e.name}`
    const what = e.isSymbolicLink() ? await stat(full).catch(() => undefined) : e
    if (what?.isDirectory()) {
      if (e.name !== '.git' && depth < MAX_DEPTH) out.push(...(await namesIn(full, `${name}/`, depth + 1).catch(() => [])))
    } else if (what?.isFile() && LORA_EXT.test(e.name)) out.push(name)
  }
  return out
}

interface IndexRow {
  side: unknown
  path: unknown
  size: unknown
  sha256: unknown
}

/** Files of Model Library's index that lie at '<...>/loras/<name>'. Nothing for a missing, locked or other index. */
function indexed(indexPath: string, name: string): IndexRow[] {
  if (!existsSync(indexPath)) return []
  let db: DatabaseSync | undefined
  try {
    db = new DatabaseSync(indexPath, { readOnly: true })
    db.exec('PRAGMA busy_timeout = 1000')
    const tail = `/loras/${name}`
    // compared, not LIKE: an underscore in a name is no wildcard
    return db
      .prepare("SELECT side, path, size, sha256 FROM files WHERE substr(replace(path, '\\', '/'), -length(?)) = ?")
      .all(tail, tail) as unknown as IndexRow[]
  } catch {
    return []
  } finally {
    try {
      db?.close()
    } catch {
      /* already closed */
    }
  }
}

export function createLocalLoras(deps: LocalLorasDeps): LocalLoras {
  const unc = deps.uncPath ?? toUncPath

  /** The servers of this PC with a ComfyUI folder Studio knows (Windows or WSL), one per folder. `distro` is set for a
   *  WSL folder only. */
  function installs(): { config: ServerConfig; distro?: string; dir: string }[] {
    const out: { config: ServerConfig; distro?: string; dir: string }[] = []
    const seen = new Set<string>()
    for (const config of deps.servers()) {
      if (config.source === 'rental') continue
      const dir = modelsDirOf(config, 'loras', unc)
      const key = rootKeyOf(config)
      if (!dir || !key || seen.has(key)) continue
      seen.add(key)
      out.push({ config, distro: config.comfyRoot ? undefined : config.wslDistro, dir })
    }
    return out
  }

  return {
    async path(file) {
      const name = cleanName(file)
      if (!name) return null
      const here = installs()
      let found: string | null = null
      // a place that does not answer (a WSL that was removed says "unknown error") does not hide a copy found elsewhere
      const unread: unknown[] = []
      const there = (p: string): Promise<boolean> => isFile(p).catch((e: unknown) => (unread.push(e), false))
      for (const { dir } of here) {
        const full = join(dir, name)
        const rel = relative(dir, full)
        if (rel === '' || rel.startsWith('..') || isAbsolute(rel)) continue
        if (!(await there(full))) continue
        // two different files of that name: sending the wrong one would go unnoticed, so neither is taken
        if (found && !(await sameContent(found, full))) return null
        found ??= full
      }
      if (found) return found
      const none = (): null => {
        if (unread.length) throw unread[0]
        return null
      }
      if (!deps.modelLibraryIndexPath) return none()
      const rows = indexed(deps.modelLibraryIndexPath, name)
      const same = new Set(rows.map((r) => (typeof r.sha256 === 'string' && r.sha256 ? r.sha256 : `${String(r.size)} bytes`)))
      if (same.size > 1) return null
      for (const r of rows) {
        if (typeof r.path !== 'string') continue
        const distros = [...new Set(here.map((o) => o.distro).filter((d): d is string => !!d))]
        const paths = r.side === 'wsl' ? distros.map((d) => unc(d, r.path as string)) : r.side === 'win' ? [r.path] : []
        for (const p of paths) {
          if (!(await there(p))) continue
          if (rows.every((x) => typeof x.sha256 === 'string' && x.sha256)) return p
          // the index does not know every file's checksum: the files themselves are compared
          if (found && !(await sameContent(found, p))) return null
          found ??= p
        }
      }
      return found ?? none()
    },

    async folders() {
      const out: ServerHandle[] = []
      for (const { config, dir } of installs()) {
        let names: string[]
        try {
          names = (await namesIn(dir)).sort((a, b) => a.localeCompare(b))
        } catch {
          continue // that distro cannot be read now
        }
        // the catalog asks a server only for these two; the notes are read from the file itself
        const client: Pick<ComfyClient, 'listModels' | 'viewMetadata'> = {
          listModels: async (folder) => (folder === 'loras' ? names : []),
          viewMetadata: async () => null
        }
        out.push({ config, client: client as ComfyClient })
      }
      return out
    }
  }
}
