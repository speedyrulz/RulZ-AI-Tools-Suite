import { randomUUID } from 'node:crypto'
import { lstat, realpath } from 'node:fs/promises'
import { dirname } from 'node:path'
import {
  cacheFolders,
  canonPath,
  cleanupVerdict,
  leftoverPaths,
  type CleanupContext,
  type CleanupItem,
  type CleanupList,
  type CleanupResult,
  type KeptFolder
} from '@shared/maintenance'
import { folderSize } from './diskUse'

// Clean up moves two kinds of folder to the Recycle Bin, nothing else: the ".rulz-new" folder the launcher leaves next to
// an app it installed, and the pip cache. A ".rulz-old" is only listed (it can be the only copy of an app, or hold its old
// models and outputs). The rule is cleanupVerdict (shared/maintenance.ts); this file adds the look at the disk and the
// confirm record: the list the user confirmed is the list that is moved, and only while the folders are the same ones.

/** How long a confirmed list stays valid. */
export const CONFIRM_TTL_MS = 10 * 60_000

type FolderState = 'folder' | 'link' | 'file' | 'gone' | 'error'

interface Identity {
  state: FolderState
  /** device and file id as text: the same folder gives the same pair. */
  key: string
}

async function look(path: string): Promise<Identity> {
  try {
    const st = await lstat(path, { bigint: true })
    const state: FolderState = st.isSymbolicLink() ? 'link' : st.isDirectory() ? 'folder' : 'file'
    return { state, key: `${st.dev}:${st.ino}` }
  } catch (e) {
    return { state: (e as NodeJS.ErrnoException).code === 'ENOENT' ? 'gone' : 'error', key: '' }
  }
}

export interface CleanupDeps {
  /** shell.trashItem: the Recycle Bin, never a delete. */
  trash: (path: string) => Promise<void>
  realpath?: (path: string) => Promise<string>
  now?: () => number
}

interface Record_ {
  path: string
  key: string
}

/**
 * No link anywhere above the folder: the real path of its parent must be the parent as written. A junction in the chain
 * could make "D:\Apps\X.rulz-new" a folder of another drive or app.
 */
export async function parentIsPlain(path: string, real: (p: string) => Promise<string> = realpath): Promise<boolean> {
  const parent = dirname(path)
  try {
    return canonPath(await real(parent)) === canonPath(parent)
  } catch {
    return false
  }
}

/** The lists shown to the user, and the single-use records that bind a confirmation to what is moved. */
export class CleanupSession {
  private confirms = new Map<string, { expires: number; items: Map<string, Record_> }>()

  constructor(private readonly deps: CleanupDeps) {}

  private now(): number {
    return (this.deps.now ?? Date.now)()
  }

  /** What Clean up would move now and what it only shows. Folders that are links, or behind a link, are left out. */
  async list(ctx: CleanupContext, env: Record<string, string | undefined>, home: string, names: (appId: string) => string): Promise<CleanupList> {
    this.confirms.clear()
    const real = this.deps.realpath ?? realpath
    const kept: KeptFolder[] = []
    const items: CleanupItem[] = []
    const records = new Map<string, Record_>()
    const blocked = ctx.anyBusy()

    for (const install of ctx.installs) {
      for (const c of leftoverPaths(install)) {
        const id = await look(c.path)
        if (id.state !== 'folder') continue
        if (c.kind === 'old') {
          kept.push({
            path: c.path,
            appId: install.appId,
            label: `${names(install.appId)}: a previous version kept during an update`,
            bytes: await folderSize(c.path)
          })
          continue
        }
        if (blocked || !cleanupVerdict(c.path, ctx).ok || !(await parentIsPlain(c.path, real))) continue
        const item: CleanupItem = {
          id: randomUUID(),
          path: c.path,
          kind: 'new',
          appId: install.appId,
          label: `${names(install.appId)}: a half-unpacked new version from an update`,
          bytes: await folderSize(c.path)
        }
        items.push(item)
        records.set(item.id, { path: c.path, key: id.key })
      }
    }
    const pip = cacheFolders(env, home).find((c) => c.id === 'pip')
    if (pip && !blocked) {
      const id = await look(pip.path)
      if (id.state === 'folder' && cleanupVerdict(pip.path, ctx).ok && (await parentIsPlain(pip.path, real))) {
        const item: CleanupItem = {
          id: randomUUID(),
          path: pip.path,
          kind: 'pip',
          appId: null,
          label: 'pip cache (downloaded packages; pip fetches them again when needed)',
          bytes: await folderSize(pip.path)
        }
        items.push(item)
        records.set(item.id, { path: pip.path, key: id.key })
      }
    }
    let confirmId: string | null = null
    if (items.length) {
      confirmId = randomUUID()
      this.confirms.set(confirmId, { expires: this.now() + CONFIRM_TTL_MS, items: records })
    }
    return { confirmId, items, kept, blocked }
  }

  /**
   * Moves the chosen items of a list. The confirmation is used up by this call. Each item is checked again right before
   * its move: it must be on the list, the list must not have expired, the rule must still allow it, no link may be in
   * its path, and it must be the same folder (device and file id) as when it was listed. One failing does not stop the
   * others. The caller holds the launcher's cleanup lock for the whole call.
   */
  async run(confirmId: string, ids: readonly string[], ctx: CleanupContext): Promise<CleanupResult> {
    const result: CleanupResult = { moved: [], failed: [] }
    const confirm = this.confirms.get(confirmId)
    this.confirms.delete(confirmId)
    const real = this.deps.realpath ?? realpath
    const seen = new Set<string>()
    for (const id of Array.isArray(ids) ? ids : []) {
      if (typeof id !== 'string' || seen.has(id)) continue
      seen.add(id)
      const rec = confirm?.items.get(id)
      if (!confirm || this.now() > confirm.expires) {
        result.failed.push({ path: rec?.path ?? id, reason: 'The list you confirmed has expired: open Clean up again' })
        continue
      }
      if (!rec) {
        result.failed.push({ path: id, reason: 'It was not on the list you confirmed' })
        continue
      }
      const verdict = cleanupVerdict(rec.path, ctx)
      if (!verdict.ok) {
        result.failed.push({ path: rec.path, reason: verdict.reason })
        continue
      }
      if (!(await parentIsPlain(rec.path, real))) {
        result.failed.push({ path: rec.path, reason: 'A link lies in its path' })
        continue
      }
      const now = await look(rec.path)
      if (now.state !== 'folder') {
        const reason = now.state === 'link' ? 'It is a link, and links are never moved' : now.state === 'gone' ? 'It is already gone' : now.state === 'file' ? 'It is a file, not a folder' : "Couldn't look at it"
        result.failed.push({ path: rec.path, reason })
        continue
      }
      if (now.key !== rec.key) {
        result.failed.push({ path: rec.path, reason: 'It is not the same folder that was listed' })
        continue
      }
      try {
        await this.deps.trash(rec.path)
        result.moved.push(rec.path)
      } catch (e) {
        result.failed.push({ path: rec.path, reason: e instanceof Error ? e.message : String(e) })
      }
    }
    return result
  }
}

