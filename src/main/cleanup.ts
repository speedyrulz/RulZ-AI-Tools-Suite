import { randomUUID } from 'node:crypto'
import { lstat, realpath } from 'node:fs/promises'
import { dirname } from 'node:path'
import {
  cacheFolders,
  canonPath,
  cleanupVerdict,
  JOBS_RUNNING,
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
/** How long one look at the disk (a realpath, an lstat, the install snapshot) may take while the cleanup lock is held. */
export const STEP_MS = 10_000

/** A look at the disk that did not answer in time. */
export class StepTimeout extends Error {
  constructor() {
    super('The disk did not answer in time')
  }
}

/** Gives the step's answer, or rejects with StepTimeout after `ms`. */
export function within<T>(step: Promise<T>, ms: number): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined
  return Promise.race([
    step,
    new Promise<never>((_, reject) => {
      timer = setTimeout(() => reject(new StepTimeout()), ms)
    })
  ]).finally(() => clearTimeout(timer))
}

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
  /** The limit of one look at the disk (tests make it short). */
  stepMs?: number
  /** Why a running workflow keeps this app's folders as they are (flow.ts `blocks`), or null. */
  blocks?: (appId: string) => Promise<string | null>
}

interface Record_ {
  path: string
  key: string
  /** The app the folder belongs to; null for the pip cache, which is no app's. */
  appId: string | null
}

/**
 * No link anywhere above the folder: the real path of its parent must be the parent as written. A junction in the chain
 * could make "D:\Apps\X.rulz-new" a folder of another drive or app.
 */
export async function parentState(path: string, real: (p: string) => Promise<string> = realpath): Promise<'plain' | 'link' | 'error'> {
  const parent = dirname(path)
  try {
    return canonPath(await real(parent)) === canonPath(parent) ? 'plain' : 'link'
  } catch (e) {
    // Fails closed: a parent that can't be resolved (for any reason, a missing one included) is not plain.
    if (e instanceof StepTimeout) throw e
    return 'error'
  }
}

export async function parentIsPlain(path: string, real: (p: string) => Promise<string> = realpath): Promise<boolean> {
  return (await parentState(path, real)) === 'plain'
}

/** The lists shown to the user, and the single-use records that bind a confirmation to what is moved. */
export class CleanupSession {
  private confirms = new Map<string, { expires: number; items: Map<string, Record_> }>()

  constructor(private readonly deps: CleanupDeps) {}

  private now(): number {
    return (this.deps.now ?? Date.now)()
  }

  /** What Clean up would move now and what it only shows. Folders that are links, or behind a link, are left out. */
  private ms(): number {
    return this.deps.stepMs ?? STEP_MS
  }

  async list(ctx: CleanupContext, env: Record<string, string | undefined>, home: string, names: (appId: string) => string): Promise<CleanupList> {
    this.confirms.clear()
    const real = (p: string): Promise<string> => within((this.deps.realpath ?? realpath)(p), this.ms())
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
        records.set(item.id, { path: c.path, key: id.key, appId: install.appId })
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
        records.set(item.id, { path: pip.path, key: id.key, appId: null })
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
   * Moves the chosen items of a list. The confirmation is used up by this call. Before EACH move the install snapshot is
   * taken again (`snapshot`) and everything is checked against it: the item must be on the list, the list must not have
   * expired, the rule (with the overlap of any known install, found ones and real paths included) must still allow it, no
   * link may be in its path, and it must be the same folder (device and file id) as when it was listed. Every look at the
   * disk has a time limit; one that fails to answer, or a snapshot that cannot be made, stops the cleanup before the next
   * move and says what was and was not moved. A move already started is awaited. One folder failing its own check does
   * not stop the others. The caller holds the launcher's cleanup lock for the whole call.
   */
  async run(confirmId: string, ids: readonly string[], snapshot: () => Promise<CleanupContext>): Promise<CleanupResult> {
    const result: CleanupResult = { moved: [], failed: [] }
    const confirm = this.confirms.get(confirmId)
    this.confirms.delete(confirmId)
    if (!confirm) {
      result.error = 'That list is no longer valid: open Clean up again'
      return result
    }
    if (this.now() > confirm.expires) {
      result.error = 'The list you confirmed has expired (after 10 minutes): open Clean up again'
      return result
    }
    const real = (p: string): Promise<string> => within((this.deps.realpath ?? realpath)(p), this.ms())
    const wanted: string[] = []
    for (const id of Array.isArray(ids) ? ids : []) if (typeof id === 'string' && !wanted.includes(id)) wanted.push(id)
    let unlisted = 0
    const queue: { id: string; rec: Record_ }[] = []
    for (const id of wanted) {
      const rec = confirm.items.get(id)
      if (rec) queue.push({ id, rec })
      else unlisted++
    }
    if (unlisted) result.notes = [`${unlisted} ${unlisted === 1 ? 'item was' : 'items were'} not on the list you confirmed and left alone`]

    for (let n = 0; n < queue.length; n++) {
      const { rec } = queue[n]
      const stop = (message: string): CleanupResult => {
        // Nothing more moves. `error` says only what went wrong; what was moved is in `moved`, and the rest is listed by path.
        result.error = message
        if (result.moved.length) for (const left of queue.slice(n)) result.failed.push({ path: left.rec.path, reason: `Not moved: ${message}` })
        return result
      }
      const expired = (): boolean => this.now() > confirm.expires
      if (expired()) return stop('The list you confirmed has expired (after 10 minutes)')
      try {
        const ctx = await within(snapshot(), this.ms())
        const verdict = cleanupVerdict(rec.path, ctx)
        if (!verdict.ok) {
          // A job that started since the list was made refuses the whole cleanup, not each folder.
          if (verdict.reason === JOBS_RUNNING) return stop(verdict.reason)
          result.failed.push({ path: rec.path, reason: verdict.reason })
          continue
        }
        const parent = await parentState(rec.path, real)
        if (parent !== 'plain') {
          result.failed.push({ path: rec.path, reason: parent === 'link' ? 'A link lies in its path' : "Couldn't check where its parent folder really is" })
          continue
        }
        const now = await within(look(rec.path), this.ms())
        if (now.state !== 'folder') {
          const reason = now.state === 'link' ? 'It is a link, and links are never moved' : now.state === 'gone' ? 'It is already gone' : now.state === 'file' ? 'It is a file, not a folder' : "Couldn't look at it"
          result.failed.push({ path: rec.path, reason })
          continue
        }
        if (now.key !== rec.key) {
          result.failed.push({ path: rec.path, reason: 'It is not the same folder that was listed' })
          continue
        }
        // Last before the move, while the cleanup lock keeps a workflow from starting (flow.ts isHeld).
        const blocked = rec.appId && this.deps.blocks ? await within(this.deps.blocks(rec.appId), this.ms()) : null
        if (blocked) {
          result.failed.push({ path: rec.path, reason: blocked })
          continue
        }
      } catch (e) {
        return stop(e instanceof StepTimeout ? 'The disk did not answer in time, so Clean up stopped' : e instanceof Error ? e.message : String(e))
      }
      // The list may have run out during the checks above or an earlier, slow move.
      if (expired()) return stop('The list you confirmed has expired (after 10 minutes)')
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
