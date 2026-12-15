import { lstat } from 'node:fs/promises'
import { cacheFolders, cleanupVerdict, leftoverPaths, type CleanupContext, type CleanupItem, type CleanupResult } from '@shared/maintenance'
import { folderSize } from './diskUse'

// Clean up moves two kinds of folder to the Recycle Bin, nothing else: the launcher's own ".rulz-old" and ".rulz-new"
// folders next to a launcher-made install, and the pip cache. The rule is cleanupVerdict (shared/maintenance.ts); this
// file adds the look at the disk (is it a real folder, not a link) and the move itself.

/** A real folder: not a file, and not a symlink or junction (a link could lead anywhere, and moving it would move its target's name). */
async function realFolder(path: string): Promise<'folder' | 'link' | 'file' | 'gone' | 'error'> {
  try {
    const st = await lstat(path)
    if (st.isSymbolicLink()) return 'link'
    return st.isDirectory() ? 'folder' : 'file'
  } catch (e) {
    return (e as NodeJS.ErrnoException).code === 'ENOENT' ? 'gone' : 'error'
  }
}

/** Every folder Clean up would move now, with its size: what the confirm lists. Folders that are links or not there are left out. */
export async function listCleanup(
  ctx: CleanupContext,
  env: Record<string, string | undefined>,
  home: string,
  names: (appId: string) => string
): Promise<CleanupItem[]> {
  const out: CleanupItem[] = []
  for (const install of ctx.installs) {
    for (const c of leftoverPaths(install)) {
      if (!cleanupVerdict(c.path, ctx).ok) continue
      if ((await realFolder(c.path)) !== 'folder') continue
      out.push({
        path: c.path,
        kind: c.kind,
        appId: install.appId,
        label: `${names(install.appId)}: ${c.kind === 'old' ? 'the previous version kept during an update' : 'a half-unpacked new version'}`,
        bytes: await folderSize(c.path)
      })
    }
  }
  const pip = cacheFolders(env, home).find((c) => c.id === 'pip')
  if (pip && cleanupVerdict(pip.path, ctx).ok && (await realFolder(pip.path)) === 'folder') {
    out.push({ path: pip.path, kind: 'pip', appId: null, label: 'pip cache (downloaded packages; pip fetches them again when needed)', bytes: await folderSize(pip.path) })
  }
  return out
}

export interface CleanupDeps {
  /** shell.trashItem: the Recycle Bin, never a delete. */
  trash: (path: string) => Promise<void>
}

/**
 * Moves the given folders to the Recycle Bin. Each one is checked again right before its move: it must still match the
 * rule (a job may have started since the list was made) and must still be a real folder, not a link. One failing does
 * not stop the others.
 */
export async function runCleanup(paths: readonly string[], ctx: CleanupContext, deps: CleanupDeps): Promise<CleanupResult> {
  const result: CleanupResult = { moved: [], failed: [] }
  const seen = new Set<string>()
  for (const path of paths) {
    if (typeof path !== 'string' || seen.has(path.toLowerCase())) continue
    seen.add(path.toLowerCase())
    const verdict = cleanupVerdict(path, ctx)
    if (!verdict.ok) {
      result.failed.push({ path, reason: verdict.reason })
      continue
    }
    const kind = await realFolder(path)
    if (kind !== 'folder') {
      const reason =
        kind === 'link' ? 'It is a link, and links are never moved' : kind === 'gone' ? 'It is already gone' : kind === 'file' ? 'It is a file, not a folder' : "Couldn't look at it"
      result.failed.push({ path, reason })
      continue
    }
    try {
      await deps.trash(path)
      result.moved.push(path)
    } catch (e) {
      result.failed.push({ path, reason: e instanceof Error ? e.message : String(e) })
    }
  }
  return result
}
