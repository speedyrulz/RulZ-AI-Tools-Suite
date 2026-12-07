import { readFileSync, writeFileSync } from 'node:fs'
import type { JumpListCategory, JumpListItem } from 'electron'
import { jumpListGroups, cleanRemovedIds, type JumpListGroup } from '@shared/jumpList'
import { launchIdInArgs } from '@shared/launchRequest'
import type { AppView } from '@shared/types'
import { quoteArg } from './process'

// No runtime import of electron here: the jump list calls come in as functions, so tests can load this file.

/** The installed launcher's AppUserModelID: the jump list Windows shows on its pinned taskbar icon belongs to it. */
export const LAUNCHER_AUMID = 'com.rulz.aitoolssuite'
/** Windows leaves out an item whose description is longer than 260 characters. */
const DESCRIPTION_MAX = 259
const DEBOUNCE_MS = 500

/**
 * - real: the installed launcher on its normal profile sets the owner's jump list.
 * - test: a run with `--user-data-dir=<folder>` and RULZ_JUMPLIST_TEST_AUMID sets the list of that other AppUserModelID.
 * - preview: any other run (dev, or a throwaway profile) only writes what it would set to jumplist-preview.json, so it
 *   can never put a test's apps into the owner's list.
 * - off: `--user-data-dir` without a folder Chromium takes (a bare switch, or the folder after a space): the run may
 *   be on the owner's own profile, so nothing is set and nothing is written.
 */
export type JumpListMode = 'real' | 'test' | 'preview' | 'off'

/** A usable test AppUserModelID, or null (empty, odd characters, or the launcher's own). */
export function cleanTestAumid(value: unknown): string | null {
  if (typeof value !== 'string') return null
  const v = value.trim()
  if (!/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(v)) return null
  return v.toLowerCase() === LAUNCHER_AUMID ? null : v
}

/** True when a command line has a `--user-data-dir` switch in any form (with a folder or not). */
export function hasUserDataDir(argv: readonly string[]): boolean {
  return argv.some((a) => typeof a === 'string' && /^--user-data-dir(=|$)/i.test(a))
}

/**
 * Which mode this run is in, and the AppUserModelID it uses. `userDataDirGiven`: the switch is there in any form;
 * `userDataDirValue`: the folder Chromium takes from it (app.commandLine.getSwitchValue), empty when none.
 */
export function jumpListMode(o: {
  packaged: boolean
  userDataDirGiven: boolean
  userDataDirValue: string
  testAumid: unknown
}): { mode: JumpListMode; aumid: string } {
  const ownProfile = typeof o.userDataDirValue === 'string' && o.userDataDirValue.trim() !== ''
  if (ownProfile) {
    const test = cleanTestAumid(o.testAumid)
    return test ? { mode: 'test', aumid: test } : { mode: 'preview', aumid: LAUNCHER_AUMID }
  }
  if (o.userDataDirGiven) return { mode: 'off', aumid: LAUNCHER_AUMID }
  return { mode: o.packaged ? 'real' : 'preview', aumid: LAUNCHER_AUMID }
}

/**
 * What goes before `--rulz-launch=<id>` in each item's arguments, quoted as CommandLineToArgvW reads it back: a dev
 * run's app folder (its program is electron.exe), and a test run's profile folder, so its items never start the
 * owner's launcher. Empty for the installed launcher.
 */
export function jumpListArgsPrefix(o: { appPath: string | null; userDataDir: string | null }): string {
  const parts: string[] = []
  if (o.appPath) parts.push(quoteArg(o.appPath))
  if (o.userDataDir) parts.push(quoteArg(`--user-data-dir=${o.userDataDir}`))
  return parts.map((a) => `${a} `).join('')
}

/** One item: starts the app through the launcher's own program. */
export function jumpListItem(
  view: AppView,
  o: { program: string; argsPrefix: string; iconPath: string }
): JumpListItem {
  const description = view.app.tagline.length > DESCRIPTION_MAX ? view.app.tagline.slice(0, DESCRIPTION_MAX) : view.app.tagline
  return {
    type: 'task',
    program: o.program,
    args: `${o.argsPrefix}--rulz-launch=${view.app.id}`,
    title: view.app.name,
    description,
    iconPath: o.iconPath,
    iconIndex: 0
  }
}

/** The custom categories for `groups`, or null (the standard list) when there are none. */
export function jumpListCategories(
  groups: JumpListGroup[],
  item: (id: string) => JumpListItem | null
): JumpListCategory[] | null {
  const categories: JumpListCategory[] = []
  for (const g of groups) {
    const items = g.ids.map(item).filter((i): i is JumpListItem => !!i)
    if (items.length) categories.push({ type: 'custom', name: g.name, items })
  }
  return categories.length ? categories : null
}

/** The same items in one Tasks category, for when Windows refuses custom categories (a privacy setting or policy). */
export function tasksFallback(categories: JumpListCategory[]): JumpListCategory[] {
  return [{ type: 'tasks', items: categories.flatMap((c) => c.items ?? []) }]
}

export interface JumpListOptions {
  mode: JumpListMode
  /** The views and saved order to build from. */
  source(): { views: AppView[]; installedOrder?: string[] }
  /** The item for an app, or null for one that cannot be listed. */
  item(view: AppView): JumpListItem | null
  /** app.setJumpList. Never called in preview mode. */
  setJumpList(categories: JumpListCategory[] | null): string
  /** The `args` of the items the user removed from the list (app.getJumpListSettings). Never called in preview mode. */
  removedArgs(): unknown[]
  /** jumplist-removed.json: the apps the user removed, kept out until the launch history is cleared. */
  removedFile: string
  /** jumplist-preview.json: what the list holds (written in preview and test mode). */
  previewFile: string
  /** jumplist-result.json: what setJumpList answered (test mode). */
  resultFile: string
  log(message: string): void
  writeFile?(path: string, text: string): void
  readFile?(path: string): string
  delayMs?: number
}

/**
 * Keeps the taskbar jump list in step with the installed apps, the launch history and the saved order. Every call is
 * safe: nothing here throws, so it can never stop a start.
 */
export class JumpList {
  private removed: string[] = []
  private timer: ReturnType<typeof setTimeout> | null = null
  /** What was set last (JSON), so an unchanged list is not set again. */
  private last: string | null = null
  /** The history was cleared and no set has gone through since (see clearRemoved). */
  private cleared = false
  private readonly write: (path: string, text: string) => void
  private readonly read: (path: string) => string

  constructor(private readonly o: JumpListOptions) {
    this.write = o.writeFile ?? ((path, text) => writeFileSync(path, text, 'utf8'))
    this.read = o.readFile ?? ((path) => readFileSync(path, 'utf8'))
    try {
      this.removed = cleanRemovedIds(JSON.parse(this.read(o.removedFile)))
    } catch {
      // No file yet, or one that is not a list: nothing removed.
      this.removed = []
    }
  }

  /** The apps kept out of the list (a copy). */
  removedIds(): string[] {
    return [...this.removed]
  }

  /** Builds and sets the list a short while from now; calls meanwhile are joined. */
  schedule(): void {
    if (this.timer) clearTimeout(this.timer)
    this.timer = setTimeout(() => {
      this.timer = null
      this.update()
    }, this.o.delayMs ?? DEBOUNCE_MS)
  }

  /** Sets the list now if an update is waiting (before a quit: a start just made must be in Recently used). */
  flush(): void {
    if (!this.timer) return
    clearTimeout(this.timer)
    this.timer = null
    this.update()
  }

  /** Builds and sets the list now. */
  update(): void {
    try {
      this.apply()
    } catch (e) {
      this.log(`Jump list not updated: ${e instanceof Error ? e.message : String(e)}`)
    }
  }

  /**
   * The launch history was cleared: the apps removed from the list come back. Windows may still report some removals
   * it has not seen a successful set since; those are left out of the next set only (not saved), and once that set
   * went through the list is set again with them.
   */
  clearRemoved(): void {
    this.removed = []
    this.cleared = true
    // Set again even if the list looks the same.
    this.last = null
    try {
      this.write(this.o.removedFile, '[]')
    } catch (e) {
      this.log(`Couldn't write ${this.o.removedFile}: ${e instanceof Error ? e.message : String(e)}`)
    }
  }

  private log(message: string): void {
    try {
      this.o.log(message)
    } catch {
      // Nothing to do.
    }
  }

  private apply(again = true): void {
    const mode = this.o.mode
    if (mode === 'off') return
    const transient = mode === 'preview' ? [] : this.noteRemoved()
    const { views, installedOrder } = this.o.source()
    const byId = new Map(views.map((v) => [v.app.id, v]))
    const groups = jumpListGroups(views, installedOrder, [...this.removed, ...transient])
    const categories = jumpListCategories(groups, (id) => {
      const view = byId.get(id)
      return view ? this.o.item(view) : null
    })
    const key = JSON.stringify(categories)
    if (key === this.last) return
    if (mode === 'preview') {
      this.write(this.o.previewFile, JSON.stringify({ mode, categories }, null, 2))
      this.last = key
      return
    }
    const result = this.o.setJumpList(categories)
    let fallback: string | null = null
    if (result === 'customCategoryAccessDeniedError' && categories) fallback = this.o.setJumpList(tasksFallback(categories))
    if (mode === 'test') {
      this.write(this.o.previewFile, JSON.stringify({ mode, categories }, null, 2))
      this.write(this.o.resultFile, JSON.stringify({ result, fallback }, null, 2))
    }
    if ((fallback ?? result) !== 'ok') {
      this.log(`setJumpList answered ${result}${fallback ? `, then ${fallback} for the Tasks list` : ''}`)
      return
    }
    this.last = key
    if (!this.cleared) return
    this.cleared = false
    // Windows has now had a successful set, so the apps it still reported after the clear may be listed again.
    if (transient.length && again) this.apply(false)
  }

  /**
   * Windows reports the items the user removed only until the next successful set, so they are saved before it:
   * they stay out until the launch history is cleared (Windows drops a whole group that holds a removed item).
   * After a clear, until the next successful set, they are not saved: returned to be left out of that one set only.
   */
  private noteRemoved(): string[] {
    let args: unknown[]
    try {
      args = this.o.removedArgs()
    } catch (e) {
      this.log(`Couldn't read the jump list settings: ${e instanceof Error ? e.message : String(e)}`)
      return []
    }
    const fresh: string[] = []
    for (const a of Array.isArray(args) ? args : []) {
      const id = launchIdInArgs(a)
      if (id && !this.removed.includes(id) && !fresh.includes(id)) fresh.push(id)
    }
    if (!fresh.length || this.cleared) return fresh
    this.removed = [...this.removed, ...fresh]
    try {
      this.write(this.o.removedFile, JSON.stringify(this.removed))
    } catch (e) {
      this.log(`Couldn't write ${this.o.removedFile}: ${e instanceof Error ? e.message : String(e)}`)
    }
    return []
  }
}
