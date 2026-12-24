// The handler of run:screenshot: a picture of the open project's web page for the phone. The phone is not trusted: it gives
// only the project and which width it wants. Which page is opened comes from "Run my app" alone, the project must be one the
// phone may browse (projectFiles.ts), and the page may show no file from outside the project and none with a sensitive name.
import type { AppShot, AppShotView, RunState } from '@shared/types'
import { type PageReport, type PageTarget, pageTarget } from '../agent/pageCheck'
import { PageBusy, type PageGate } from './pageGate'
import { pageFileAllowed, type projectFileHandlers } from './projectFiles'

/** A picture bigger than this (before base64) is not sent. */
export const MAX_SHOT_BYTES = 2 * 1024 * 1024
/** The page's own size: a phone's width, or the window the agent's checks use. */
export const SHOT_SIZES: Record<AppShotView, { width: number; height: number }> = {
  phone: { width: 390, height: 844 },
  computer: { width: 1280, height: 800 }
}
const SHOT_WAIT_MS = 1500
const SHOT_LIMIT_MS = 30_000

export const RUN_FIRST = 'Run your app first, then look at it.'
export const NO_PAGE_YET = 'Your app is running, but it has not shown a web address, so there is no page to look at.'
export const NETWORK_PAGE = "This project is in a network folder, so a picture of its page can't be taken."
const SENSITIVE_PAGE = "Your app's page may hold keys or passwords, so it can't be shown on the phone."
const didNotOpen = (why: string): Error => new Error(`Your app's page did not open: ${why}`)
const FAILED = 'the picture could not be taken. Try again.'

export interface AppShotDeps {
  files: Pick<ReturnType<typeof projectFileHandlers>, 'root' | 'stillOpen'>
  /** What "Run my app" says about this project now; throws "That project is not open." for any other. */
  runState: (projectPath: string) => RunState
  /** The web page of the project the preview window shows or showed (never the phone's own choice). */
  previewPage?: (projectPath: string) => Promise<string | null>
  shot: PageGate['shot']
}

/** Why there is no picture, in plain words. The report's own texts are for the agent: they name addresses and full paths. */
function whyNot(r: PageReport): string | null {
  if (r.loadError) {
    if (/^ERR_(CONNECTION|ADDRESS|SOCKET|EMPTY_RESPONSE|TIMED_OUT)/.test(r.loadError)) return 'nothing answers at its address. Your app may still be starting.'
    if (r.loadError.startsWith('the address redirected')) return 'its address leads to a place outside your app.'
    const code = /^ERR_[A-Z_]+/.exec(r.loadError)?.[0]
    return `the computer could not load it${code ? ` (${code})` : ''}.`
  }
  if (r.crashed) {
    if (r.crashed.startsWith('check_page could not')) return 'the window for it could not be set up. Try again.'
    if (/took more than/.test(r.crashed)) return 'it took too long.'
    return 'it crashed or stopped answering.'
  }
  return r.screenshot ? null : FAILED
}

/** The page "Run my app" shows: the address of the app while it runs, or the web page it opened (in the preview window or the browser). */
async function shownPage(root: string, state: RunState, previewPage: () => Promise<string | null>): Promise<PageTarget> {
  // The address stays in the state after the app stopped, when another program may already answer there.
  const page = state.running ? state.url : (state.opened ?? (await previewPage()))
  if (!page) throw new Error(state.running ? NO_PAGE_YET : RUN_FIRST)
  const target = await pageTarget(root, page).catch(() => null)
  if (!target) throw didNotOpen("it isn't there any more.")
  // The file guard refuses every network path, also this project's own.
  if (/^file:/i.test(target.url) && /^[\\/]{2}/.test(root)) throw new Error(NETWORK_PAGE)
  if (/^file:/i.test(target.url) && !(await pageFileAllowed(root, target.url))) throw new Error(SENSITIVE_PAGE)
  return target
}

export function appShotHandler(deps: AppShotDeps) {
  return async (projectPath: unknown, wanted: unknown): Promise<AppShot> => {
    const view: AppShotView = wanted === 'phone' ? 'phone' : 'computer'
    const root = await deps.files.root(projectPath)
    const target = await shownPage(root, deps.runState(projectPath as string), async () => (await deps.previewPage?.(projectPath as string)) ?? null)
    const fromFile = /^file:/i.test(target.url)
    let report: PageReport
    try {
      report = await deps.shot(target, SHOT_WAIT_MS, {
        limitMs: SHOT_LIMIT_MS,
        screenshot: 'jpeg',
        size: SHOT_SIZES[view],
        // A page on a local server has no business with files at all.
        allowFile: async (url) => fromFile && (await pageFileAllowed(root, url))
      })
    } catch (e) {
      if (e instanceof PageBusy) throw e
      console.error('[run:screenshot]', e)
      throw didNotOpen(FAILED)
    }
    // Closed or switched meanwhile: said before anything about a page that went with it. Nothing below waits.
    deps.files.stillOpen(projectPath, root)
    const why = whyNot(report)
    if (why) throw didNotOpen(why)
    const shot = report.screenshot!
    // A picture with see-through parts is always a PNG (see encodeRaster).
    if (shot.mime !== 'image/jpeg') throw didNotOpen(FAILED)
    if (shot.bytes.length > MAX_SHOT_BYTES) throw new Error("The picture of your app's page is too big to send to the phone.")
    return { jpegBase64: shot.bytes.toString('base64'), width: shot.width, height: shot.height, view, takenAt: Date.now() }
  }
}
