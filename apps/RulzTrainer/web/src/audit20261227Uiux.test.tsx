// @vitest-environment happy-dom
// The UI/UX audit of 2026-12-27: where the keyboard focus goes in dialogs, menus and the first-run guide, the question
// before an instance is stopped, tick rows whose text can be clicked, and tooltips on icon buttons.
import { act, createElement, Fragment, useState, type ReactNode } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { ComfyFolderForm } from './ComfyFolder'
import { DatasetPage } from './DatasetPage'
import { AddFleetDialog } from './FleetDialogs'
import { FirstRun } from './FirstRun'
import { FIRST_RUN_KEY } from './firstRunModel'
import { ClearQueueDialog, QueueAgainDialog, RenameDialog } from './RunDialogs'
import { SettingsPage, forgetSettingsKeep } from './SettingsPage'
import { ConfigMenu, RecipeDialog } from './TrainConfigMenu'
import { Dialog, PopMenu } from './ui'

const calls = vi.hoisted(() => ({ save: [] as boolean[], recipe: [] as boolean[] }))
const taken = { ok: false, status: 409, code: 'exists', message: 'It exists. Replace it?', body: { message: 'It exists. Replace it?' } }
vi.mock('./trainActions', async (orig) => {
  const m = await orig<typeof import('./trainActions')>()
  return { ...m, configCalls: { ...m.configCalls, save: async (_p: string, again: boolean) => { calls.save.push(again); return taken } } }
})
vi.mock('./guideCalls', async (orig) => ({ ...(await orig<typeof import('./guideCalls')>()), saveRecipe: async (_n: string, again: boolean) => { calls.recipe.push(again); return taken } }))
vi.mock('./trainCtx', async (orig) => ({ ...(await orig<typeof import('./trainCtx')>()), useTrain: () => ({ draft: { rev: 1, undo: null, guide: null }, layout: { labels: new Map() }, options: null }) }))

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

let root: Root | null = null
let sent: { method: string; path: string; body: unknown }[] = []
let answers: Record<string, unknown> = {}

const flush = () => act(async () => { for (let i = 0; i < 40; i++) await Promise.resolve() })
const mount = async (el: ReactNode) => {
  const host = document.createElement('div')
  document.body.appendChild(host)
  root = createRoot(host)
  await act(async () => { root!.render(el) })
  await flush()
}
const active = () => (document.activeElement?.getAttribute('aria-label') ?? document.activeElement?.textContent ?? '').trim()
const button = (name: string): HTMLButtonElement => {
  const b = [...document.querySelectorAll<HTMLButtonElement>('button')].find((x) => x.textContent?.trim() === name || x.getAttribute('aria-label') === name)
  if (!b) throw new Error(`no button ${name}`)
  return b
}
/** A press as the browser does it for Enter: the focused button gets the click. */
const press = async (el: HTMLElement) => { await act(async () => { el.focus(); el.click() }); await flush() }
const enter = async () => {
  const el = document.activeElement as HTMLElement
  await act(async () => {
    const go = el.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true }))
    if (go && el.tagName === 'BUTTON') el.click()
  })
  await flush()
}
const escape = async () => { await act(async () => { document.activeElement!.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true })) }); await flush() }
const type = async (el: HTMLInputElement, v: string) => {
  await act(async () => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(el, v)
    el.dispatchEvent(new Event('input', { bubbles: true }))
  })
  await flush()
}

beforeEach(() => {
  sent = []
  answers = {}
  calls.save.length = 0
  calls.recipe.length = 0
  localStorage.clear()
  forgetSettingsKeep()
  vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
    const path = String(url).split('?')[0]
    const method = init?.method ?? 'GET'
    if (method !== 'GET' && path !== '/api/v1/models/checklist') sent.push({ method, path, body: init?.body ? JSON.parse(String(init.body)) : undefined })
    const body = answers[path] ?? {}
    return { ok: true, status: 200, text: async () => JSON.stringify(body), headers: new Headers() } as Response
  })
})
afterEach(async () => {
  if (root) await act(async () => { root!.unmount() })
  root = null
  document.body.innerHTML = ''
  localStorage.clear()
  vi.unstubAllGlobals()
})

const foot = (off: boolean) => createElement(Fragment, null,
  createElement('button', { type: 'button' }, 'Cancel'),
  createElement('button', { type: 'button', 'data-autofocus': true, disabled: off }, 'Go'))

describe('the focus when a dialog opens', () => {
  it('goes to the marked button, also when another button comes first', async () => {
    await mount(createElement(Dialog, { title: 'T', onClose: () => undefined, foot: foot(false) }))
    expect(active()).toBe('Go')
  })

  it('goes to the first button that is on when the marked one is off', async () => {
    await mount(createElement(Dialog, { title: 'T', onClose: () => undefined, foot: foot(true) }))
    expect(active()).toBe('Cancel')
  })

  it('is on the safe button when the dialog removes something', async () => {
    await mount(createElement(ClearQueueDialog, { onClose: () => undefined, onDone: () => undefined }))
    expect(active()).toBe('Keep them')
  })
})

// Plan is focused when these open; its button must not turn into the one that queues while it holds the focus
describe('a plan that is confirmed in the same dialog', () => {
  it('Add to the Fleet queue: Enter plans, the next Enter goes back and adds nothing', async () => {
    answers['/api/v1/fleet/runs'] = { runs: [] }
    answers['/api/v1/fleet/queue/plan'] = { plan: 'p1', entries: [], uploads: [], upload_bytes: 0, upload_text: '', needs_confirm: false, uploads_hash: 'h' }
    await mount(createElement(AddFleetDialog, { queue: null, pastKey: 'k1', onClose: () => undefined, onDone: () => undefined }))
    expect(active()).toBe('Plan')
    await enter()
    expect(button('Add to Fleet queue').disabled).toBe(false)
    expect(active()).toBe('Back')
    await enter()
    expect(active()).toBe('Plan')
    expect(sent.map((s) => s.path)).toEqual(['/api/v1/fleet/queue/plan'])
  })

  it('Queue again on the Fleet does the same', async () => {
    answers['/api/v1/runs/queue-again/targets'] = { fleet: true, local: true }
    answers['/api/v1/runs/queue-again/plan'] = { plan: 'p1', uploads_hash: 'h', runs: [{ id: 'a', name: 'x', job: 'j', uploads: [], upload_text: '' }], refused: [], upload_bytes: 0, upload_text: '', needs_confirm: false }
    await mount(createElement(QueueAgainDialog, { ids: ['a'], names: { a: 'x' }, vast: true, onClose: () => undefined, onDone: () => undefined }))
    expect(active()).toBe('Plan on the Fleet')
    await enter()
    expect(button('Queue on the Fleet').disabled).toBe(false)
    expect(active()).toBe('Back')
    expect(sent).toHaveLength(1)
  })

  it('Queue again on this PC ends on Close', async () => {
    answers['/api/v1/runs/queue-again'] = { queued: 1, refused: [], message: '1 run is queued.' }
    await mount(createElement(QueueAgainDialog, { ids: ['a'], names: { a: 'x' }, onClose: () => undefined, onDone: () => undefined }))
    await enter()
    expect(sent).toHaveLength(1)
    expect(active()).toBe('Close')
  })
})

describe('the focus after a choice in a menu', () => {
  it('is back on the menu button when the dialog the item opened is closed', async () => {
    function Page() {
      const [open, setOpen] = useState(false)
      return createElement(Fragment, null,
        createElement(PopMenu, { label: 'More actions', icon: 'More', items: [{ label: 'Rename', onClick: () => setOpen(true) }] }),
        open && createElement(RenameDialog, { id: 'a', current: 'x', onClose: () => setOpen(false), onDone: () => undefined }))
    }
    await mount(createElement(Page))
    await press(button('More actions'))
    expect(active()).toBe('Rename')
    await enter()
    expect(document.activeElement?.tagName).toBe('INPUT')
    await escape()
    expect(document.querySelector('[role="dialog"]')).toBeNull()
    expect(active()).toBe('More actions')
  })

  it('is on the menu button after a download link', async () => {
    await mount(createElement(PopMenu, { label: 'More actions', icon: 'More', items: [{ label: 'Download', href: '#x', download: true }] }))
    await press(button('More actions'))
    await press(document.querySelector<HTMLElement>('[role="menuitem"]')!)
    expect(document.querySelector('[role="menu"]')).toBeNull()
    expect(active()).toBe('More actions')
  })
})

describe('the first-run guide with the keyboard', () => {
  const guide = () => createElement(FirstRun, { theme: 'dark', onTheme: () => undefined })
  const title = () => document.querySelector('.rz-dialog__title')?.textContent

  it('Enter walks through every step and then presses Done', async () => {
    await mount(guide())
    const seen = [title()]
    for (let i = 0; i < 4; i++) {
      expect(active()).toBe('Next')
      await enter()
      seen.push(title())
    }
    expect(seen).toEqual(['Choose a look', 'The five places', 'Guided or All settings', 'Help and search', 'The classic UI'])
    expect(active()).toBe('Done')
    expect(localStorage.getItem(FIRST_RUN_KEY)).toBeNull()
    await enter()
    expect(localStorage.getItem(FIRST_RUN_KEY)).toBe('1')
  })

  it('Back to the first step leaves the focus on Next', async () => {
    await mount(guide())
    await enter()
    await press(button('Back'))
    expect(title()).toBe('Choose a look')
    expect(active()).toBe('Next')
  })

  it('names the two looks as pressed buttons, each its own Tab stop', async () => {
    await mount(guide())
    const looks = [...document.querySelectorAll('[role="group"][aria-label="Look"] button')]
    expect(looks.map((b) => [b.textContent, b.getAttribute('aria-pressed'), b.getAttribute('role')])).toEqual([['Dark', 'true', null], ['Light', 'false', null]])
  })
})

describe('the Replace? question of the two save dialogs', () => {
  const openSave = async () => {
    await mount(createElement(ConfigMenu))
    await press(button('Config files'))
    await press([...document.querySelectorAll<HTMLElement>('[role="menuitem"]')].find((m) => m.textContent?.startsWith('Save as a config file'))!)
    await type(document.querySelector<HTMLInputElement>('[role="dialog"] input')!, 'a')
  }

  it('focuses Keep the file after Enter in the name box, and the name box after going back', async () => {
    await openSave()
    await enter()
    expect(calls.save).toEqual([false])
    expect(active()).toBe('Keep the file')
    await enter()
    expect(calls.save).toEqual([false])
    expect(active()).toBe('Path of the config file')
    await escape()
    expect(active()).toBe('Config files')
  })

  it('focuses Keep the file after a press of Save too: that button turns into Replace', async () => {
    await openSave()
    await press(button('Save'))
    expect(active()).toBe('Keep the file')
  })

  it('does the same for a recipe', async () => {
    await mount(createElement(RecipeDialog, { onClose: () => undefined }))
    expect(active()).toBe('Recipe name')
    await type(document.querySelector<HTMLInputElement>('[role="dialog"] input')!, 'a')
    await enter()
    expect(calls.recipe).toEqual([false])
    expect(active()).toBe('Keep the recipe')
    await enter()
    expect(active()).toBe('Recipe name')
  })
})

describe('Stop the instance now in Settings', () => {
  const STOP = '/api/v1/settings/autostop/stop-now'
  beforeEach(() => {
    answers['/api/v1/settings'] = {
      local: false, native_dialog: false, history: { folder: 'D:/hist', missing: false, moving: false }, notify: { configured: false, channels: 0 }, after: null,
      autostop: { armed: false, can_stop: true, seconds_left: null, text: '' }
    }
    answers[STOP] = { ok: true, message: 'Stopping the instance.' }
  })

  it('asks first, says what is lost and what still costs money, and stops only on the second press', async () => {
    await mount(createElement(SettingsPage))
    await press(button('Stop the instance now'))
    expect(sent).toEqual([])
    const dlg = document.querySelector('[role="dialog"]')!
    expect(dlg.textContent).toContain('ends without a final save')
    expect(dlg.textContent).toContain('its disk stays and still costs money')
    expect(active()).toBe('Keep it running')
    await enter()
    expect(document.querySelector('[role="dialog"]')).toBeNull()
    expect(sent).toEqual([])
    expect(active()).toBe('Stop the instance now')
    await press(button('Stop the instance now'))
    await press(button('Stop it'))
    expect(sent.map((s) => s.path)).toEqual([STOP])
    expect(document.querySelector('[role="dialog"]')).toBeNull()
    expect(active()).toBe('Stop the instance now')
  })

  it('a click on the text of a tick row toggles it once', async () => {
    await mount(createElement(SettingsPage))
    const words = [...document.querySelectorAll<HTMLElement>('.rz-check__label')].find((e) => e.textContent === 'Stop the instance when the runs are done')!
    await act(async () => { words.click() })
    await flush()
    expect(sent).toEqual([{ method: 'PUT', path: '/api/v1/settings/autostop', body: { armed: true } }])
  })
})

describe('the ComfyUI folder form', () => {
  it('ticks a box by its text', async () => {
    await mount(createElement(ComfyFolderForm, { initial: { available: true, folder: 'D:/c', subfolders: false, card: true }, onCancel: () => undefined, onSaved: () => undefined } as never))
    const row = document.querySelector<HTMLElement>('.rz-check')!
    await act(async () => { row.querySelector<HTMLElement>('.rz-check__label')!.click() })
    expect(row.querySelector('[role="checkbox"]')!.getAttribute('aria-checked')).toBe('true')
  })
})

describe('the Change the password box', () => {
  it('saves on Enter, and Enter in an empty box does not remove the password', async () => {
    const hf = { name: 'zip1', links: ['https://huggingface.co/x.zip'], has_password: true, downloaded: true }
    answers['/api/v1/datasets'] = { root: 'D:/data', datasets: [{ id: 'd1', name: 'elena', path: 'D:/data/elena', source: 'hf', owned: true, deletable: true, network: false, exists: true, images: 0, captions: 0, videos: 0, thumbs: [], training: false, check: null, hf, in_use: null }] }
    answers['/api/v1/settings'] = { local: true, native_dialog: false }
    answers['/api/v1/datasets/d1/pictures'] = { total: 0, offset: 0, pictures: [], pairs: null, videos: 0, json_captions: false, family: 'flux' }
    await mount(createElement(DatasetPage, { id: 'd1' }))
    for (let i = 0; i < 20 && !/Change (the )?password/i.test(document.body.textContent ?? ''); i++) await flush()
    await press([...document.querySelectorAll<HTMLButtonElement>('button')].find((b) => /password/i.test(b.textContent ?? ''))!)
    const input = document.querySelector<HTMLInputElement>('[role="dialog"] input[type="password"]')!
    expect(document.activeElement).toBe(input)
    await enter()
    expect(sent.filter((s) => s.path.endsWith('/password'))).toEqual([])
    await type(input, 'new one')
    await enter()
    expect(sent.filter((s) => s.path.endsWith('/password')).map((s) => s.body)).toEqual([{ password: 'new one' }])
  })
})

describe('the sources', () => {
  const files = readdirSync(__dirname).filter((f) => f.endsWith('.tsx') && !f.includes('.test.'))
  const tags = (re: RegExp) => files.flatMap((f) => (readFileSync(join(__dirname, f), 'utf8').match(/<(?:button|AppLink)\b[\s\S]*?(?<!=)>/g) ?? []).filter((t) => re.test(t)).map((t) => `${f}: ${t}`))

  it('no removing button takes the focus when its dialog opens', () => {
    expect(tags(/rz-btn--danger/).length).toBeGreaterThan(15)
    expect(tags(/rz-btn--danger/).filter((t) => t.includes('data-autofocus'))).toEqual([])
  })

  // Enter presses the marked button at once, so each one that does more than close is listed here on purpose
  it('only these buttons that act take the focus when their dialog opens', () => {
    const closes = /onClick=\{(?:props\.)?(?:onClose|askClose)\}|onClick=\{\(\) => (?:set\w+|ask)\((?:null|false)\)\}/
    const acting = tags(/data-autofocus/).filter((t) => !closes.test(t)).map((t) => `${t.split(':')[0]} ${/onClick=\{(.*)\}/.exec(t)?.[1] ?? ''}`)
    expect(acting.sort()).toEqual([
      'BlindCompare.tsx () => { void send(c.choice) }',
      'BlindCompare.tsx onAgain',
      'BlindCompare.tsx onShowVotes',
      'FirstRun.tsx last ? finish : () => setAt(at + 1)',
      'FleetDialogs.tsx makePlan',
      'GpusDialogs.tsx go', // Start it
      'GpusDialogs.tsx go', // Turn on
      'RemoteDialogs.tsx go', // Download
      "RunDialogs.tsx where === 'fleet' ? makePlan : go",
      'SendDialog.tsx send' // never read: that dialog opens on another step
    ])
  })

  it('every icon button has a tooltip', () => {
    expect(tags(/rz-iconbtn/).length).toBeGreaterThan(30)
    expect(tags(/rz-iconbtn/).filter((t) => !/\btitle=/.test(t))).toEqual([])
  })

  it('every tick row is a label', () => {
    expect(files.filter((f) => /<div[^>]*className="rz-check"/.test(readFileSync(join(__dirname, f), 'utf8')))).toEqual([])
  })
})
