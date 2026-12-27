// @vitest-environment happy-dom
// Google Drive for the Fleet's downloads (docs/fleet-drive-contract.md): the model, the Drive block, the Save to selects
// and the download dialog, against a fake server.
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DriveBlock, useDrive } from './DriveBlock'
import { Downloads } from './GpusMore'
import { DownloadKindsDialog } from './RemoteDialogs'
import { fleetCalls } from './fleetQueueModel'
import { driveBadge, driveUseLine, eventText, goingLine, saveTo, STATES_DRIVE_ONLY, STAYS_REASON } from './gpusModel'
import type { DownloadsAnswer, DriveAnswer } from './gpusModel'
import { KeyHolder } from './remoteModel'
import { forgetGpuRoutes } from './useGpus'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

const KINDS = { logs: 'Logs', probes: 'Probe images', samples: 'Sample images', maps: 'Training maps', best: 'Best LoRA', loras: 'Every LoRA', states: 'Training state' }
const downloads = (extra: Partial<DownloadsAnswer> = {}): DownloadsAnswer => ({
  download: { logs: 'during', probes: 'during', samples: 'during', maps: 'end', best: 'end', loras: 'off', states: 'off' }, every: 300, kinds: KINDS,
  modes: { off: 'Off', during: 'While it runs', end: 'When it ends' }, states_modes: { off: 'Off', end: 'When it ends' }, folder: 'D:/pulls',
  to: { samples: 'pc', maps: 'pc', best: 'pc', loras: 'pc', states: 'pc' }, drive_kinds: ['samples', 'maps', 'best', 'loras', 'states'],
  destinations: { pc: 'This PC', drive: 'Google Drive', both: 'Both' }, going: [], ...extra
})
const drive = (extra: Partial<DriveAnswer> = {}): DriveAnswer => ({ connected: false, state: 'off', client: false, folder_url: '', local: true, line: 'the line', error: '', ...extra })
const ready = drive({ connected: true, state: 'ready', client: true, folder_url: 'https://drive.google.com/drive/folders/x' })

interface Call { method: string; path: string; body: unknown }
const json = (status: number, body: unknown) => new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } })
let calls: Call[] = []
function serve(answer: (c: Call) => Response) {
  vi.stubGlobal('fetch', vi.fn(async (path: string, init?: RequestInit) => {
    const c = { method: init?.method ?? 'GET', path: String(path), body: init?.body ? JSON.parse(String(init.body)) : undefined }
    calls.push(c)
    return answer(c)
  }))
}
const changes = () => calls.filter((c) => c.method !== 'GET').map((c) => [c.method, c.path, c.body])

let host: HTMLDivElement
let root: Root
beforeEach(() => {
  calls = []
  forgetGpuRoutes()
  host = document.createElement('div')
  document.body.appendChild(host)
  root = createRoot(host)
})
afterEach(() => {
  act(() => root.unmount())
  host.remove()
  vi.unstubAllGlobals()
})
const wait = (ms = 20) => act(async () => { await new Promise((r) => setTimeout(r, ms)) })
const show = async (el: React.ReactElement) => {
  await act(async () => root.render(el))
  await wait()
}
const text = () => document.body.textContent ?? ''
const button = (label: string) => [...document.querySelectorAll('button')].find((b) => b.textContent === label)
const press = async (label: string) => {
  const b = button(label)
  if (!b) throw new Error(`no button ${label}`)
  await act(async () => { b.dispatchEvent(new MouseEvent('click', { bubbles: true })) })
  await wait()
}
const field = (label: string) => [...document.querySelectorAll('label')].find((l) => l.querySelector('span')?.textContent === label)?.querySelector('input, select') as HTMLInputElement
const change = async (el: HTMLInputElement | HTMLSelectElement, value: string) => {
  const set = Object.getOwnPropertyDescriptor(Object.getPrototypeOf(el), 'value')!.set!
  await act(async () => {
    set.call(el, value)
    el.dispatchEvent(new Event(el.tagName === 'SELECT' ? 'change' : 'input', { bubbles: true }))
  })
  await wait()
}
const select = (name: string) => document.querySelector<HTMLSelectElement>(`select[aria-label="${name}"]`)!

function Block(props: { onChanged?: () => void }) {
  const route = useDrive()
  return createElement(DriveBlock, { drive: route, kinds: KINDS, onChanged: props.onChanged ?? (() => {}) })
}

describe('the model', () => {
  it('offers Save to only for kinds that can go there, and only This PC while Drive is not connected', () => {
    const d = downloads({ to: { loras: 'drive' } })
    expect(saveTo(d, 'logs', true)).toBeNull()
    expect(saveTo(d, 'probes', true)).toBeNull()
    expect(saveTo(d, 'best', true)?.options.map((o) => [o.label, o.disabled])).toEqual([['This PC', false], ['Google Drive', false], ['Both', false]])
    expect(saveTo(d, 'best', false)?.disabled).toBe(true)
    const named = saveTo(d, 'loras', false)! // a rule that already names Drive can be set back
    expect(named.value).toBe('drive')
    expect(named.disabled).toBe(false)
    expect(named.options.map((o) => o.disabled)).toEqual([false, true, true])
  })
  it('names the states of the connection, the rules in the way and where a download goes', () => {
    expect((['off', 'waiting', 'ready', 'again'] as const).map((s) => driveBadge(s).word)).toEqual(['Off', 'Waiting', 'Ready', 'Connect again'])
    expect(driveUseLine({ run: null, job: '', kinds: ['best', 'loras'] }, KINDS)).toBe('Every run: Best LoRA, Every LoRA')
    expect(driveUseLine({ run: '1-r', job: 'krea', kinds: ['maps'] }, KINDS)).toBe('krea: Training maps')
    const g = { run: '1-r#drive', of: '1-r', to: 'drive' as const, job: 'krea', instance: 1, kinds: ['loras'], state: 'going', manual: false, files_done: 1, files_total: 3, bytes_done: 0, bytes_total: 0, speed: null, error: null }
    expect(goingLine(g)).toBe('krea to Google Drive: going, 1 of 3 files')
    expect(goingLine({ ...g, to: 'pc', files_total: null, error: 'no room' })).toBe('krea to this PC: going (no room)')
  })
  it('words the three Drive events and draws what the Fleet says', () => {
    for (const kind of ['drive_waiting', 'drive_failed', 'drive_fell_back']) {
      const line = eventText({ seq: 1, kind, job: 'krea', instance: 4, error: 'Google Drive is full.' })
      expect(line).not.toContain('drive_')
      expect(line).toContain('Google Drive is full.')
    }
  })
  it('sends a destination with Download now only when it is not this PC', async () => {
    serve(() => json(200, { job: 'j' }))
    const keys = new KeyHolder()
    await fleetCalls.download(keys, 'k1', ['loras'])
    await fleetCalls.download(keys, 'k1', ['loras'], 'both')
    expect(Object.keys(calls[0].body as object)).toEqual(['kinds', 'start_key'])
    expect(calls[1].body).toMatchObject({ kinds: ['loras'], to: 'both' })
  })
})

describe('the Google Drive block', () => {
  it('sets up, saves the client, empties the boxes and opens Google’s page', async () => {
    let now = drive()
    const tab = { opener: 'x' as unknown, location: { href: '' }, close: vi.fn() }
    vi.stubGlobal('open', vi.fn(() => tab))
    serve((c) => {
      if (c.method === 'PUT') now = drive({ client: true })
      if (c.method === 'POST') {
        now = drive({ client: true, state: 'waiting' })
        return json(200, { ...now, address: 'https://accounts.google.com/o/oauth2/v2/auth?x=1' })
      }
      return json(200, now)
    })
    await show(createElement(Block))
    expect(text()).toContain('Off')
    expect(button('Connect')).toBeUndefined()
    await press('Set up Google Drive')
    expect(text()).toContain('Create client')
    expect(button('Connect')?.disabled).toBe(true)
    await change(field('Client ID'), ' my-id.apps.googleusercontent.com ')
    await change(field('Client secret'), 'my-secret-value')
    expect(field('Client secret').type).toBe('password')
    await press('Connect')
    expect(changes()).toEqual([
      ['PUT', '/api/v1/fleet/drive/client', { client_id: 'my-id.apps.googleusercontent.com', client_secret: 'my-secret-value' }],
      ['POST', '/api/v1/fleet/drive/connect', undefined]
    ])
    expect(tab.opener).toBeNull()
    expect(tab.location.href).toContain('accounts.google.com')
    expect(text()).toContain('Waiting')
    expect(document.querySelector('input[type="password"]')).toBeNull()
    expect([...document.querySelectorAll('a')].some((a) => a.textContent === "Open Google's page")).toBe(true)
  })
  it('sends the file from Google instead of the boxes, and shows a refusal', async () => {
    const tab = { opener: null, location: { href: '' }, close: vi.fn() }
    vi.stubGlobal('open', vi.fn(() => tab))
    serve((c) => (c.method === 'PUT' ? json(400, { error: 'invalid', message: 'This is a client for a web application.' }) : json(200, drive())))
    await show(createElement(Block))
    await press('Set up Google Drive')
    const picker = document.querySelector<HTMLInputElement>('input[type="file"]')!
    Object.defineProperty(picker, 'files', { value: [new File(['{"web":{}}'], 'client.json')], configurable: true })
    await act(async () => { picker.dispatchEvent(new Event('change', { bubbles: true })) })
    await wait()
    expect(text()).toContain('File chosen')
    await press('Connect')
    expect(changes()).toEqual([['PUT', '/api/v1/fleet/drive/client', { file: '{"web":{}}' }]])
    expect(tab.close).toHaveBeenCalled()
    expect(text()).toContain('This is a client for a web application.')
  })
  it('says what is to be known about a sign-in that worked', async () => {
    serve(() => json(200, { ...drive({ connected: true, state: 'ready', client: true }), note: 'A temporary copy may still be open.' }))
    await show(createElement(Block))
    expect(text()).toContain('A temporary copy may still be open.')
  })
  it('says why a sign-in did not work, and greys the changes on another device', async () => {
    serve(() => json(200, drive({ client: true, local: false, error: 'Access to Google Drive was not allowed in the browser.' })))
    await show(createElement(Block))
    expect(text()).toContain('The sign-in did not work: Access to Google Drive was not allowed')
    expect(text()).toContain('Only from a browser on this PC.')
    expect(button('Connect')?.disabled).toBe(true)
  })
  it('asks before disconnecting while rules name Drive, and then sets them to This PC', async () => {
    let now = ready
    const changed = vi.fn()
    serve((c) => {
      if (c.method !== 'DELETE') return json(200, now)
      if (!c.body) return json(409, { error: 'in_use', message: 'Download rules still save to Google Drive.', uses: [{ run: null, job: '', kinds: ['loras'] }] })
      now = drive({ client: true })
      return json(200, { ...now, message: 'Google Drive is disconnected.' })
    })
    await show(createElement(Block, { onChanged: changed }))
    expect(text()).toContain('Ready')
    expect(text()).toContain('Files already in Drive stay there')
    await press('Disconnect')
    expect(document.querySelector('[role="dialog"]')?.textContent).toContain('Every run: Every LoRA')
    expect(changed).not.toHaveBeenCalled()
    await press('Set to This PC and disconnect')
    expect(changes().at(-1)).toEqual(['DELETE', '/api/v1/fleet/drive', { reset: true }])
    expect(document.querySelector('[role="dialog"]')).toBeNull()
    expect(changed).toHaveBeenCalled()
    expect(text()).toContain('Off')
  })
  it('names the datasets and caches in Drive, and disconnects all the same when told to', async () => {
    let now = ready
    serve((c) => {
      if (c.method !== 'DELETE') return json(200, now)
      if (!c.body) return json(409, { error: 'in_use', message: 'x', uses: [], datasets: ['anna', 'ben'], caches: ['ben'] })
      now = drive({ client: true })
      return json(200, { ...now, message: 'Google Drive is disconnected.' })
    })
    await show(createElement(Block))
    await press('Disconnect')
    const asked = document.querySelector('[role="dialog"]')!.textContent!
    expect(asked).toContain('Some datasets have their zip in Google Drive.')
    expect(asked).not.toContain('download rules')
    expect([...document.querySelectorAll('[role="dialog"] li')].map((l) => l.textContent)).toEqual(['anna', 'ben', 'ben'])
    await press('Disconnect anyway')
    expect(changes().at(-1)).toEqual(['DELETE', '/api/v1/fleet/drive', { reset: true }])
    expect(document.querySelector('[role="dialog"]')).toBeNull()
  })
  it('asks what to do about a copy a rental downloads now, and can leave it', async () => {
    let now = ready
    const changed = vi.fn()
    serve((c) => {
      if (c.method !== 'DELETE') return json(200, now)
      const body = c.body as { reset?: boolean; leave?: boolean } | undefined
      if (!body) return json(409, { error: 'in_use', message: 'x', uses: [{ run: null, job: '', kinds: ['loras'] }], datasets: [], caches: [] })
      if (!body.leave) return json(409, { error: 'lent', message: 'x', names: ['anna.zip'] })
      now = drive({ client: true })
      return json(200, { ...now, message: 'Google Drive is disconnected.' })
    })
    await show(createElement(Block, { onChanged: changed }))
    await press('Disconnect')
    await press('Set to This PC and disconnect')
    const asked = document.querySelector('[role="dialog"]')!.textContent!
    expect(asked).toContain('may stay reachable by its link in Google Drive')
    expect(asked).toContain('anna.zip')
    expect(changed).toHaveBeenCalledTimes(1) // the rules are set to This PC by then
    await press('Cancel')
    expect(document.querySelector('[role="dialog"]')).toBeNull()
    expect(text()).toContain('Ready')
    await press('Disconnect')
    await press('Set to This PC and disconnect')
    await press('Leave them and disconnect')
    expect(changes().at(-1)).toEqual(['DELETE', '/api/v1/fleet/drive', { reset: true, leave: true }])
    expect(document.querySelector('[role="dialog"]')).toBeNull()
    expect(text()).toContain('Off')
  })
  it('asks the same when another client is saved, keeps what was typed, and sends it once', async () => {
    const tab = { opener: null, location: { href: '' }, close: vi.fn() }
    vi.stubGlobal('open', vi.fn(() => tab))
    serve((c) => {
      if (c.method === 'PUT') return (c.body as { leave?: boolean }).leave ? json(200, drive({ client: true })) : json(409, { error: 'lent', message: 'x', names: [] })
      if (c.method === 'POST') return json(200, { ...drive({ client: true, state: 'waiting' }), address: 'https://accounts.google.com/x' })
      return json(200, drive())
    })
    await show(createElement(Block))
    await press('Set up Google Drive')
    await change(field('Client ID'), 'id')
    await change(field('Client secret'), 'secret')
    await press('Connect')
    expect(tab.close).toHaveBeenCalled()
    expect(document.querySelector('[role="dialog"]')?.textContent).toContain('Google could not be asked which files are shared.')
    expect(field('Client ID').value).toBe('id')
    calls = []
    const b = button('Leave them and disconnect')!
    await act(async () => { b.click(); b.click() })
    await wait()
    expect(changes()).toEqual([
      ['PUT', '/api/v1/fleet/drive/client', { client_id: 'id', client_secret: 'secret', leave: true }],
      ['POST', '/api/v1/fleet/drive/connect', undefined]
    ])
    expect(tab.location.href).toContain('accounts.google.com')
  })
})

describe('the download rules', () => {
  it('has Save to beside each rule, and says why logs and probe images stay', async () => {
    serve((c) => json(200, c.path.endsWith('/drive') ? ready : {}))
    await show(createElement(Downloads, { d: downloads({ to: { states: 'drive' } }), onDone: () => {} }))
    expect(select('Best LoRA: save to').disabled).toBe(false)
    expect(select('Logs: save to').disabled).toBe(true)
    expect(select('Probe images: save to').value).toBe('pc')
    expect(text().split(STAYS_REASON)).toHaveLength(3)
    expect(text()).toContain(STATES_DRIVE_ONLY)
    await change(select('Best LoRA: save to'), 'both')
    expect(changes()).toEqual([['PUT', '/api/v1/fleet/downloads', { to: { best: 'both' } }]])
  })
  it('greys Save to with a printed reason while Drive is not connected', async () => {
    serve(() => json(200, drive()))
    await show(createElement(Downloads, { d: downloads(), onDone: () => {} }))
    expect(select('Best LoRA: save to').disabled).toBe(true)
    expect(text()).toContain('Google Drive cannot be picked under Save to until it is connected.')
    expect(button('Go to Google Drive')).toBeDefined()
  })
})

describe('the download dialog', () => {
  const open = async (answer: DriveAnswer) => {
    serve(() => json(200, answer))
    const send = vi.fn(async () => 'sent')
    await show(createElement(DownloadKindsDialog, { title: 'Download', send, onClose: () => {} }))
    return send
  }
  const only = async (keep: string) => { // untick what is ticked at the start, keep one
    for (const b of [...document.querySelectorAll<HTMLButtonElement>('button[role="checkbox"]')]) {
      if ((b.getAttribute('aria-checked') === 'true') !== (b.getAttribute('aria-label') === keep)) {
        await act(async () => { b.click() })
      }
    }
    await wait()
  }
  it('is as it was for someone who never connected Drive', async () => {
    const send = await open(drive())
    await only('Best LoRA')
    expect(field('Save to')).toBeUndefined()
    await press('Download')
    expect(send).toHaveBeenCalledWith(['best'], 'pc')
  })
  it('offers Save to once only kinds that can go there are ticked', async () => {
    const send = await open(ready)
    expect(field('Save to')).toBeUndefined() // (logs and probe images are ticked at the start)
    expect(text()).toContain('Logs and probe pictures always go to this PC.')
    await only('Best LoRA')
    await change(field('Save to'), 'drive')
    expect(text()).toContain('They do not pass through this PC.')
    await press('Send to Google Drive')
    expect(send).toHaveBeenCalledWith(['best'], 'drive')
  })
  it('keeps This PC and says where to connect again when the sign-in ended', async () => {
    const send = await open(drive({ state: 'again', client: true }))
    await only('Best LoRA')
    expect(field('Save to').disabled).toBe(true)
    expect(text()).toContain('Google Drive is not connected.')
    await press('Download')
    expect(send).toHaveBeenCalledWith(['best'], 'pc')
  })
})
