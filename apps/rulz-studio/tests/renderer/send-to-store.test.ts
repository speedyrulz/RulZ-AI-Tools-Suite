// Send to in the window: a LoRA another RulZ app handed over is added to the Create page (src/renderer/src/stores/sendTo.ts).
// Everything runs on the fake StudioApi: no file, no server and no render is touched, and nothing here imports the
// components (components/ui.tsx needs packages that are not installed in every checkout).
import type { LoraInfo } from '@shared/types'
import { findLoraByName, shownName, type SendArrival } from '@shared/sendTo'
import { useApp } from '@renderer/stores/app'
import { useCatalog } from '@renderer/stores/catalog'
import { useCreate } from '@renderer/stores/create'
import { useServers } from '@renderer/stores/servers'
import { startEvents } from '@renderer/stores/events'
import { resetSendToModule, setDialogProbe, useSendTo } from '@renderer/stores/sendTo'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { boot, teardown, type Harness } from './helpers'

let h: Harness
let stops: (() => void)[] = []
const create = () => useCreate.getState()
const sendTo = () => useSendTo.getState()
const flush = () => new Promise((r) => setTimeout(r, 0))

const NEW_KREA: LoraInfo = {
  file: 'krea2/my_new_style.safetensors',
  family: 'krea2',
  familySource: 'notes',
  adapter: 'lora',
  triggers: ['mynewstyle'],
  triggerSource: 'notes',
  sizeBytes: 100_000_000
}
const arrival = (over: Partial<SendArrival> = {}): SendArrival => ({
  id: '1765780000000-rulz-trainer-abcdef01',
  from: 'RulZ AI Trainer',
  lora: NEW_KREA.file,
  ...over
})

/** What a LoRA must not change: everything of the recipe except the stack. */
const recipeNow = () => {
  const { recipeId, variantId, models, values, seed, seedMode, count, gpu } = create()
  return structuredClone({ recipeId, variantId, models, values, seed, seedMode, count, gpu })
}

beforeEach(async () => {
  h = await boot()
  resetSendToModule()
  useSendTo.setState(useSendTo.getInitialState(), true)
  setDialogProbe(() => false)
  stops = []
})
afterEach(() => {
  stops.forEach((s) => s())
  setDialogProbe(null)
  resetSendToModule()
  teardown()
})

describe('finding the LoRA by its name', () => {
  const l = (file: string): LoraInfo => ({ ...NEW_KREA, file })
  it('the exact name', () => {
    expect(findLoraByName([l('a/x.safetensors'), l('b/x.safetensors')], 'b/x.safetensors')?.file).toBe('b/x.safetensors')
  })
  it('a server that lists folders with a backslash', () => {
    expect(findLoraByName([l('krea2\\x.safetensors')], 'krea2/x.safetensors')?.file).toBe('krea2\\x.safetensors')
  })
  it('upper and lower case count only when exactly one LoRA matches that way', () => {
    expect(findLoraByName([l('Krea2/X.safetensors')], 'krea2/x.safetensors')?.file).toBe('Krea2/X.safetensors')
    expect(findLoraByName([l('Krea2/X.safetensors'), l('KREA2/x.safetensors')], 'krea2/x.safetensors')).toBeUndefined()
  })
  it('an exact match wins over a looser one', () => {
    expect(findLoraByName([l('KREA2/x.safetensors'), l('krea2/x.safetensors')], 'krea2/x.safetensors')?.file).toBe('krea2/x.safetensors')
  })
  it('no partial match and nothing in an empty list', () => {
    expect(findLoraByName([l('krea2/x2.safetensors'), l('x.safetensors')], 'krea2/x.safetensors')).toBeUndefined()
    expect(findLoraByName([], 'x.safetensors')).toBeUndefined()
  })
  it('shownName drops characters that turn the text around and shortens the middle', () => {
    expect(shownName('a‮b\u0007c')).toBe('abc')
    const long = 'x'.repeat(200)
    expect(Array.from(shownName(long)).length).toBe(90)
    expect(shownName(long)).toContain('…')
  })
})

describe('a LoRA arrives', () => {
  it('opens Create, reads the list again and adds it; nothing else of the recipe changes', async () => {
    h.fake.fake.state.sendTo.appearing.push(NEW_KREA)
    h.fake.fake.state.sendTo.pending = [arrival()]
    useApp.getState().setPage('gallery')
    const before = recipeNow()
    await sendTo().start()
    expect(useApp.getState().page).toBe('create')
    expect(create().loras.map((e) => e.file)).toEqual([NEW_KREA.file])
    expect(create().loras[0]).toMatchObject({ strength: 1, candidates: ['mynewstyle'] })
    expect(recipeNow()).toEqual(before)
    expect(h.fake.fake.state.sendTo.freshReads).toEqual([undefined])
    expect(h.fake.fake.state.sendTo.done).toEqual([arrival().id])
    expect(sendTo().notices).toEqual([{ id: arrival().id, tone: 'ok', text: `Added ${NEW_KREA.file} to the LoRAs on this page.` }])
    // the page's own list has it too (the Add LoRA panel, the family note)
    expect(useCatalog.getState().loras.some((l) => l.file === NEW_KREA.file)).toBe(true)
  })

  it('never queues or renders anything', async () => {
    h.fake.fake.state.sendTo.appearing.push(NEW_KREA)
    h.fake.fake.state.sendTo.pending = [arrival()]
    const calls = h.fake.fake.state.calls.length
    await sendTo().start()
    expect(h.fake.fake.state.submitted).toEqual([])
    expect(h.fake.fake.state.submittedLists).toEqual([])
    expect(h.fake.fake.state.calls.slice(calls).filter((c) => c.startsWith('queue.') || c.startsWith('tests.'))).toEqual([])
  })

  it('uses the server chosen on the page', async () => {
    h.fake.fake.state.sendTo.appearing.push(NEW_KREA)
    h.fake.fake.state.sendTo.pending = [arrival()]
    const second = h.fake.fake.state.servers[1].id
    create().setGpu(second)
    await sendTo().start()
    expect(h.fake.fake.state.sendTo.freshReads).toEqual([second])
    expect(create().loras).toHaveLength(1)
  })

  it('an existing LoRA of the list is added by its listed name, also from a server that lists with a backslash', async () => {
    const listed = { ...NEW_KREA, file: 'krea2\\my_new_style.safetensors' }
    h.fake.fake.state.sendTo.appearing.push(listed)
    h.fake.fake.state.sendTo.pending = [arrival()]
    await sendTo().start()
    expect(create().loras.map((e) => e.file)).toEqual([listed.file])
  })

  it('no duplicate: a LoRA that is in the stack already is not added again', async () => {
    h.fake.fake.state.sendTo.appearing.push(NEW_KREA)
    create().addLora(NEW_KREA)
    h.fake.fake.state.sendTo.pending = [arrival()]
    await sendTo().start()
    expect(create().loras).toHaveLength(1)
    expect(sendTo().notices[0]).toMatchObject({ tone: 'ok', text: `${NEW_KREA.file} is already in the LoRAs on this page.` })
    expect(h.fake.fake.state.sendTo.done).toEqual([arrival().id])
  })

  it('the same hand-over twice is added once (a page reload gives it again)', async () => {
    h.fake.fake.state.sendTo.appearing.push(NEW_KREA)
    h.fake.fake.state.sendTo.pending = [arrival()]
    await sendTo().start()
    // the page reloads before the main process heard "done" (here: put it back), the stores are new, the stack is kept
    h.fake.fake.state.sendTo.pending = [arrival()]
    resetSendToModule()
    useSendTo.setState(useSendTo.getInitialState(), true)
    await sendTo().start()
    expect(create().loras).toHaveLength(1)
  })

  it('only the LoRA stack asks the server: the model, size and seed stay', async () => {
    h.fake.fake.state.sendTo.appearing.push(NEW_KREA)
    h.fake.fake.state.sendTo.pending = [arrival()]
    create().selectRecipe('qwen21-base-t2i')
    create().setValue('prompt', 'a lighthouse')
    const before = recipeNow()
    await sendTo().start()
    expect(recipeNow()).toEqual(before)
  })
})

describe('the family does not fit, or is not known', () => {
  it('a LoRA for another model is still added, with a warning that names both', async () => {
    h.fake.fake.state.sendTo.appearing.push(NEW_KREA)
    h.fake.fake.state.sendTo.pending = [arrival()]
    create().selectRecipe('qwen21-base-t2i')
    await sendTo().start()
    expect(create().loras.map((e) => e.file)).toEqual([NEW_KREA.file])
    const n = sendTo().notices[0]
    expect(n.tone).toBe('warn')
    expect(n.text).toBe(`Added ${NEW_KREA.file} to the LoRAs on this page.`)
    expect(n.hint).toMatch(/trained for Krea 2/i)
    expect(n.hint).toMatch(/recipe here is /)
    expect(n.action).toBeUndefined()
    expect(h.fake.fake.state.sendTo.done).toEqual([arrival().id])
  })
  it('a LoRA whose family is not known is added, with a warning', async () => {
    const unknown = { ...NEW_KREA, file: 'misc/unknown_one.safetensors', family: undefined, familySource: 'unknown' as const }
    h.fake.fake.state.sendTo.appearing.push(unknown)
    h.fake.fake.state.sendTo.pending = [arrival({ lora: unknown.file })]
    await sendTo().start()
    expect(create().loras.map((e) => e.file)).toEqual([unknown.file])
    expect(sendTo().notices[0].tone).toBe('warn')
    expect(sendTo().notices[0].hint).toMatch(/does not know which model/)
  })
})

describe('it cannot be added now', () => {
  it('ComfyUI does not list it: kept, with Try again and the reasons; Try again finds it later', async () => {
    h.fake.fake.state.sendTo.pending = [arrival()]
    await sendTo().start()
    expect(create().loras).toEqual([])
    const n = sendTo().notices[0]
    expect(n).toMatchObject({ tone: 'warn', text: `ComfyUI does not list ${NEW_KREA.file}.`, action: 'retry' })
    expect(n.hint).toMatch(/another server/)
    expect(n.hint).toMatch(/offline/)
    expect(n.hint).toMatch(/restart/)
    // the main process still holds it
    expect(h.fake.fake.state.sendTo.done).toEqual([])
    expect(h.fake.fake.state.sendTo.pending).toHaveLength(1)
    // the file shows up on the server (copied, or ComfyUI restarted); the list is read again, not taken from a cache
    h.fake.fake.state.sendTo.appearing.push(NEW_KREA)
    await sendTo().retry(arrival().id)
    expect(h.fake.fake.state.sendTo.freshReads).toHaveLength(2)
    expect(create().loras.map((e) => e.file)).toEqual([NEW_KREA.file])
    expect(sendTo().notices).toHaveLength(1)
    expect(sendTo().notices[0].tone).toBe('ok')
    expect(h.fake.fake.state.sendTo.done).toEqual([arrival().id])
  })

  it('no server is online: nothing is read, it is kept with Try again', async () => {
    for (const s of h.fake.fake.state.servers) h.fake.fake.setOnline(s.id, false)
    await useServers.getState().load() // (the app gets this from the status events)
    h.fake.fake.state.sendTo.appearing.push(NEW_KREA)
    h.fake.fake.state.sendTo.pending = [arrival()]
    await sendTo().start()
    expect(h.fake.fake.state.sendTo.freshReads).toEqual([])
    expect(create().loras).toEqual([])
    expect(sendTo().notices[0]).toMatchObject({ tone: 'warn', action: 'retry', text: `No ComfyUI server is online, so ${NEW_KREA.file} was not added.` })
    expect(h.fake.fake.state.sendTo.done).toEqual([])
    // ComfyUI comes up
    for (const s of h.fake.fake.state.servers) h.fake.fake.setOnline(s.id, true)
    await useServers.getState().load()
    await sendTo().retry(arrival().id)
    expect(create().loras.map((e) => e.file)).toEqual([NEW_KREA.file])
  })

  it('the server chosen on the page is offline while another one is not', async () => {
    const [first, second] = h.fake.fake.state.servers.map((s) => s.id)
    create().setGpu(second)
    h.fake.fake.setOnline(second, false)
    await useServers.getState().load()
    h.fake.fake.state.sendTo.appearing.push(NEW_KREA)
    h.fake.fake.state.sendTo.pending = [arrival()]
    await sendTo().start()
    expect(first).toBeTruthy()
    expect(h.fake.fake.state.sendTo.freshReads).toEqual([])
    expect(sendTo().notices[0].text).toBe(`The server chosen on this page is offline, so ${NEW_KREA.file} was not added.`)
    expect(sendTo().notices[0].action).toBe('retry')
  })

  it('the read fails: a message with Try again, and it stays', async () => {
    h.fake.fake.state.sendTo.pending = [arrival()]
    const api = h.fake.sendTo
    h.fake.sendTo = { ...api, loras: async () => Promise.reject(new Error('The server did not answer.')) }
    await sendTo().start()
    expect(sendTo().notices[0].text).toBe(`Could not read the LoRAs of the server, so ${NEW_KREA.file} was not added: The server did not answer.`)
    expect(sendTo().notices[0].action).toBe('retry')
    expect(h.fake.fake.state.sendTo.done).toEqual([])
  })

  it('dismissing a message tells the main process it is done', async () => {
    h.fake.fake.state.sendTo.pending = [arrival()]
    await sendTo().start()
    await sendTo().dismiss(arrival().id)
    expect(sendTo().notices).toEqual([])
    expect(h.fake.fake.state.sendTo.done).toEqual([arrival().id])
    expect(h.fake.fake.state.sendTo.pending).toEqual([])
  })
})

describe('a window is open', () => {
  it('is not thrown away: the message and Open in Create come instead, and the page stays', async () => {
    setDialogProbe(() => true)
    h.fake.fake.state.sendTo.appearing.push(NEW_KREA)
    h.fake.fake.state.sendTo.pending = [arrival()]
    useApp.getState().setPage('test')
    await sendTo().start()
    expect(useApp.getState().page).toBe('test')
    expect(create().loras).toEqual([])
    expect(h.fake.fake.state.sendTo.freshReads).toEqual([])
    expect(sendTo().notices[0]).toMatchObject({ tone: 'info', action: 'open' })
    expect(sendTo().notices[0].text).toContain('a window is open')
    expect(h.fake.fake.state.sendTo.done).toEqual([])
  })
  it('Open in Create then does it', async () => {
    setDialogProbe(() => true)
    h.fake.fake.state.sendTo.appearing.push(NEW_KREA)
    h.fake.fake.state.sendTo.pending = [arrival()]
    useApp.getState().setPage('test')
    await sendTo().start()
    await sendTo().openInCreate(arrival().id)
    expect(useApp.getState().page).toBe('create')
    expect(create().loras.map((e) => e.file)).toEqual([NEW_KREA.file])
    expect(sendTo().notices[0].tone).toBe('ok')
    expect(h.fake.fake.state.sendTo.done).toEqual([arrival().id])
  })
})

describe('what arrives that cannot be used', () => {
  it('a problem is shown as it is and handed back at once', async () => {
    const p = arrival({ lora: undefined, problem: 'RulZ AI Trainer sent something that cannot be used: it is damaged.' })
    h.fake.fake.state.sendTo.pending = [p]
    await sendTo().start()
    expect(sendTo().notices).toEqual([{ id: p.id, tone: 'warn', text: p.problem }])
    expect(h.fake.fake.state.sendTo.done).toEqual([p.id])
  })
})

describe('when it is taken', () => {
  it('nothing is added before the stores are loaded and start() ran, then everything waiting is', async () => {
    h.fake.fake.state.sendTo.appearing.push(NEW_KREA)
    h.fake.fake.state.sendTo.pending = [arrival()]
    stops.push(startEvents())
    h.fake.fake.emitSendTo() // the main process nudges early
    await flush()
    expect(create().loras).toEqual([])
    expect(h.fake.fake.state.calls).not.toContain('sendTo.pending')
    await sendTo().start()
    expect(create().loras).toHaveLength(1)
  })
  it('a nudge after start() takes what is new', async () => {
    h.fake.fake.state.sendTo.appearing.push(NEW_KREA)
    stops.push(startEvents())
    await sendTo().start()
    expect(create().loras).toEqual([])
    h.fake.fake.state.sendTo.pending = [arrival()]
    h.fake.fake.emitSendTo()
    await flush()
    await flush()
    expect(create().loras.map((e) => e.file)).toEqual([NEW_KREA.file])
  })
  it('two hand-overs are both added, once each', async () => {
    const other: LoraInfo = { ...NEW_KREA, file: 'krea2/second_one.safetensors' }
    h.fake.fake.state.sendTo.appearing.push(NEW_KREA, other)
    h.fake.fake.state.sendTo.pending = [arrival(), arrival({ id: '1765780000001-rulz-trainer-abcdef02', lora: other.file })]
    await sendTo().start()
    await sendTo().pull()
    expect(create().loras.map((e) => e.file)).toEqual([NEW_KREA.file, other.file])
  })
})

/** Gives the fake API a LoRA read the test answers by hand: one pending read per call, in order. */
function heldReads() {
  const calls: { serverId: string | undefined; resolve: (l: LoraInfo[]) => void; reject: (e: unknown) => void }[] = []
  const api = h.fake.sendTo
  h.fake.sendTo = {
    ...api,
    loras: (serverId?: string) =>
      new Promise<LoraInfo[]>((resolve, reject) => {
        calls.push({ serverId, resolve, reject })
      })
  }
  return calls
}

describe('dismissed while the server is still answering', () => {
  it('the list arrives after Dismiss: the LoRA is not added and no message comes back', async () => {
    h.fake.fake.state.sendTo.pending = [arrival()]
    const calls = heldReads()
    const started = sendTo().start()
    await vi.waitFor(() => expect(calls).toHaveLength(1))
    await sendTo().dismiss(arrival().id)
    calls[0].resolve([NEW_KREA])
    await started
    expect(create().loras).toEqual([])
    expect(sendTo().notices).toEqual([])
    expect(h.fake.fake.state.sendTo.done).toEqual([arrival().id]) // once: from Dismiss
  })
  it('the read fails after Dismiss: no message with a dead Try again comes back', async () => {
    h.fake.fake.state.sendTo.pending = [arrival()]
    const calls = heldReads()
    const started = sendTo().start()
    await vi.waitFor(() => expect(calls).toHaveLength(1))
    await sendTo().dismiss(arrival().id)
    calls[0].reject(new Error('The server did not answer.'))
    await started
    expect(sendTo().notices).toEqual([])
    expect(create().loras).toEqual([])
  })
  it('Try again, then Dismiss, then the answer: nothing changes', async () => {
    h.fake.fake.state.sendTo.pending = [arrival()]
    await sendTo().start() // not listed: a message with Try again
    expect(sendTo().notices[0].action).toBe('retry')
    const calls = heldReads()
    const again = sendTo().retry(arrival().id)
    await vi.waitFor(() => expect(calls).toHaveLength(1))
    await sendTo().dismiss(arrival().id)
    calls[0].resolve([NEW_KREA])
    await again
    expect(create().loras).toEqual([])
    expect(sendTo().notices).toEqual([])
    // and what the main process still lists (the done call was late) is not shown again
    h.fake.fake.state.sendTo.pending = [arrival()]
    await sendTo().pull()
    expect(sendTo().notices).toEqual([])
    expect(create().loras).toEqual([])
  })
})

describe('the server chosen on the page changes while the list is read', () => {
  it('the old server\'s answer is not used: the list is read again on the server chosen now', async () => {
    h.fake.fake.state.sendTo.pending = [arrival()]
    const second = h.fake.fake.state.servers[1].id
    const calls = heldReads()
    const started = sendTo().start()
    await vi.waitFor(() => expect(calls).toHaveLength(1))
    expect(calls[0].serverId).toBeUndefined() // both servers
    create().setGpu(second)
    calls[0].resolve([NEW_KREA]) // the old answer lists it, but that is not the server chosen now
    await vi.waitFor(() => expect(calls).toHaveLength(2))
    expect(calls[1].serverId).toBe(second)
    expect(create().loras).toEqual([])
    calls[1].resolve([]) // the server chosen now does not list it
    await started
    expect(create().loras).toEqual([])
    expect(sendTo().notices[0]).toMatchObject({ tone: 'warn', text: `ComfyUI does not list ${NEW_KREA.file}.`, action: 'retry' })
  })
  it('the answer of the server chosen now is used', async () => {
    h.fake.fake.state.sendTo.pending = [arrival()]
    const second = h.fake.fake.state.servers[1].id
    const calls = heldReads()
    const started = sendTo().start()
    await vi.waitFor(() => expect(calls).toHaveLength(1))
    create().setGpu(second)
    calls[0].resolve([])
    await vi.waitFor(() => expect(calls).toHaveLength(2))
    calls[1].resolve([NEW_KREA])
    await started
    expect(create().loras.map((e) => e.file)).toEqual([NEW_KREA.file])
    expect(sendTo().notices).toEqual([{ id: arrival().id, tone: 'ok', text: `Added ${NEW_KREA.file} to the LoRAs on this page.` }])
    expect(h.fake.fake.state.sendTo.done).toEqual([arrival().id])
  })
  it('the failure of the old server is not shown either', async () => {
    h.fake.fake.state.sendTo.pending = [arrival()]
    const second = h.fake.fake.state.servers[1].id
    const calls = heldReads()
    const started = sendTo().start()
    await vi.waitFor(() => expect(calls).toHaveLength(1))
    create().setGpu(second)
    calls[0].reject(new Error('The server did not answer.'))
    await vi.waitFor(() => expect(calls).toHaveLength(2))
    calls[1].resolve([NEW_KREA])
    await started
    expect(sendTo().notices[0].tone).toBe('ok')
  })
  it('it keeps changing: after 3 changes the message with Try again comes', async () => {
    h.fake.fake.state.sendTo.pending = [arrival()]
    const [first, second] = h.fake.fake.state.servers.map((s) => s.id)
    const calls = heldReads()
    const started = sendTo().start()
    const flip = [second, first, second]
    for (let i = 0; i < 3; i++) {
      await vi.waitFor(() => expect(calls).toHaveLength(i + 1))
      create().setGpu(flip[i])
      calls[i].resolve([NEW_KREA])
    }
    await started
    expect(calls).toHaveLength(3)
    expect(create().loras).toEqual([])
    expect(sendTo().notices[0]).toMatchObject({ tone: 'warn', action: 'retry' })
    expect(sendTo().notices[0].text).toContain('kept changing')
    expect(h.fake.fake.state.sendTo.done).toEqual([]) // still held by the main process
  })
  it('a change of recipe needs nothing: the LoRA goes to the recipe on the page and the note follows it', async () => {
    h.fake.fake.state.sendTo.pending = [arrival()]
    const calls = heldReads()
    const started = sendTo().start()
    await vi.waitFor(() => expect(calls).toHaveLength(1))
    create().selectRecipe('qwen21-base-t2i')
    calls[0].resolve([NEW_KREA])
    await started
    expect(calls).toHaveLength(1)
    expect(create().loras.map((e) => e.file)).toEqual([NEW_KREA.file])
    expect(sendTo().notices[0].hint).toMatch(/recipe here is /)
  })
})

describe('many messages', () => {
  const ids = (n: number) => Array.from({ length: n }, (_, i) => `17657800000${String(i).padStart(2, '0')}-rulz-trainer-abcdef${String(i).padStart(2, '0')}`)
  it('a message with a button is never dropped to make room (Open in Create)', async () => {
    setDialogProbe(() => true)
    h.fake.fake.state.sendTo.pending = ids(6).map((id, i) => arrival({ id, lora: `krea2/l${i}.safetensors` }))
    await sendTo().start()
    expect(sendTo().notices.map((n) => n.id)).toEqual(ids(6))
    expect(sendTo().notices.every((n) => n.action === 'open')).toBe(true)
    // another look at what the main process holds shows none of them twice
    await sendTo().pull()
    expect(sendTo().notices).toHaveLength(6)
    expect(h.fake.fake.state.sendTo.pending).toHaveLength(6)
  })
  it('the oldest ones without a button go first; the new one stays', async () => {
    setDialogProbe(() => true)
    const [a, b, c, p1, p2] = ids(5)
    h.fake.fake.state.sendTo.pending = [a, b, c].map((id, i) => arrival({ id, lora: `krea2/l${i}.safetensors` }))
    await sendTo().start()
    h.fake.fake.state.sendTo.pending.push(arrival({ id: p1, lora: undefined, problem: 'one' }))
    await sendTo().pull()
    expect(sendTo().notices.map((n) => n.id)).toEqual([a, b, c, p1])
    h.fake.fake.state.sendTo.pending.push(arrival({ id: p2, lora: undefined, problem: 'two' }))
    await sendTo().pull()
    expect(sendTo().notices.map((n) => n.id)).toEqual([a, b, c, p2]) // p1 (no button) went, not a, b or c
    // the dropped one was handed back already and does not come again
    await sendTo().pull()
    expect(sendTo().notices.map((n) => n.id)).toEqual([a, b, c, p2])
  })
  it('only messages with a button left: even a new message without one stays, and the list may be longer than 4', async () => {
    setDialogProbe(() => true)
    const all = ids(5)
    h.fake.fake.state.sendTo.pending = all.slice(0, 4).map((id, i) => arrival({ id, lora: `krea2/l${i}.safetensors` }))
    await sendTo().start()
    h.fake.fake.state.sendTo.pending.push(arrival({ id: all[4], lora: undefined, problem: 'new' }))
    await sendTo().pull()
    expect(sendTo().notices.map((n) => n.id)).toEqual(all)
  })
})
