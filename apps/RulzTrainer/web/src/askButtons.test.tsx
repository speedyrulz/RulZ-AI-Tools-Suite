// @vitest-environment happy-dom
// Save now and Sample now on the run page: on only for what the trainer's status says it takes, off with the reason,
// and sent to this PC's run or through the Fleet to the instance.
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { AskButtons, askRefusal, NOT_NOW } from './AskButtons'
import { askLine } from './remoteModel'
import type { RunStatusData } from './runTypes'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

let root: Root | null = null
let host: HTMLElement | null = null

async function show(props: Partial<Parameters<typeof AskButtons>[0]>): Promise<HTMLButtonElement[]> {
  host ??= document.body.appendChild(document.createElement('div'))
  root ??= createRoot(host)
  await act(async () => { root!.render(createElement(AskButtons, { id: 'history:a', status: null, fleet: false, off: false, ...props })) })
  return [...host.querySelectorAll('button')]
}

afterEach(async () => {
  await act(async () => { root?.unmount() })
  host?.remove()
  root = host = null
  vi.unstubAllGlobals()
})

const both: RunStatusData = { requests: { save: '', sample: '' } }

function server(status = 200, body: unknown = { ok: true, message: 'The LoRA will be saved after the current step.' }) {
  const calls: { path: string; method?: string; body?: string }[] = []
  vi.stubGlobal('fetch', async (path: string, init: RequestInit) => {
    calls.push({ path, method: init.method, body: init.body as string | undefined })
    return new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } })
  })
  return calls
}

describe('Save now and Sample now', () => {
  it('are off with the reason until the trainer says it takes them', async () => {
    expect(askRefusal(null, 'save')).toBe(NOT_NOW)
    expect(askRefusal({}, 'save')).toBe(NOT_NOW)
    expect(askRefusal({ requests: null }, 'sample')).toBe(NOT_NOW)
    expect(askRefusal(null, 'save', true)).toContain('on the instance')
    expect(askRefusal(both, 'save')).toBe('')
    expect(askRefusal(both, 'save', true)).toBe('')
    let [save, sample] = await show({ status: {} })
    expect(save.disabled && sample.disabled).toBe(true)
    expect(save.title).toBe(NOT_NOW)
    ;[save, sample] = await show({ status: { requests: { save: '', sample: 'This run has no sample prompts.' } } })
    expect(save.disabled).toBe(false)
    expect(sample.disabled).toBe(true)
    expect(sample.title).toBe('This run has no sample prompts.')
    ;[save, sample] = await show({ status: both, off: true })
    expect(save.disabled && sample.disabled).toBe(true)
  })

  it('ask this PC for its own run and the Fleet for one on an instance', async () => {
    const calls = server()
    let [save, sample] = await show({ status: both })
    await act(async () => { save.click() })
    await act(async () => { sample.click() })
    const asked = vi.fn()
    ;[save, sample] = await show({ id: 'fleet:k', status: both, fleet: true, onAsked: asked })
    await act(async () => { sample.click() })
    expect(calls).toEqual([
      { path: '/api/v1/runs/history%3Aa/save-now', method: 'POST', body: undefined },
      { path: '/api/v1/runs/history%3Aa/sample-now', method: 'POST', body: undefined },
      { path: '/api/v1/runs/fleet%3Ak/fleet/ask', method: 'POST', body: '{"what":"sample"}' }
    ])
    expect(asked).toHaveBeenCalledTimes(1)
  })

  it('come back on after a refusal', async () => {
    server(409, { error: 'state', message: 'Save now: The run is stopping: it saves the LoRA by itself.' })
    const [save] = await show({ status: both })
    await act(async () => { save.click() })
    expect(save.disabled).toBe(false)
  })
})

describe('what became of one sent to an instance', () => {
  it('says so in words', () => {
    expect(askLine(null, 1)).toBeNull()
    expect(askLine({ what: 'save', state: 'sending', note: null, error: null, at: 1 }, 1)?.text).toBe('Save now: asking the instance.')
    const no = askLine({ what: 'sample', state: 'refused', note: null, error: 'This run has no sample prompts.', at: 1 }, 1)
    expect(no?.tone).toBe('err')
    expect(no?.text).toContain('no sample prompts')
  })

  it("gives the instance's own answer, in words that are still true hours later", () => {
    // a full fine-tune saves at the end of its cycle: only its instance knows
    const note = 'The fine-tune will be saved at the end of its cycle, when every window has trained alike.'
    expect(askLine({ what: 'save', state: 'sent', note, error: null, at: 1 }, 7201)).toEqual({
      text: `Save now was asked for 2 h 00 min ago. The instance answered: ${note}`, tone: 'info'
    })
  })

  it('does not call a lost answer a refusal', () => {
    const note = 'No answer came back: it may have arrived. Look for the new file before asking again.'
    const line = askLine({ what: 'sample', state: 'unknown', note, error: 'client_loop: send disconnect', at: 1 }, 7201)
    expect(line).toEqual({ text: `Sample now was asked for 2 h 00 min ago. ${note} (client_loop: send disconnect)`, tone: 'info' })
  })
})
