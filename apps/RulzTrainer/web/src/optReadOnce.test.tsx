// @vitest-environment happy-dom
// A page that opens reads its answer once: the topic's first word, which comes while that read is still out, starts a
// second one only when the answer turns out to be older than it.
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, describe, expect, it, vi } from 'vitest'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true
const answers: ((v: unknown) => void)[] = []
vi.mock('./api', async (orig) => ({ ...(await orig<typeof import('./api')>()), getJson: () => new Promise((r) => { answers.push(r) }) }))
vi.mock('./store', async (orig) => ({ ...(await orig<typeof import('./store')>()), useLiveTopics: () => {} }))

const { emitTopic } = await import('./liveBus')
const { forgetRunsList, useRunPictures, useRunsList } = await import('./useRuns')

let root: Root | null = null
let data: unknown = null
const mount = (hook: () => { data: unknown }) => {
  const Probe = () => { data = hook().data; return null }
  root = createRoot(document.createElement('div'))
  act(() => root!.render(createElement(Probe)))
}
const answer = (n: number, v: unknown) => act(async () => { answers[n](v) })
const topic = (name: string, rev: string) => act(() => emitTopic(name, { rev }))

afterEach(() => {
  act(() => root?.unmount())
  forgetRunsList()
  answers.length = 0
  data = null
})

const CASES: [string, string, () => { data: unknown }, (rev: string) => object][] = [
  ['the runs list', 'runs', useRunsList, (rev) => ({ rev, runs: [] })],
  ['the pictures', 'run.images', () => useRunPictures('history:a', true), (rev) => ({ rev: `other-${rev}`, images_rev: rev, source: 'folder', probes: [], samples: [], newest: [] })]
]

describe.each(CASES)('%s', (_name, name, hook, make) => {
  it('is read once when the topic says what the answer holds, however often it says it', async () => {
    mount(hook)
    topic(name, '1')
    expect(answers).toHaveLength(1)
    await answer(0, make('1'))
    expect(data).toEqual(make('1'))
    topic(name, '1') // (a new subscription sends every topic's value again)
    expect(answers).toHaveLength(1)
  })

  it('is read again when it changed while it was read, and at each change after that', async () => {
    mount(hook)
    topic(name, '2')
    await answer(0, make('1'))
    expect(data).toEqual(make('1')) // shown at once
    expect(answers).toHaveLength(2)
    await answer(1, make('2'))
    expect(data).toEqual(make('2'))
    expect(answers).toHaveLength(2)
    topic(name, '3')
    expect(answers).toHaveLength(3)
  })

  it('is read again when the first read went silent', () => {
    const now = vi.spyOn(Date, 'now')
    mount(hook)
    const t = Date.now()
    now.mockReturnValue(t + 11000)
    topic(name, '2')
    expect(answers).toHaveLength(2)
    now.mockRestore()
  })
})
