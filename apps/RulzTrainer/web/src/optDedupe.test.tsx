// @vitest-environment happy-dom
// One `fleet` topic hook with one kept value (useRuns.useFleetTopic, read by the Runs list and the GPUs instances), cleared by
// both pages' forget functions; and the exports that nothing used are gone.
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, describe, expect, it, vi } from 'vitest'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

vi.mock('./store', async (orig) => ({ ...(await orig<typeof import('./store')>()), useLiveTopics: () => {} }))

const { emitTopic } = await import('./liveBus')
const runs = await import('./useRuns')
const gpus = await import('./useGpus')

let root: Root | null = null
function mount<T>(fn: () => T): { last: () => T; unmount: () => void } {
  const seen: T[] = []
  function Probe() {
    seen.push(fn())
    return null
  }
  const host = document.createElement('div')
  document.body.appendChild(host)
  root = createRoot(host)
  act(() => root!.render(createElement(Probe)))
  const r = root
  return { last: () => seen[seen.length - 1], unmount: () => act(() => r.unmount()) }
}
afterEach(() => {
  runs.forgetRunsList()
  gpus.forgetGpuRoutes()
})

const TOPIC = { available: true, instances: [], runs: {} }

describe('the fleet topic hook', () => {
  it('is defined once: the GPUs hooks module has none of its own', () => {
    expect('useFleetTopic' in gpus).toBe(false)
  })

  it('keeps its last value for the next page, whichever page asked first', () => {
    const a = mount(() => runs.useFleetTopic(true))
    expect(a.last()).toBeNull()
    act(() => emitTopic('fleet', TOPIC))
    expect(a.last()).toEqual(TOPIC)
    a.unmount()
    expect(mount(() => runs.useFleetTopic(true)).last()).toEqual(TOPIC)
  })

  it('gives nothing while it is not asked, and reads the same topic whatever shape the page names', () => {
    const m = mount(() => runs.useFleetTopic<{ available: boolean; extra?: number }>(false))
    act(() => emitTopic('fleet', { available: true, extra: 3 }))
    expect(m.last()).toBeNull()
  })

  it('both forget functions clear the one kept value', () => {
    act(() => { const m = mount(() => runs.useFleetTopic(true)); emitTopic('fleet', TOPIC); m.unmount() })
    gpus.forgetGpuRoutes()
    expect(mount(() => runs.useFleetTopic(true)).last()).toBeNull()
    act(() => { const m = mount(() => runs.useFleetTopic(true)); emitTopic('fleet', TOPIC); m.unmount() })
    runs.forgetRunsList()
    expect(mount(() => runs.useFleetTopic(true)).last()).toBeNull()
  })
})

describe('the exports that nothing used', () => {
  const gone: [string, string[]][] = [
    ['./blockOpen', ['isBlockOpen']],
    ['./clarityModel', ['softerAt', 'CLARITY_COMPARE_KINDS']],
    ['./compareModel', ['AFTER_RACE_NOTE']],
    ['./conflictsModel', ['NO_CONFLICTS']],
    ['./datasetStore', ['anythingUnsaved']],
    ['./gpusModel', ['LOCAL_ONLY_ACTIONS']],
    ['./guideCalls', ['refusalNote']],
    ['./kept', ['forgetChoice']],
    ['./runsModel', ['moveTarget']],
    ['./searchModel', ['entryHref']],
    ['./testsModel', ['freeGpus']],
    ['./testStore', ['clearForm', 'keyHeld']],
    ['./useGpus', ['useMachines', 'setAccept']],
    ['./xaxis', ['NO_CLOCK_NOTE']]
  ]
  it.each(gone)('%s no longer exports %j', async (file, names) => {
    const mod = (await import(/* @vite-ignore */ file)) as Record<string, unknown>
    for (const n of names) expect(n in mod).toBe(false)
  })
})
