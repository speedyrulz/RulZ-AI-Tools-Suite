import { describe, expect, it, vi } from 'vitest'
import { PHONE_INVOKE } from '@shared/phone'
import type { TestSpec, TestStatus } from '@shared/types'
import { createHandlers, type IpcDeps } from '../src/main/ipc'
import { makeSettings } from './helpers/fakeRecipes'

const spec: TestSpec = {
  name: 'strength',
  base: makeSettings({ values: { prompt: 'a cat', seed: 11, steps: 4 }, loras: [{ file: 'a.safetensors', strength: 1, triggers: [] }] }),
  x: { kind: 'loraStrength', loraIndex: 0, values: [0, 1] },
  seeds: [11],
  gpu: 'both'
}

function makeDeps() {
  const gate = { hasPerson: vi.fn((id: string) => id === 'p1'), attach: vi.fn(() => true), gridSaved: vi.fn() }
  const tests = {
    previewExtend: vi.fn(async () => ({ cells: 2 })),
    extend: vi.fn(async () => ({ run: { id: 't2' }, cells: [], needsGrid: true })),
    // once a person is attached, the scoring holds the grid back
    list: vi.fn(() => [{ run: { id: 't2' }, cells: [], needsGrid: gate.attach.mock.calls.length === 0 }])
  }
  return { h: createHandlers({ tests, likeness: gate } as unknown as IpcDeps), gate, tests }
}

describe('the calls of an extended test', () => {
  it('are for the window only', () => {
    expect(PHONE_INVOKE.has('tests.previewExtend')).toBe(false)
    expect(PHONE_INVOKE.has('tests.extend')).toBe(false)
  })

  it('pass the checked arguments on, and score the new test when a person is chosen', async () => {
    const { h, gate, tests } = makeDeps()
    await h['tests.previewExtend']('t1', spec)
    expect(tests.previewExtend).toHaveBeenCalledWith('t1', spec)
    await h['tests.extend']('t1', spec, 0)
    expect(gate.attach).not.toHaveBeenCalled()
    const st = (await h['tests.extend']('t1', spec, 8, 'p1')) as TestStatus
    expect(tests.extend).toHaveBeenLastCalledWith('t1', spec, 8)
    expect(gate.attach).toHaveBeenCalledWith(st.run.id, 'p1')
    expect(st.needsGrid).toBe(false)
  })

  it('refuse what is not an id, a spec, a count or a known person, before anything is asked', () => {
    const { h, tests } = makeDeps()
    for (const bad of ['', '../x', 5, undefined, {}]) {
      expect(() => h['tests.previewExtend'](bad, spec), String(bad)).toThrow()
      expect(() => h['tests.extend'](bad, spec, 1), String(bad)).toThrow()
    }
    expect(() => h['tests.previewExtend']('t1', { ...spec, name: '' })).toThrow()
    expect(() => h['tests.extend']('t1', null, 1)).toThrow()
    for (const bad of [undefined, null, '8', -1, 1.5, NaN, Infinity, 401]) expect(() => h['tests.extend']('t1', spec, bad), String(bad)).toThrow(/number of pictures/i)
    for (const bad of ['nobody', '../x', 5]) expect(() => h['tests.extend']('t1', spec, 1, bad), String(bad)).toThrow()
    expect(tests.previewExtend).not.toHaveBeenCalled()
    expect(tests.extend).not.toHaveBeenCalled()
  })
})
