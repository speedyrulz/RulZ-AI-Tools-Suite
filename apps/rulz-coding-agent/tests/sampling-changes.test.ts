// Quick changes to a model's settings, made while an earlier one is still being written to disk, are all kept.
import { describe, expect, it, vi } from 'vitest'
import { samplingSaver, withSampling } from '../src/renderer/src/lib/sampling'
import { DEFAULT_SETTINGS } from '../src/shared/defaults'
import type { AppSettings } from '../src/shared/types'

/** Like the main process: a new setting counts at once, and the answer comes only after the disk write. */
function slowMain(modelSampling: AppSettings['modelSampling'] = {}) {
  let settings: AppSettings = { ...DEFAULT_SETTINGS, modelSampling }
  const disk: (() => void)[] = []
  return {
    get: async () => settings,
    save: vi.fn(async (patch: Partial<AppSettings>) => {
      settings = { ...settings, ...patch }
      await new Promise<void>((done) => disk.push(done))
    }),
    now: () => settings.modelSampling,
    fromPhone: (m: AppSettings['modelSampling']) => (settings = { ...settings, modelSampling: m })
  }
}

describe('changing model settings quickly', () => {
  it('keeps every change while the disk is still busy with the first', async () => {
    const main = slowMain({ other: { topK: 5 } })
    const change = samplingSaver(main.get, main.save, vi.fn())
    // What the form does: a number, a choice, and the number again when its box loses the focus.
    void change((all) => withSampling(all, 'm', 'temperature', 0.3))
    void change((all) => withSampling(all, 'm', 'thinking', 'off'))
    await change((all) => withSampling(all, 'm', 'temperature', 0.3))
    expect(main.now()).toEqual({ other: { topK: 5 }, m: { temperature: 0.3, thinking: 'off' } })
    expect(main.save).toHaveBeenCalledTimes(3) // none of the disk writes has finished
  })

  it('keeps what the phone changed meanwhile', async () => {
    const main = slowMain()
    const change = samplingSaver(main.get, main.save, vi.fn())
    await change((all) => withSampling(all, 'm', 'temperature', 0.3))
    main.fromPhone({ m: { temperature: 0.3, topP: 0.9 } })
    await change((all) => withSampling(all, 'm', 'topK', 40))
    expect(main.now()).toEqual({ m: { temperature: 0.3, topP: 0.9, topK: 40 } })
  })

  it('says when a change fails, and still makes the next one', async () => {
    const main = slowMain()
    const failed = vi.fn()
    const get = vi.fn(main.get).mockRejectedValueOnce(new Error('gone'))
    const change = samplingSaver(get, main.save, failed)
    void change((all) => withSampling(all, 'm', 'topP', 0.5))
    await change((all) => withSampling(all, 'm', 'topK', 40))
    expect(failed).toHaveBeenCalledTimes(1)
    expect(main.now()).toEqual({ m: { topK: 40 } })
  })

  it('emptying a setting takes it out, and the last one takes the model out', () => {
    expect(withSampling({ m: { topK: 4, topP: 1 } }, 'm', 'topK', undefined)).toEqual({ m: { topP: 1 } })
    expect(withSampling({ m: { reasoningEffort: 'low' }, n: { topK: 1 } }, 'm', 'reasoningEffort', undefined)).toEqual({ n: { topK: 1 } })
  })
})
