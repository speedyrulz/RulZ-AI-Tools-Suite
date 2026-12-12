// @vitest-environment happy-dom
// The GPUs and memory bar under the top bar, on every page.
import { act, createElement } from 'react'
import { createRoot } from 'react-dom/client'
import { describe, expect, it } from 'vitest'
import { GpuBarView, gpuBarModel } from './GpuBar'
import type { GpusData } from './runTypes'

const reading = {
  gpus: [
    { index: 0, name: 'NVIDIA GeForce RTX 5060 Ti', vram_used: 6656, vram_total: 16384, load: 30 },
    { index: 1, name: 'NVIDIA GeForce RTX 4060 Ti', vram_used: 11776, vram_total: 16384, load: 35 }
  ],
  ram: { used: 40.5, total: 96 }
} as unknown as GpusData

describe('gpuBarModel', () => {
  it('one chip per GPU and the memory chip', () => {
    const m = gpuBarModel(reading)
    expect(m.lines.map((l) => [l.label, l.vram, l.load])).toEqual([
      ['GPU 0 NVIDIA GeForce RTX 5060 Ti', '6.5 / 16 GB', '30%'],
      ['GPU 1 NVIDIA GeForce RTX 4060 Ti', '11.5 / 16 GB', '35%']
    ])
    expect(m.memory).toBe('Memory 40.5 / 96 GB')
    expect(m.empty).toBe(false)
  })
  it('is empty before the first reading and without any data', () => {
    expect(gpuBarModel(null).empty).toBe(true)
    expect(gpuBarModel({ gpus: [] } as unknown as GpusData).empty).toBe(true)
  })
})

describe('GpuBarView', () => {
  it('draws the chips, and nothing before a reading', async () => {
    const host = document.createElement('div')
    document.body.appendChild(host)
    const root = createRoot(host)
    await act(async () => { root.render(createElement(GpuBarView, { gpus: null })) })
    expect(host.innerHTML).toBe('')
    await act(async () => { root.render(createElement(GpuBarView, { gpus: reading })) })
    expect(host.querySelectorAll('.rp-gpu')).toHaveLength(3)
    expect(host.textContent).toContain('Memory 40.5 / 96 GB')
    act(() => root.unmount())
    host.remove()
  })
})
