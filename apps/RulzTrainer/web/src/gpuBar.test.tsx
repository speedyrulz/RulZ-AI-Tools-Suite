// @vitest-environment happy-dom
// The GPUs and memory: the model the left rail's meters read, and the bar a phone shows under its top bar.
import { act, createElement } from 'react'
import { createRoot } from 'react-dom/client'
import { describe, expect, it } from 'vitest'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { GpuBarView, gpuBarModel, shortGpuLabel } from './GpuBar'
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
  it('gives each GPU a short name for a phone, so the bar can wrap instead of scrolling sideways', async () => {
    expect(shortGpuLabel('GPU 0 NVIDIA GeForce RTX 5060 Ti')).toBe('GPU 0 RTX 5060 Ti')
    expect(shortGpuLabel('GPU 1 AMD Radeon RX 7900')).toBe('GPU 1 RX 7900')
    const host = document.createElement('div')
    document.body.appendChild(host)
    const root = createRoot(host)
    await act(async () => { root.render(createElement(GpuBarView, { gpus: reading })) })
    expect([...host.querySelectorAll('.rz-gpubar__short')].map((n) => n.textContent)).toEqual(['GPU 0 RTX 5060 Ti', 'GPU 1 RTX 4060 Ti'])
    expect([...host.querySelectorAll('.rz-gpubar__long')].map((n) => n.textContent)[0]).toBe('GPU 0 NVIDIA GeForce RTX 5060 Ti')
    act(() => root.unmount())
    host.remove()
  })
  it('the phone rule wraps the bar and does not scroll it sideways', () => {
    const css = readFileSync(join(__dirname, 'styles.css'), 'utf8')
    const phone = css.slice(css.indexOf('@media (max-width: 767px)', css.indexOf('.rz-gpubar {')))
    const rule = phone.slice(0, phone.search(/\}\s*\}/) + 1)
    expect(rule).toMatch(/\.rz-gpubar \{[^}]*flex-wrap: wrap/)
    expect(rule).not.toMatch(/overflow-x/)
    expect(rule).not.toMatch(/nowrap/)
  })
})
