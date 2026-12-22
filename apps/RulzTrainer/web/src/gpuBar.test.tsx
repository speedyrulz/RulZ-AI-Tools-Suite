// @vitest-environment happy-dom
// The GPUs and memory: the model the left rail's meters read, and the bar a phone shows under its top bar.
import { act, createElement } from 'react'
import { createRoot } from 'react-dom/client'
import { afterEach, describe, expect, it } from 'vitest'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { GPUBAR_KEY, GpuBarView, gpuBarModel, gpuBarShort, shortGpuLabel } from './GpuBar'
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
  afterEach(() => localStorage.removeItem(GPUBAR_KEY))
  it('draws the chips, and nothing before a reading', async () => {
    const host = document.createElement('div')
    document.body.appendChild(host)
    const root = createRoot(host)
    await act(async () => { root.render(createElement(GpuBarView, { gpus: null })) })
    expect(host.innerHTML).toBe('')
    await act(async () => { root.render(createElement(GpuBarView, { gpus: reading })) })
    await act(async () => { (host.querySelector('.rz-gpubar__fold') as HTMLButtonElement).click() })
    expect(host.querySelectorAll('.rp-gpu')).toHaveLength(3)
    expect(host.textContent).toContain('Memory 40.5 / 96 GB')
    act(() => root.unmount())
    host.remove()
    localStorage.removeItem(GPUBAR_KEY)
  })
  it('is one line until it is tapped, and the browser keeps it open', async () => {
    localStorage.removeItem(GPUBAR_KEY)
    const host = document.createElement('div')
    document.body.appendChild(host)
    let root = createRoot(host)
    await act(async () => { root.render(createElement(GpuBarView, { gpus: reading })) })
    const fold = () => host.querySelector('.rz-gpubar__fold') as HTMLButtonElement
    expect(host.querySelectorAll('.rp-gpu')).toHaveLength(0)
    expect(host.querySelector('.rz-gpubar__line')?.textContent).toBe('VRAM 6.5/16 · 11.5/16 GB · Mem 41/96 GB')
    expect(fold().getAttribute('aria-expanded')).toBe('false')
    expect(fold().getAttribute('aria-label')).toBe('Show the GPUs and memory: VRAM 6.5/16 · 11.5/16 GB · Mem 41/96 GB')
    expect(host.querySelector('.rz-gpubar')?.hasAttribute('data-open')).toBe(false)
    await act(async () => { fold().click() })
    expect(host.querySelectorAll('.rp-gpu')).toHaveLength(3)
    expect(fold().getAttribute('aria-expanded')).toBe('true')
    expect(host.querySelector('.rz-gpubar')?.hasAttribute('data-open')).toBe(true)
    expect(localStorage.getItem(GPUBAR_KEY)).toBe('open')
    // the next page load starts open
    act(() => root.unmount())
    root = createRoot(host)
    await act(async () => { root.render(createElement(GpuBarView, { gpus: reading })) })
    expect(host.querySelectorAll('.rp-gpu')).toHaveLength(3)
    await act(async () => { fold().click() })
    expect(host.querySelectorAll('.rp-gpu')).toHaveLength(0)
    expect(localStorage.getItem(GPUBAR_KEY)).toBeNull()
    act(() => root.unmount())
    host.remove()
  })
  it('says the folded line by how many GPUs there are', () => {
    const gpu = (index: number, used: number | null, total: number | null) => ({ index, name: 'RTX', vram_used: used, vram_total: total, load: 0 })
    const of = (gpus: unknown[], ram?: unknown) => gpuBarShort({ gpus, ram } as unknown as GpusData)
    expect(of([gpu(0, 0, 16384)], { used: 20, total: 96 })).toBe('VRAM 0.0/16 GB · Mem 20/96 GB')
    expect(of([gpu(0, 1024, 24576), gpu(1, 2048, 24576), gpu(2, 0, 24576), gpu(3, 512, 24576)], { used: 100.4, total: 256 })).toBe('4 GPUs · VRAM 3.5/96 GB · Mem 100/256 GB')
    expect(of([gpu(0, null, null)], { used: 8, total: 32 })).toBe('1 GPU · Mem 8/32 GB')
    expect(of([], { used: 8, total: 32 })).toBe('Mem 8/32 GB')
    expect(of([gpu(0, 0, 16384)])).toBe('VRAM 0.0/16 GB')
    expect(gpuBarShort(null)).toBe('')
  })
  it('gives each GPU a short name for a phone, so the bar can wrap instead of scrolling sideways', async () => {
    expect(shortGpuLabel('GPU 0 NVIDIA GeForce RTX 5060 Ti')).toBe('GPU 0 RTX 5060 Ti')
    expect(shortGpuLabel('GPU 1 AMD Radeon RX 7900')).toBe('GPU 1 RX 7900')
    const host = document.createElement('div')
    document.body.appendChild(host)
    const root = createRoot(host)
    await act(async () => { root.render(createElement(GpuBarView, { gpus: reading })) })
    await act(async () => { (host.querySelector('.rz-gpubar__fold') as HTMLButtonElement).click() })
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
  it('the folded line is cut short with an ellipsis, never wider than the phone', () => {
    const css = readFileSync(join(__dirname, 'styles.css'), 'utf8')
    expect(css).toMatch(/\.rz-gpubar__line \{[^}]*min-width: 0;[^}]*overflow: hidden;[^}]*text-overflow: ellipsis;[^}]*white-space: nowrap/)
    expect(css).toMatch(/\.rz-gpubar__fold \{[^}]*min-height: 36px/)
  })
})

describe('what stays put on a phone (4.139.0)', () => {
  const phoneBlock = (file: string, from = 0) => {
    const css = readFileSync(join(__dirname, file), 'utf8')
    const at = css.indexOf('@media (max-width: 699.98px)', from)
    return css.slice(at)
  }
  it('the Start bar is slimmer than on a tablet', () => {
    const css = readFileSync(join(__dirname, 'guided.css'), 'utf8')
    expect(css).toMatch(/\.tp-bar \{[^}]*min-height: 72px/)
    const phone = css.slice(css.lastIndexOf('@media (max-width: 699.98px)'))
    expect(phone).toMatch(/\.tp-bar \{[^}]*min-height: 60px/)
    expect(phone).toMatch(/\.tp-bar \.tp-bar__start \{[^}]*height: 48px/)
  })
  it('the Runs list scrolls its filters away with the runs', () => {
    const phone = phoneBlock('runs.css')
    expect(phone).toMatch(/\.rn\.rn--list \{[^}]*overflow-y: auto/)
    expect(phone).toMatch(/\.rn\.rn--list > \.rn-scroll \{[^}]*overflow: visible/)
  })
  it('All settings keeps its head\'s look inside the part that scrolls', () => {
    expect(readFileSync(join(__dirname, 'allSettings.css'), 'utf8')).toMatch(/\.tp > \.tp-head, \.tp-cols--all > \.tp-head \{/)
  })
})
