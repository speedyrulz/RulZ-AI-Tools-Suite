import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { basisText } from './xaxis'
import { copyToast, lorablocks } from './FilesView'
import { afterSaved } from './SettingsPage'
import type { SavedFile } from './runTypes'

const f = (name: string): SavedFile => ({ name, url: '', size: 1, modified: null, step: null, kind: 'lora', likeness: null, best: false })

describe('copyToast', () => {
  it('words a copy like the classic', () => {
    expect(copyToast({ result: 'copied', copied: ['E:/ComfyUI/loras/finished-elena_2.safetensors'], note: 'n' }, 'x')).toEqual({ main: 'Copied finished-elena_2.safetensors to E:/ComfyUI/loras', note: 'n' })
  })
  it('words a file that is already there', () => {
    expect(copyToast({ result: 'same', targets: ['E:/c/a.safetensors'] }, 'a').main).toBe('Already in ComfyUI: E:/c/a.safetensors')
    expect(copyToast({ result: 'same', targets: ['E:/c/high.safetensors', 'E:\\c\\low.safetensors'] }, 'a').main).toBe('Already in ComfyUI: high.safetensors, low.safetensors')
  })
})

describe('lorablocks', () => {
  it('puts single-file groups in one LoRA files block and a pair in its own', () => {
    const b = lorablocks([{ title: 'Final', files: [f('a')] }, { title: 'Experts', files: [f('h'), f('l')] }, { title: 'Best', files: [f('b')] }])
    expect(b.map((x) => x.title)).toEqual(['LoRA files', 'Experts'])
    expect(b[0].groups[0].files.map((x) => x.name)).toEqual(['a', 'b'])
  })
})

describe('afterSaved', () => {
  it('names the action', () => {
    expect(afterSaved('nothing')).toBe('Saved: the PC does nothing when the queue ends.')
    expect(afterSaved('hibernate')).toBe('Saved: the PC hibernates when the queue ends.')
    expect(afterSaved('shutdown')).toBe('Saved: the PC shuts down when the queue ends.')
    expect(afterSaved('command')).toBe('Saved: the PC runs your command when the queue ends.')
  })
})

describe('basisText', () => {
  it('names the chart basis', () => {
    expect(basisText('time')).toBe('training time')
    expect(basisText('step')).toBe('step')
  })
})

describe('touch block of runs.css', () => {
  const css = readFileSync('src/runs.css', 'utf8').split('\r\n').join('\n')
  const touch = css.slice(css.indexOf('@media (pointer: coarse)'))
  it('lets the run name link paint over the tick box hit area and keeps the card gap wider than its reach', () => {
    expect(touch).toContain('.rn-name, .rn-card__name > a { position: relative;')
    expect(touch).toContain('.rn-card__top { gap: var(--space-4); }')
  })
})
