// The run page's small rules of 4.138.0: the stored picture size of the Pictures tab, and the names of the best files.
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { bestWord } from './FilesView'
import { readSize, SIZE_DEFAULT, SIZE_KEY, SIZE_MAX, SIZE_MIN, SIZE_STEP } from './PicturesView'

const css = (name: string) => readFileSync(join(__dirname, name), 'utf8').replace(/\/\*[\s\S]*?\*\//g, '')

describe('the picture size of the Pictures tab', () => {
  const store = (v: string | null) => ({ getItem: (k: string) => (k === SIZE_KEY ? v : null) })

  it('is 280 px until it is set, and stays inside 100 to 640 on a step of 20', () => {
    expect([SIZE_MIN, SIZE_MAX, SIZE_STEP, SIZE_DEFAULT]).toEqual([100, 640, 20, 280])
    expect(readSize(store(null))).toBe(280)
    expect(readSize(store(''))).toBe(280)
    expect(readSize(store('big'))).toBe(280)
    expect(readSize(store('160'))).toBe(160)
    expect(readSize(store('171'))).toBe(180)
    expect(readSize(store('20'))).toBe(100)
    expect(readSize(store('5000'))).toBe(640)
    expect(readSize({ getItem: () => { throw new Error('blocked') } })).toBe(280)
  })

  it('sizes the tiles from the slider and never wider than the page', () => {
    expect(css('runs.css')).toMatch(/\.pv-grid \{[^}]*grid-template-columns: repeat\(auto-fill, minmax\(min\(var\(--pv-size, 280px\), 100%\), 1fr\)\)/)
  })

  it('shows the whole of a picture that is not square (nothing is cut off)', () => {
    expect(css('runPage.css')).toMatch(/\.rp-pic img \{[^}]*object-fit: contain/)
    expect(css('runPage.css')).not.toMatch(/\.rp-pic img \{[^}]*object-fit: cover/)
  })
})

describe('the badge of a best file', () => {
  it('says which best it is', () => {
    expect(bestWord('best')).toBe('Best')
    expect(bestWord('best_face')).toBe('Best face')
    expect(bestWord('best_body')).toBe('Best body')
    expect(bestWord('holdout_best')).toBe('Best held-out')
    expect(bestWord('anything else')).toBe('Best')
  })
})

describe('the bars of the GPUs cards', () => {
  it('give their fill a width (an inline fill has none)', () => {
    expect(css('gpus.css')).toMatch(/\.gp-run__bar > \.rz-progress__fill,\s*\.gp-send__bar > \.rz-progress__fill, \.gp-disk__bar > \.rz-progress__fill \{[^}]*display: block/)
  })
})
