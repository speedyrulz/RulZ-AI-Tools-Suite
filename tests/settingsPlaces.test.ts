import { sep } from 'node:path'
import { describe, expect, it } from 'vitest'
import { settingsPlaces } from '../src/main/settingsPlaces'
import { checkField } from '../src/shared/settingsCheck'
import type { AppView } from '../src/shared/types'

const base = { env: { LOCALAPPDATA: 'C:\\U\\Local', RULZ_DATA_DIR: 'D:\\real' }, home: 'C:\\U', appData: 'C:\\U\\Roaming', userData: 'C:\\U\\Roaming\\Suite', temp: 'C:\\T' }
const view = { app: { id: 'llm-trainer' }, installed: { dir: 'D:\\Apps\\LLM Trainer' } } as unknown as AppView

describe('where settings are looked for', () => {
  it('the installed launcher uses the real places', () => {
    const p = settingsPlaces({ ...base, real: true })
    expect(p).toMatchObject({ home: 'C:\\U', appData: 'C:\\U\\Roaming', localAppData: 'C:\\U\\Local', userData: base.userData })
    expect(p.registry).not.toBeNull()
    expect(p.views([view])[0].installed?.dir).toBe('D:\\Apps\\LLM Trainer')
  })

  it('any other run stays in its own folder: no real place, variable, app folder or registry', () => {
    const p = settingsPlaces({ ...base, real: false })
    const demo = `${base.userData}${sep}demo-settings`
    for (const path of [p.home, p.appData, p.localAppData, p.userData, p.views([view])[0].installed!.dir]) expect(path.startsWith(demo)).toBe(true)
    expect(p.env).toEqual({})
    expect(p.registry).toBeNull()
    expect(p.views([{ ...view, installed: null } as unknown as AppView])[0].installed).toBeNull()
  })
})

describe('tabs', () => {
  const field = (kind: object): never => ({ path: ['a'], kind, cls: 'auto', label: 'A' }) as never
  it('may stand in a longer text, not in a one-line text or an address', () => {
    expect(checkField(field({ t: 'text', max: 100, lines: true }), 'one\n\ttwo')).toMatchObject({ ok: true, value: 'one\n\ttwo' })
    expect(checkField(field({ t: 'text', max: 100 }), 'one\ttwo').ok).toBe(false)
    expect(checkField(field({ t: 'url', lines: true }), 'http://127.0.0.1:80\t80/').ok).toBe(false)
  })
})
