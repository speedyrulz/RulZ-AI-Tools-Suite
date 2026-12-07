import { describe, expect, it } from 'vitest'
import { HOTKEY_TAKEN, QuickKey } from '../src/main/quickKey'

function fake(allowed = true, taken: string[] = []) {
  const calls: string[] = []
  const files: Record<string, string> = {}
  const key = new QuickKey({
    allowed,
    register: (a) => {
      calls.push(`register ${a}`)
      if (a === 'Ctrl+Alt+Throw') throw new Error('bad')
      return !taken.includes(a)
    },
    unregister: (a) => calls.push(`unregister ${a}`),
    onPress: () => calls.push('press'),
    previewFile: 'hotkey-preview.json',
    log: () => undefined,
    writeFile: (path, text) => {
      files[path] = text
    }
  })
  return { key, calls, files }
}

describe('QuickKey', () => {
  it("in 'off' mode (no preview file) nothing is registered and nothing written", () => {
    const files: Record<string, string> = {}
    const calls: string[] = []
    const key = new QuickKey({
      allowed: false,
      register: () => {
        calls.push('register')
        return true
      },
      unregister: () => calls.push('unregister'),
      onPress: () => undefined,
      previewFile: null,
      log: () => undefined,
      writeFile: (path, text) => {
        files[path] = text
      }
    })
    key.start('Ctrl+Alt+Space')
    expect(key.change('Ctrl+Alt+Shift+F9')).toBe(true)
    expect(key.change(null)).toBe(true)
    expect(calls).toEqual([])
    expect(files).toEqual({})
  })

  it('registers nothing before the launcher stays (a headless start), and lets the setting be saved', () => {
    const f = fake()
    expect(f.key.change('Ctrl+Alt+Space')).toBe(true)
    expect(f.calls).toEqual([])
  })

  it('registers the saved key at start, and a taken one keeps the setting and gives the error', () => {
    const ok = fake()
    ok.key.start('Ctrl+Alt+Space')
    expect(ok.calls).toEqual(['register Ctrl+Alt+Space'])
    expect(ok.key.error()).toBeNull()
    const bad = fake(true, ['Ctrl+Alt+Space'])
    bad.key.start('Ctrl+Alt+Space')
    expect(bad.key.error()).toBe(HOTKEY_TAKEN)
    expect(HOTKEY_TAKEN).toBe('Another program already uses that key combination. Choose another.')
  })

  it('a change registers the new key, then lets the old one go', () => {
    const f = fake()
    f.key.start('Ctrl+Alt+A')
    expect(f.key.change('Ctrl+Alt+B')).toBe(true)
    expect(f.calls).toEqual(['register Ctrl+Alt+A', 'register Ctrl+Alt+B', 'unregister Ctrl+Alt+A'])
    // The same key again does nothing.
    expect(f.key.change('Ctrl+Alt+B')).toBe(true)
    expect(f.calls).toHaveLength(3)
  })

  it('a taken (or throwing) key is refused and the old one is never let go', () => {
    const f = fake(true, ['Ctrl+Alt+B'])
    f.key.start('Ctrl+Alt+A')
    expect(f.key.change('Ctrl+Alt+B')).toBe(false)
    expect(f.calls).toEqual(['register Ctrl+Alt+A', 'register Ctrl+Alt+B'])
    expect(f.key.change('Ctrl+Alt+Throw')).toBe(false)
    expect(f.calls).not.toContain('unregister Ctrl+Alt+A')
    // Still the registered one: changing to it again is a no-op that succeeds.
    const n = f.calls.length
    expect(f.key.change('Ctrl+Alt+A')).toBe(true)
    expect(f.calls).toHaveLength(n)
  })

  it('a key that failed at start can be tried again, and clearing removes the error', () => {
    const f = fake(true, ['Ctrl+Alt+A'])
    f.key.start('Ctrl+Alt+A')
    expect(f.key.error()).toBe(HOTKEY_TAKEN)
    expect(f.key.change(null)).toBe(true)
    expect(f.key.error()).toBeNull()
  })

  it('without permission (a dev or test run) nothing is registered: the key goes to the preview file', () => {
    const f = fake(false)
    f.key.start('Ctrl+Alt+Space')
    expect(f.calls).toEqual([])
    expect(JSON.parse(f.files['hotkey-preview.json']).key).toBe('Ctrl+Alt+Space')
    expect(f.key.change('Ctrl+Alt+Shift+F9')).toBe(true)
    expect(JSON.parse(f.files['hotkey-preview.json']).key).toBe('Ctrl+Alt+Shift+F9')
    expect(f.key.change(null)).toBe(true)
    expect(JSON.parse(f.files['hotkey-preview.json']).key).toBeNull()
    expect(f.calls).toEqual([])
  })

  it('stop unregisters', () => {
    const f = fake()
    f.key.start('Ctrl+Alt+A')
    f.key.stop()
    expect(f.calls).toEqual(['register Ctrl+Alt+A', 'unregister Ctrl+Alt+A'])
  })
})
