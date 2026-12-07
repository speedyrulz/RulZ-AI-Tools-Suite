import { describe, expect, it } from 'vitest'
import { acceleratorFromKey, acceleratorLabel, cleanAccelerator, type KeyPress } from '@shared/accelerator'

describe('cleanAccelerator', () => {
  it('accepts Ctrl, Alt or Win with one allowed key, in one spelling', () => {
    expect(cleanAccelerator('Ctrl+Alt+Space')).toBe('Ctrl+Alt+Space')
    expect(cleanAccelerator('alt+control+space')).toBe('Ctrl+Alt+Space')
    expect(cleanAccelerator('Ctrl+Alt+Shift+F9')).toBe('Ctrl+Alt+Shift+F9')
    expect(cleanAccelerator('Shift+Ctrl+k')).toBe('Ctrl+Shift+K')
    expect(cleanAccelerator('Super+1')).toBe('Super+1')
    expect(cleanAccelerator('Win+PageDown')).toBe('Super+PageDown')
    expect(cleanAccelerator('Alt+F24')).toBe('Alt+F24')
    expect(cleanAccelerator('Ctrl+Up')).toBe('Ctrl+Up')
    expect(cleanAccelerator('Ctrl+/')).toBe('Ctrl+/')
    expect(cleanAccelerator('Ctrl+Alt+Delete')).toBe('Ctrl+Alt+Delete')
  })

  it('refuses no modifier, Shift alone, two keys, repeats, unknown keys and junk', () => {
    for (const bad of [
      'Space',
      'A',
      'Shift+A',
      'Shift+F9',
      'Ctrl',
      'Ctrl+Alt',
      'Ctrl+A+B',
      'Ctrl+Ctrl+A',
      'Ctrl+F25',
      'Ctrl+F0',
      'Ctrl+Enter',
      'Ctrl+Escape',
      'Ctrl+Plus',
      'Ctrl++',
      'Ctrl+',
      '+A',
      'Ctrl+ +A',
      'Hyper+A',
      '',
      null,
      undefined,
      42,
      ['Ctrl', 'A'],
      {},
      `Ctrl+${'A'.repeat(80)}`
    ]) {
      expect(cleanAccelerator(bad), JSON.stringify(bad)).toBeNull()
    }
  })
})

describe('acceleratorLabel', () => {
  it('calls the Windows key Win', () => {
    expect(acceleratorLabel('Ctrl+Alt+Space')).toBe('Ctrl+Alt+Space')
    expect(acceleratorLabel('Super+Shift+K')).toBe('Win+Shift+K')
  })
})

function press(code: string, key: string, mods: Partial<KeyPress> = {}): KeyPress {
  return { code, key, ctrlKey: false, altKey: false, shiftKey: false, metaKey: false, ...mods }
}

describe('acceleratorFromKey', () => {
  it('turns a key press into the accelerator and its text', () => {
    expect(acceleratorFromKey(press('Space', ' ', { ctrlKey: true, altKey: true }))).toEqual({
      kind: 'ok',
      accelerator: 'Ctrl+Alt+Space',
      label: 'Ctrl+Alt+Space'
    })
    expect(acceleratorFromKey(press('F9', 'F9', { ctrlKey: true, altKey: true, shiftKey: true }))).toMatchObject({
      accelerator: 'Ctrl+Alt+Shift+F9'
    })
    expect(acceleratorFromKey(press('KeyK', 'k', { metaKey: true, shiftKey: true }))).toEqual({
      kind: 'ok',
      accelerator: 'Shift+Super+K',
      label: 'Shift+Win+K'
    })
    expect(acceleratorFromKey(press('ArrowLeft', 'ArrowLeft', { altKey: true }))).toMatchObject({ accelerator: 'Alt+Left' })
    expect(acceleratorFromKey(press('Slash', '/', { ctrlKey: true }))).toMatchObject({ accelerator: 'Ctrl+/' })
  })

  it('uses the key position, not the character (Ctrl+Alt changes it on some layouts)', () => {
    expect(acceleratorFromKey(press('KeyQ', '@', { ctrlKey: true, altKey: true }))).toMatchObject({ accelerator: 'Ctrl+Alt+Q' })
    expect(acceleratorFromKey(press('Digit2', '²', { ctrlKey: true, altKey: true }))).toMatchObject({ accelerator: 'Ctrl+Alt+2' })
  })

  it('waits on a lone modifier', () => {
    for (const key of ['Control', 'Alt', 'Shift', 'Meta', 'AltGraph']) {
      expect(acceleratorFromKey(press(`${key}Left`, key, { ctrlKey: key === 'Control' }))).toEqual({ kind: 'modifier' })
    }
  })

  it('refuses no modifier, Shift alone and keys not on the list', () => {
    expect(acceleratorFromKey(press('KeyA', 'a'))).toEqual({ kind: 'none' })
    expect(acceleratorFromKey(press('KeyA', 'A', { shiftKey: true }))).toEqual({ kind: 'none' })
    expect(acceleratorFromKey(press('Enter', 'Enter', { ctrlKey: true }))).toEqual({ kind: 'none' })
    expect(acceleratorFromKey(press('Numpad5', '5', { ctrlKey: true }))).toEqual({ kind: 'none' })
    expect(acceleratorFromKey(press('', 'Unidentified', { ctrlKey: true }))).toEqual({ kind: 'none' })
  })
})
