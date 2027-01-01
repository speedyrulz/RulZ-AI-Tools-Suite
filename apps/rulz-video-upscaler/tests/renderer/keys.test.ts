import { describe, expect, it } from 'vitest'
import { belongsToTarget, isTextField, upscaleCommand, type TargetLike } from '@renderer/keys'

const press = (key: string, more: object = {}) => ({ key, ctrlKey: false, shiftKey: false, altKey: false, metaKey: false, ...more })
const el = (tagName: string, attributes: Record<string, string> = {}): TargetLike => ({ tagName, getAttribute: (n) => attributes[n] ?? null })

describe('keys on the Upscale page', () => {
  it('play, step and jump', () => {
    expect(upscaleCommand(press(' '), false)).toEqual({ do: 'play' })
    expect(upscaleCommand(press('ArrowRight'), false)).toEqual({ do: 'step', frames: 1 })
    expect(upscaleCommand(press('ArrowLeft', { shiftKey: true }), false)).toEqual({ do: 'step', frames: -10 })
    expect(upscaleCommand(press('ArrowUp'), false)).toBeNull()
  })
  it('move the chosen box instead', () => {
    expect(upscaleCommand(press('ArrowUp'), true)).toEqual({ do: 'nudge', dx: 0, dy: -1, far: false })
    expect(upscaleCommand(press('ArrowRight', { shiftKey: true }), true)).toEqual({ do: 'nudge', dx: 1, dy: 0, far: true })
  })
  it('open, start, undo and redo', () => {
    expect(upscaleCommand(press('o'), false)).toEqual({ do: 'open' })
    expect(upscaleCommand(press('o', { ctrlKey: true }), false)).toEqual({ do: 'open' })
    expect(upscaleCommand(press('Enter', { ctrlKey: true }), false)).toEqual({ do: 'start' })
    expect(upscaleCommand(press('z', { ctrlKey: true }), false)).toEqual({ do: 'undo' })
    expect(upscaleCommand(press('Z', { ctrlKey: true, shiftKey: true }), false)).toEqual({ do: 'redo' })
    expect(upscaleCommand(press('y', { ctrlKey: true }), false)).toEqual({ do: 'redo' })
    expect(upscaleCommand(press('s', { ctrlKey: true }), true)).toEqual({ do: 'save' })
    expect(upscaleCommand(press('s'), false)).toBeNull()
  })
  it('work on boxes and cuts', () => {
    expect(upscaleCommand(press('Delete'), true)).toEqual({ do: 'removeBox' })
    expect(upscaleCommand(press('Escape'), true)).toEqual({ do: 'deselect' })
    expect(upscaleCommand(press('b'), false)).toEqual({ do: 'addBox' })
    expect(upscaleCommand(press('c'), false)).toEqual({ do: 'cut' })
  })
  it('leave everything else alone, above all copying', () => {
    expect(upscaleCommand(press('c', { ctrlKey: true }), false)).toBeNull()
    expect(upscaleCommand(press('o', { altKey: true }), false)).toBeNull()
    expect(upscaleCommand(press('x'), false)).toBeNull()
    expect(upscaleCommand(press('Enter'), false)).toBeNull()
  })
  it('make a box with Enter while one is being added', () => {
    expect(upscaleCommand(press('Enter'), false, true)).toEqual({ do: 'placeBox' })
    expect(upscaleCommand(press('Enter', { ctrlKey: true }), false, true)).toEqual({ do: 'start' })
  })
})

describe('when a key belongs to what has the focus', () => {
  it('is always so while someone types', () => {
    for (const t of [el('TEXTAREA'), el('INPUT', { type: 'text' }), el('INPUT'), el('SELECT')]) {
      expect(isTextField(t)).toBe(true)
      for (const key of [' ', 'Delete', 'b', 'ArrowLeft', 'Escape']) expect(belongsToTarget(t, key, true)).toBe(true)
    }
    expect(isTextField(el('INPUT', { type: 'range' }))).toBe(false)
  })
  it('presses a button for the keyboard, but plays after a click', () => {
    expect(belongsToTarget(el('BUTTON'), ' ', false)).toBe(true)
    expect(belongsToTarget(el('BUTTON'), ' ', true)).toBe(false)
    expect(belongsToTarget(el('BUTTON'), 'Enter', true)).toBe(true)
    expect(belongsToTarget(el('BUTTON', { 'data-box': 'b1' }), ' ', false)).toBe(false)
    expect(belongsToTarget(el('BUTTON'), 'ArrowLeft', false)).toBe(false)
  })
  it('gives a slider its arrows, but not the time bar', () => {
    expect(belongsToTarget(el('INPUT', { type: 'range' }), 'ArrowLeft', false)).toBe(true)
    expect(belongsToTarget(el('INPUT', { type: 'range', 'data-frames': '' }), 'ArrowLeft', false)).toBe(false)
    expect(belongsToTarget(el('INPUT', { type: 'range' }), ' ', false)).toBe(false)
    expect(belongsToTarget(el('BUTTON', { role: 'radio' }), 'ArrowDown', false)).toBe(true)
  })
  it('is never so without a focus', () => {
    expect(belongsToTarget(null, ' ', false)).toBe(false)
    expect(belongsToTarget(el('BODY'), ' ', false)).toBe(false)
  })
})
