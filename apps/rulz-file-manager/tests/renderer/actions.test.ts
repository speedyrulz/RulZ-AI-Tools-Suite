import { describe, expect, it, vi } from 'vitest'
import type { Entry } from '@shared/types'
import { ACTIONS, actionForKey, actionsFor, isEnabled, matchKey, type ActionContext, type Commands } from '@renderer/actions'
import { shouldIgnoreKey } from '@renderer/keys'

function entry(name: string): Entry {
  return { name, path: `C:\\x\\${name}`, isFolder: false, isLink: false, hidden: false, size: 1, modified: 1 }
}

function ctx(over: Partial<ActionContext> = {}): { c: ActionContext; calls: Record<string, ReturnType<typeof vi.fn>> } {
  const calls: Record<string, ReturnType<typeof vi.fn>> = {}
  const commands = new Proxy({}, { get: (_t, name: string) => (calls[name] ??= vi.fn()) }) as unknown as Commands
  const c: ActionContext = {
    selection: [], folder: 'C:\\x', searching: false, canBack: true, canForward: false, canUp: true, view: 'details', sortKey: 'name', sortDescending: false, canPull: false, pinned: null, commands, ...over
  }
  return { c, calls }
}
const key = (k: string, mods: Partial<{ ctrlKey: boolean; shiftKey: boolean; altKey: boolean; metaKey: boolean }> = {}) => ({ key: k, ctrlKey: false, shiftKey: false, altKey: false, metaKey: false, ...mods })

describe('the action list', () => {
  it('has unique ids', () => {
    const ids = ACTIONS.map((a) => a.id)
    expect(new Set(ids).size).toBe(ids.length)
  })
  it('no two actions share a key', () => {
    const seen = new Map<string, string>()
    for (const a of ACTIONS) {
      for (const k of a.keys) {
        expect(seen.get(k), `${k} used by ${seen.get(k)} and ${a.id}`).toBeUndefined()
        seen.set(k, a.id)
      }
    }
  })
  it('toolbar, menus and keys read the same entries', () => {
    const { c } = ctx({ selection: [entry('a.txt')] })
    expect(actionsFor('main', c).map((a) => a.id)).toEqual(['new-folder', 'cut', 'copy', 'paste', 'rename', 'delete'])
    expect(actionsFor('item-menu', c).map((a) => a.id)).toContain('delete')
    expect(actionsFor('folder-menu', c).map((a) => a.id)).toEqual(expect.arrayContaining(['new-folder', 'paste', 'refresh', 'sort-name', 'show-in-explorer', 'copy-path']))
  })
  it('"Open the folder it is in" is only for search results', () => {
    const one = [entry('a.txt')]
    expect(actionsFor('item-menu', ctx({ selection: one }).c).map((a) => a.id)).not.toContain('open-containing')
    expect(actionsFor('item-menu', ctx({ selection: one, searching: true }).c).map((a) => a.id)).toContain('open-containing')
  })
  it('Cut, Copy, Rename and Delete need a selection; Rename exactly one', () => {
    const none = ctx().c
    for (const id of ['cut', 'copy', 'rename', 'delete']) expect(isEnabled(ACTIONS.find((a) => a.id === id)!, none)).toBe(false)
    const two = ctx({ selection: [entry('a'), entry('b')] }).c
    expect(isEnabled(ACTIONS.find((a) => a.id === 'delete')!, two)).toBe(true)
    expect(isEnabled(ACTIONS.find((a) => a.id === 'rename')!, two)).toBe(false)
  })
})

describe('keys', () => {
  it('matches modifiers exactly', () => {
    expect(matchKey('Ctrl+C', key('c', { ctrlKey: true }))).toBe(true)
    expect(matchKey('Ctrl+C', key('C', { ctrlKey: true }))).toBe(true)
    expect(matchKey('Ctrl+C', key('c', { ctrlKey: true, shiftKey: true }))).toBe(false)
    expect(matchKey('Ctrl+Shift+N', key('N', { ctrlKey: true, shiftKey: true }))).toBe(true)
    expect(matchKey('Alt+ArrowLeft', key('ArrowLeft', { altKey: true }))).toBe(true)
    expect(matchKey('Delete', key('Delete', { ctrlKey: true }))).toBe(false)
    expect(matchKey('Ctrl+C', key('c', { ctrlKey: true, metaKey: true }))).toBe(false)
  })
  it('runs the action for a key, only when it can run', () => {
    const { c, calls } = ctx({ selection: [entry('a')] })
    const a = actionForKey(key('Delete'), c)
    expect(a?.id).toBe('delete')
    a?.run(c)
    expect(calls.remove).toHaveBeenCalledOnce()
    expect(actionForKey(key('Delete'), ctx().c)).toBeNull()
    expect(actionForKey(key('F2'), ctx({ selection: [entry('a'), entry('b')] }).c)).toBeNull()
  })
  it('Explorer keys', () => {
    const { c } = ctx({ selection: [entry('a')] })
    const id = (k: string, m = {}) => actionForKey(key(k, m), c)?.id
    expect(id('F2')).toBe('rename')
    expect(id('c', { ctrlKey: true })).toBe('copy')
    expect(id('x', { ctrlKey: true })).toBe('cut')
    expect(id('v', { ctrlKey: true })).toBe('paste')
    expect(id('a', { ctrlKey: true })).toBe('select-all')
    expect(id('n', { ctrlKey: true, shiftKey: true })).toBe('new-folder')
    expect(id('n', { ctrlKey: true })).toBe('new-window')
    expect(id('F5')).toBe('refresh')
    expect(id('Enter')).toBe('open')
    expect(id('ArrowLeft', { altKey: true })).toBe('back')
    expect(id('ArrowUp', { altKey: true })).toBe('up')
    expect(id('f', { ctrlKey: true })).toBe('find')
    expect(id('l', { ctrlKey: true })).toBe('address')
  })
})

describe('keys never act on text fields, menus and boxes', () => {
  const none = { dialogOpen: false, menuOpen: false }
  const el = (tagName: string, extra: Record<string, unknown> = {}) => ({ tagName, getAttribute: (n: string) => (extra[n] as string) ?? null, closest: () => null, ...extra })
  it('ignores a text input, a textarea and a select', () => {
    expect(shouldIgnoreKey(el('INPUT'), 'Delete', none)).toBe(true)
    expect(shouldIgnoreKey(el('INPUT', { type: 'text' }), 'c', none)).toBe(true)
    expect(shouldIgnoreKey(el('TEXTAREA'), 'Backspace', none)).toBe(true)
    expect(shouldIgnoreKey(el('SELECT'), 'ArrowDown', none)).toBe(true)
    expect(shouldIgnoreKey({ tagName: 'DIV', isContentEditable: true }, 'a', none)).toBe(true)
  })
  it('does not ignore the list', () => {
    expect(shouldIgnoreKey(el('DIV'), 'Delete', none)).toBe(false)
  })
  it('ignores everything while a box or a menu is open', () => {
    expect(shouldIgnoreKey(el('DIV'), 'Delete', { dialogOpen: true, menuOpen: false })).toBe(true)
    expect(shouldIgnoreKey(el('DIV'), 'Delete', { dialogOpen: false, menuOpen: true })).toBe(true)
  })
  it('inside a menu or dialog element', () => {
    expect(shouldIgnoreKey({ tagName: 'DIV', closest: (s: string) => (s.includes('role="menu"') ? {} : null) }, 'Delete', none)).toBe(true)
  })
  it('Enter on a button presses the button, not the file', () => {
    expect(shouldIgnoreKey(el('BUTTON'), 'Enter', none)).toBe(true)
    expect(shouldIgnoreKey(el('BUTTON'), 'Delete', none)).toBe(false)
  })
})

describe('number keys', () => {
  it('match by the key itself, as Shift changes what it types', () => {
    expect(matchKey('Ctrl+Shift+6', { ...key('^', { ctrlKey: true, shiftKey: true }), code: 'Digit6' })).toBe(true)
    expect(matchKey('Ctrl+Shift+2', { ...key('^', { ctrlKey: true, shiftKey: true }), code: 'Digit6' })).toBe(false)
  })
})
