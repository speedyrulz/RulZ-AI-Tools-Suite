import { existsSync, readdirSync, rmSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import { loadSettings } from '../src/main/settings'
import { makeTempDir, removeDir } from './helpers/fakeClient'

const dirs: string[] = []
const tmp = (): string => {
  const d = makeTempDir()
  dirs.push(d)
  return d
}
afterEach(() => dirs.splice(0).forEach(removeDir))
const deps = { defaultLibraryDir: 'LIB', newClientId: () => 'client-id-1' }

describe('settings', () => {
  it('keeps the old values in memory when the save fails', () => {
    const dir = tmp()
    const file = join(dir, 'settings.json')
    const s = loadSettings(file, deps)
    rmSync(dir, { recursive: true, force: true })
    writeFileSync(dir, 'a file where the folder was') // the folder can no longer be made
    expect(() => s.set({ theme: 'light' })).toThrow()
    expect(s.get().theme).toBe('dark')
  })

  it('makes defaults and the client id once, and writes the file', () => {
    const file = join(tmp(), 'settings.json')
    const s = loadSettings(file, deps)
    expect(s.firstStart).toBe(true)
    expect(s.get()).toMatchObject({ theme: 'dark', libraryDir: 'LIB', clientId: 'client-id-1', ramMarginGiB: 12, defaultGpu: 'both' })
    expect(JSON.parse(readFileSync(file, 'utf8')).clientId).toBe('client-id-1')
    const again = loadSettings(file, { ...deps, newClientId: () => 'other-id-2' })
    expect(again.firstStart).toBe(false)
    expect(again.get().clientId).toBe('client-id-1')
  })

  it('keeps the prompt helper address and model, and falls back to the local default for a bad address', () => {
    const file = join(tmp(), 'settings.json')
    expect(loadSettings(file, deps).get().promptHelper).toEqual({ url: 'http://127.0.0.1:1234', model: '' })
    writeFileSync(file, JSON.stringify({ promptHelper: { url: 'http://localhost:4000/', model: ' m ' } }))
    expect(loadSettings(file, deps).get().promptHelper).toEqual({ url: 'http://localhost:4000', model: 'm' })
    writeFileSync(file, JSON.stringify({ promptHelper: { url: 'file:///x', model: 7 } }))
    expect(loadSettings(file, deps).get().promptHelper).toEqual({ url: 'http://127.0.0.1:1234', model: '' })
  })

  it('clamps and drops bad values', () => {
    const file = join(tmp(), 'settings.json')
    writeFileSync(file, JSON.stringify({ theme: 'x', ramMarginGiB: 9999, manualServers: [{ url: 5 }, { url: 'http://a:1' }], clientId: 'abcdefgh' }))
    const g = loadSettings(file, deps).get()
    expect(g.theme).toBe('dark')
    expect(g.ramMarginGiB).toBe(512)
    expect(g.manualServers).toEqual([{ name: 'http://a:1', url: 'http://a:1' }])
    expect(g.clientId).toBe('abcdefgh')
  })

  it('keeps an unreadable file aside and starts fresh', () => {
    const dir = tmp()
    const file = join(dir, 'settings.json')
    writeFileSync(file, '{ not json')
    const s = loadSettings(file, deps)
    expect(s.get().clientId).toBe('client-id-1')
    expect(readdirSync(dir).some((f) => f.startsWith('settings.json.bad-'))).toBe(true)
    expect(existsSync(file)).toBe(true)
  })

  it('set saves, but never changes the client id', () => {
    const file = join(tmp(), 'settings.json')
    const s = loadSettings(file, deps)
    const next = s.set({ theme: 'light', clientId: 'hacked-id-99', ramMarginGiB: 20 })
    expect(next).toMatchObject({ theme: 'light', ramMarginGiB: 20, clientId: 'client-id-1' })
    expect(JSON.parse(readFileSync(file, 'utf8')).theme).toBe('light')
  })
})
