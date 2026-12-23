import net from 'node:net'
import { afterEach, describe, expect, it } from 'vitest'
import { canBindLocally, isPortFree, scanForFreePort } from '../src/main/server/ports'

const servers: net.Server[] = []
afterEach(() => {
  for (const s of servers.splice(0)) s.close()
})

function listen(host = '127.0.0.1'): Promise<number> {
  return new Promise((resolve) => {
    const s = net.createServer()
    servers.push(s)
    s.listen(0, host, () => resolve((s.address() as net.AddressInfo).port))
  })
}

/** A port that was just free. */
async function freePort(): Promise<number> {
  const p = await listen()
  await new Promise<void>((r) => servers.pop()!.close(() => r()))
  return p
}

describe('ports', () => {
  it('is not free when Node cannot bind it on 127.0.0.1', async () => {
    const p = await listen('127.0.0.1')
    expect(await canBindLocally(p, '127.0.0.1')).toBe(false)
    expect(await isPortFree(p)).toBe(false)
  })
  it('is not free when a server listens on all addresses', async () => {
    const p = await listen('0.0.0.0')
    expect(await isPortFree(p)).toBe(false)
  })
  it('asks both 127.0.0.1 and 0.0.0.0', async () => {
    const asked: string[] = []
    const onlyLocalhostFree = async (_p: number, host: string): Promise<boolean> => {
      asked.push(host)
      return host === '127.0.0.1'
    }
    expect(await isPortFree(9000, onlyLocalhostFree)).toBe(false)
    expect(asked).toEqual(['127.0.0.1', '0.0.0.0'])
  })
  it('is free when nothing uses it', async () => {
    expect(await isPortFree(await freePort())).toBe(true)
  })
  it('never counts 8188 (your own ComfyUI) as free, nor a port out of range', async () => {
    const always = async (): Promise<boolean> => true
    expect(await isPortFree(8188, always)).toBe(false)
    expect(await isPortFree(0, always)).toBe(false)
    expect(await isPortFree(70000, always)).toBe(false)
  })
  it('skips 8188 when scanning', async () => {
    const always = async (): Promise<boolean> => true
    expect((await scanForFreePort(8188, 5, always)).port).toBe(8189)
  })
  it('finds no port and says why when every port is taken', async () => {
    const never = async (): Promise<boolean> => false
    expect(await scanForFreePort(9000, 3, never)).toMatchObject({ port: null, reason: 'none-free' })
    expect([...(await scanForFreePort(9000, 3, never)).listening]).toEqual([9000, 9001, 9002])
    expect(await scanForFreePort(9000, 0, never)).toMatchObject({ port: null, reason: 'none-free' })
  })
  it('scans upward for the next free port', async () => {
    const p = await listen()
    const found = (await scanForFreePort(p, 10)).port
    expect(found).not.toBeNull()
    expect(found).toBeGreaterThan(p)
  })
  it('returns null when the span is used up', async () => {
    const p = await listen()
    expect((await scanForFreePort(p, 1)).port).toBeNull()
  })
})
