import { describe, expect, it } from 'vitest'
import { PictureCache } from '../src/lib/thumbs'

describe('PictureCache failures and gone pictures', () => {
  it('does not keep a failed request: the next load asks again', async () => {
    let calls = 0
    const cache = new PictureCache(async () => {
      calls++
      if (calls === 1) throw new Error('Lost the connection.')
      return 'abc'
    })
    await expect(cache.load('x')).rejects.toThrow('Lost')
    expect(cache.peek('x')).toBeUndefined()
    await expect(cache.load('x')).resolves.toBe('data:image/jpeg;base64,abc')
    expect(calls).toBe(2)
  })

  it('does not keep an empty answer as "gone"', async () => {
    const cache = new PictureCache(async () => '')
    await expect(cache.load('x')).rejects.toThrow('no picture')
    expect(cache.peek('x')).toBeUndefined()
  })

  it('keeps null (gone) until forgetMissing, which leaves real pictures alone', async () => {
    let gone = true
    const cache = new PictureCache(async (id) => (id === 'a' || !gone ? 'img' : null))
    expect(await cache.load('b')).toBeNull()
    await cache.load('a')
    expect(cache.peek('b')).toBeNull()
    gone = false
    cache.forgetMissing()
    expect(cache.peek('b')).toBeUndefined()
    expect(cache.peek('a')).toContain('img')
    expect(await cache.load('b')).toContain('img')
  })

  it('drops a request that was still waiting for a free place when the cache is cleared', async () => {
    const asked: string[] = []
    let release: (v: string) => void = () => undefined
    const cache = new PictureCache((id) => {
      asked.push(id)
      return id === 'a' ? new Promise<string>((r) => (release = r)) : Promise.resolve('img')
    }, 10, 1)
    const a = cache.load('a')
    const b = cache.load('b')
    const bResult = b.catch((e: Error) => e.message)
    cache.clear()
    release('late')
    await a
    expect(await bResult).toMatch(/computer/)
    // The new computer's picture with the same id is asked for itself, and the wait line moves on.
    expect(asked).toEqual(['a'])
    expect(await cache.load('c')).toContain('img')
  })

  it('drops everything on clear, also an answer that was still on its way (another computer)', async () => {
    let release: (v: string) => void = () => undefined
    const first = new PictureCache((id) => (id === 'slow' ? new Promise<string>((r) => (release = r)) : Promise.resolve('fast')))
    await first.load('fast')
    const p = first.load('slow')
    first.clear()
    expect(first.peek('fast')).toBeUndefined()
    release('late')
    await p
    // The late answer belongs to the old computer: not kept, so the new computer's id is asked for itself.
    expect(first.peek('slow')).toBeUndefined()
  })
})
