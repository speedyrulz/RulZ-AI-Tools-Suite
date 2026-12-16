// What a rental costs, when its limits end it, the strict reading of rental.json, and the signed links of Hugging Face.
import { mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, describe, expect, it } from 'vitest'
import { betweenAnswers, estimateRental, feeDollars, HOUR, hourlyRate, MINUTE, setupMinutes, stopTime, type RentalPrices } from '../src/main/rental/cost'
import { signedLink, type HfFetch } from '../src/main/rental/hfLinks'
import { remoteName } from '../src/main/rental/loras'
import { RentalFile } from '../src/main/rental/rentalFile'
import { FILES, HF_TOKEN, offer } from './rental-manager-world'

const prices: RentalPrices = { dollarsPerHour: 0.6, storageDollarsPerHour: 0.06, downloadPerGb: 0.01, uploadPerGb: null }

describe('cost', () => {
  it('bills by the hour while it runs, only the disk while it is stopped, and nothing once it is gone', () => {
    expect(hourlyRate(prices, 'running')).toBe(0.6)
    expect(hourlyRate(prices, 'stopped')).toBe(0.06)
    expect(hourlyRate({ ...prices, storageDollarsPerHour: null }, 'stopped')).toBe(0)
    expect(hourlyRate(prices, 'none')).toBe(0)
    expect(feeDollars(50e9, 0.01)).toBeCloseTo(0.5)
    expect(feeDollars(50e9, null)).toBe(0)
  })

  it('counts the time between two answers, and after a long gap only until it must have stopped itself', () => {
    expect(betweenAnswers(prices, 'running', 'running', 0, 2 * HOUR, null)).toBeCloseTo(1.2)
    expect(betweenAnswers(prices, 'stopped', 'stopped', 0, 10 * HOUR, null)).toBeCloseTo(0.6)
    // Studio was closed for ten hours, the limit was after one: one hour of running and nine of disk.
    expect(betweenAnswers(prices, 'running', 'stopped', 0, 10 * HOUR, HOUR)).toBeCloseTo(0.6 + 9 * 0.06)
    expect(betweenAnswers(prices, 'running', 'stopped', 0, MINUTE, 10)).toBeCloseTo(0.01)
    // Started somewhere in between: the higher price.
    expect(betweenAnswers(prices, 'stopped', 'running', 0, HOUR, null)).toBeCloseTo(0.6)
  })

  it('is never negative, also when the clock of the PC goes back', () => {
    expect(betweenAnswers(prices, 'running', 'running', 5 * HOUR, HOUR, null)).toBe(0)
    expect(betweenAnswers(prices, 'running', 'stopped', 5 * HOUR, 6 * HOUR, HOUR)).toBeCloseTo(0.06)
  })

  it('stops at the hours or when the dollars are used up, fees first', () => {
    const base = { now: 0, since: 0, spentSince: 0, dollarsPerHour: 0.5, feesToCome: 0 }
    expect(stopTime({ ...base, limits: { hours: 4, dollars: 5 } })).toBe(4 * HOUR)
    expect(stopTime({ ...base, limits: { hours: 4, dollars: 1 } })).toBe(2 * HOUR)
    expect(stopTime({ ...base, limits: { hours: 4, dollars: 1 }, feesToCome: 0.5 })).toBe(HOUR)
    expect(stopTime({ ...base, limits: { hours: 4, dollars: 1 }, feesToCome: 2 })).toBe(0)
    // An hour later, with what that hour cost: the same moment.
    expect(stopTime({ ...base, now: HOUR, spentSince: 0.5, limits: { hours: 4, dollars: 1 } })).toBe(2 * HOUR)
    expect(stopTime({ ...base, dollarsPerHour: 0, limits: { hours: 4, dollars: 1 } })).toBe(4 * HOUR)
  })

  it('guesses the setup from the measured runs', () => {
    // Nothing to download: a minute to boot and three to install.
    expect(setupMinutes(0, 1000)).toBe(4)
    // 1000 Mbit/s: 75 MB/s arrive. 45 GB are ten minutes, beside the install.
    expect(setupMinutes(45e9, 1000)).toBeCloseTo(11)
    // Never faster than 350 MB/s.
    expect(setupMinutes(210e9, 100_000)).toBeCloseTo(11)
  })

  it('estimates an offer with its download fee, the install included', () => {
    const e = estimateRental(offer({ dollarsPerHour: 0.6, downloadPerGb: 0.01, inetDownMbps: 1000 }), [FILES.model, FILES.vae], { hours: 4, dollars: 1 })
    expect(e.downloadBytes).toBe(21e9)
    expect(e.downloadDollars).toBeCloseTo(0.31)
    expect(e.firstHourDollars).toBeCloseTo(0.6 * (1 + e.setupMinutes / 60) + 0.31)
    expect(e.stopsAfterHours).toBeCloseTo(0.69 / 0.6)
    expect(e.diskGb).toBe(60)
    expect(estimateRental(offer({ downloadPerGb: null }), [], { hours: 4, dollars: 5 }).downloadDollars).toBeNull()
  })
})

describe('names of LoRAs', () => {
  it('turns backslashes into slashes and refuses everything that could leave the folder', () => {
    expect(remoteName('my style\\krea\\face v2.safetensors')).toBe('my style/krea/face v2.safetensors')
    for (const bad of ['', '/etc/x', '..\\x', 'a/../../x', 'a//b', 'C:\\x.safetensors', 'a\nb', './x', 'x/']) expect(remoteName(bad), bad).toBeNull()
  })
})

describe('signedLink', () => {
  const answer = (...list: { status: number; location?: string }[]): { fetch: HfFetch; asked: { url: string; auth?: string }[] } => {
    const asked: { url: string; auth?: string }[] = []
    return {
      asked,
      fetch: async (url, init) => {
        asked.push({ url, auth: init.headers.Authorization })
        const a = list[Math.min(asked.length, list.length) - 1]
        return { status: a.status, headers: { get: () => a.location ?? null } }
      }
    }
  }

  it('returns where Hugging Face points to, and sends the token only to huggingface.co', async () => {
    const f = answer({ status: 307, location: '/new-name/models/resolve/x/gated.safetensors' }, { status: 302, location: 'https://cas-bridge.xethub.hf.co/x?sig=1' })
    expect(await signedLink(FILES.gated, HF_TOKEN, f.fetch)).toBe('https://cas-bridge.xethub.hf.co/x?sig=1')
    expect(f.asked.map((a) => new URL(a.url).hostname)).toEqual(['huggingface.co', 'huggingface.co'])
    expect(f.asked[0].auth).toBe(`Bearer ${HF_TOKEN}`)
  })

  it('refuses a link that is not https or not at Hugging Face, and says nothing of the link or the token', async () => {
    for (const location of ['http://cdn-lfs.hf.co/x', 'https://evil.example/x', 'https://huggingface.co.evil.example/x', 'https://huggingface.co:444/x', 'https://u:p@cdn-lfs.hf.co/x', 'file:///etc/passwd']) {
      const f = answer({ status: 302, location })
      const e = await signedLink(FILES.gated, HF_TOKEN, f.fetch).catch((x: Error) => x)
      expect(e, location).toBeInstanceOf(Error)
      expect((e as Error).message).not.toMatch(/SECRET|evil|passwd/)
      expect(f.asked).toHaveLength(1)
    }
  })

  it('says to accept the licence without access, and that this needs the user', async () => {
    for (const status of [401, 403]) {
      await expect(signedLink(FILES.gated, HF_TOKEN, answer({ status }).fetch)).rejects.toMatchObject({ needsUser: true, message: expect.stringContaining('accept the licence') })
    }
    await expect(signedLink(FILES.gated, HF_TOKEN, answer({ status: 500 }).fetch)).rejects.toMatchObject({ needsUser: false })
    const broken: HfFetch = async (url, init) => {
      throw new Error(`failed ${url} ${init.headers.Authorization}`)
    }
    await expect(signedLink(FILES.gated, HF_TOKEN, broken)).rejects.toThrow(/^Could not reach Hugging Face to ask for gated\.safetensors\.$/)
  })
})

describe('rental.json', () => {
  const dir = mkdtempSync(join(tmpdir(), 'rulz-rental-file-'))
  afterAll(() => rmSync(dir, { recursive: true, force: true }))

  it('no file means no rental; anything that is not right is damaged and kept as a copy, once', async () => {
    const f = new RentalFile(dir)
    expect(await f.load()).toEqual({ state: 'ok', rental: null })
    await f.save(null)
    expect(await f.load()).toEqual({ state: 'ok', rental: null })
    for (const text of ['', '{', '[]', '{"version":2,"rental":null}', '{"version":1}', '{"version":1,"rental":{"label":"rulz-studio-0000000a"}}', '{"version":1,"rental":{"label":"other"}}']) {
      writeFileSync(f.path, text)
      expect(await f.load(), text).toEqual({ state: 'damaged' })
      expect(await f.load(), text).toEqual({ state: 'damaged' })
      expect(readFileSync(f.path, 'utf8')).toBe(text)
    }
    expect(readdirSync(dir).filter((n) => n.startsWith('rental.damaged-'))).toHaveLength(7)
    expect(readdirSync(dir).filter((n) => n.includes('.tmp'))).toHaveLength(0)
  })
})
