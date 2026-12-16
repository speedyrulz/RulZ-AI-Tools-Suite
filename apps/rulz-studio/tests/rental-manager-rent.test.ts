// Renting: the order of things, every kind of answer, finding a rental again, and a rental.json that does not read.
// What must never happen: a second rent while one may exist, and "nothing there" while something bills.
import { existsSync, readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { FILES, GATED, HOUR, MINUTE, offer, PLAIN, REQUEST, SECOND, VAST_KEY, World } from './rental-manager-world'

// Hours are played tick by tick.
vi.setConfig({ testTimeout: 120_000 })

let w: World
beforeEach(() => {
  w = new World()
})
afterEach(() => w.close())

/** Begin and search: everything before the click on Rent. */
const searched = async (): Promise<void> => {
  await w.begin()
  await w.svc.searchOffers(REQUEST.filter, REQUEST.choices)
  await w.settle()
}

describe('without a rental', () => {
  it('contacts nobody', async () => {
    await w.begin()
    await w.run(5 * MINUTE)
    expect(w.vast.calls).toEqual([])
    expect(w.hf).toEqual([])
    expect(w.pc.scripts).toEqual([])
    expect((await w.svc.state()).rental).toBeNull()
    expect(w.svc.server()).toBeUndefined()
    expect(w.svc.quitInfo()).toBeNull()
    expect(w.svc.unavailable('rental:rulz-studio-00000009')).toMatchObject({ state: 'gone' })
    expect(w.svc.unavailable('local')).toBeNull()
  })

  it('lists every variant, also those a rental cannot get', async () => {
    const list = await w.svc.choices()
    expect(list.map((c) => [c.label, c.bytes, c.unavailable !== null, c.files.some((f) => f.gated)])).toEqual([
      ['Plain', 21e9, false, false],
      ['Mixed, GATED', 9e9, false, true],
      ['Mixed, OWN', 1e9, true, false]
    ])
    expect(list[2].unavailable).toContain('my-own.safetensors')
  })

  it('puts the offer first whose first hour costs least, the download of the models included', async () => {
    const cheapHour = offer({ id: 1, dollarsPerHour: 0.2, downloadPerGb: 0.04 })
    const cheapStart = offer({ id: 2, dollarsPerHour: 0.3, downloadPerGb: 0.002 })
    w.vast.searchOffers = async () => ({ offers: [cheapHour, cheapStart], hidden: [], ignoreError: null })
    const ids = async (sort: 'price' | 'down') => (await w.svc.searchOffers({ ...REQUEST.filter, sort }, REQUEST.choices)).offers.map((o) => o.id)
    expect(await ids('price')).toEqual([2, 1])
    expect(await ids('down')).toEqual([1, 2])
    // one that does not say what a download costs is not the cheapest
    w.vast.searchOffers = async () => ({ offers: [offer({ id: 3, dollarsPerHour: 0.1, downloadPerGb: null }), cheapHour, cheapStart], hidden: [], ignoreError: null })
    expect(await ids('price')).toEqual([2, 1, 3])
  })

  it('refuses to search for a model a rental cannot get', async () => {
    await expect(w.svc.searchOffers(REQUEST.filter, [{ recipeId: 'mixed', variantId: 'own' }])).rejects.toThrow('my-own.safetensors')
  })
})

describe('the rent', () => {
  it('an offer that is listed but not rented out is left out of the next searches for half an hour', async () => {
    await w.begin()
    const ids = async () => (await w.svc.searchOffers(REQUEST.filter, REQUEST.choices)).offers.map((o) => o.id)
    expect(await ids()).toContain(REQUEST.offerId)
    w.vast.rentMode = 'taken'
    await expect(w.svc.rent(REQUEST)).rejects.toThrow(/does not rent it out.*Nothing was rented/)
    expect(w.onDisk().rental).toBeNull()
    expect(await ids()).not.toContain(REQUEST.offerId)
    w.t += 31 * 60_000
    expect(await ids()).toContain(REQUEST.offerId)
  })

  it('is on the disk before the one request leaves', async () => {
    let before: Record<string, unknown> | null = null
    w.vast.onRent = () => void (before = w.onDisk().rental)
    const s = await w.rented()
    expect(before).toMatchObject({ phase: 'renting', instanceId: null, label: 'rulz-studio-00000001', machineId: 157507 })
    expect(w.vast.count('rent')).toBe(1)
    expect(s.rental).toMatchObject({ label: 'rulz-studio-00000001', instanceId: 9001, phase: 'starting', limits: { hours: 4, dollars: 5 } })
    expect(w.onDisk().rental).toMatchObject({ instanceId: 9001, offerId: 77 })
    // The rental gets the moment it must stop at, and no key.
    expect(w.vast.onstart[0]).toContain(String(Math.floor((w.t + 4 * HOUR) / 1000)))
    expect(w.vast.onstart[0]).not.toMatch(/SECRET/)
  })

  it('a crash between the request and its answer: the next start finds it by its label and rents nothing', async () => {
    await searched()
    w.vast.onRent = () => {
      w.vast.add(String(w.onDisk().rental?.label))
      return new Promise(() => undefined)
    }
    void w.svc.rent(REQUEST)
    await new Promise((r) => setTimeout(r, 200))
    expect(w.vast.count('rent')).toBe(1)
    await w.restart(MINUTE)
    expect(await w.rental()).toMatchObject({ phase: 'settling', instanceId: null })
    await expect(w.svc.rent(REQUEST)).rejects.toThrow('There is a rental already')
    await w.run(MINUTE)
    expect(await w.rental()).toMatchObject({ instanceId: 9001, label: 'rulz-studio-00000001', machineId: 157507 })
    expect(w.vast.count('rent')).toBe(1)
  })

  it('a clear no leaves nothing behind, and the next rent may go', async () => {
    w.vast.rentMode = 'refused'
    const e = await w.rented().catch((x: Error) => x)
    expect((e as Error).message).toMatch(/no credit.*Nothing was rented\./)
    expect((e as Error).message).not.toContain(VAST_KEY)
    expect((await w.svc.state()).rental).toBeNull()
    expect(w.onDisk().rental).toBeNull()
    w.vast.rentMode = 'ok'
    expect((await w.svc.rent(REQUEST)).rental?.instanceId).toBe(9001)
  })

  it('a lost answer: looks for the label and never asks twice', async () => {
    w.vast.rentMode = 'lost'
    expect((await w.rented()).rental).toMatchObject({ phase: 'settling', instanceId: null })
    await w.run(10 * SECOND)
    expect(await w.rental()).toMatchObject({ instanceId: 9001 })
    expect(w.vast.count('rent')).toBe(1)
  })

  it('no answer and nothing on the account: says so after ten minutes, and the user decides', async () => {
    w.vast.rentMode = 'nothing'
    await w.rented()
    await w.run(5 * MINUTE)
    expect((await w.rental()).phase).toBe('settling')
    await expect(w.svc.dismissRent()).rejects.toThrow('still looks')
    await w.run(6 * MINUTE)
    expect(await w.rental()).toMatchObject({ phase: 'unresolved', error: expect.stringContaining('one may still exist') })
    await expect(w.svc.rent(REQUEST)).rejects.toThrow('There is a rental already')
    await w.svc.checkRent()
    expect((await w.rental()).error).toContain('Still no rental')
    // It comes up late after all: found, not lost.
    w.vast.add('rulz-studio-00000001')
    await w.run(11 * MINUTE)
    expect(await w.rental()).toMatchObject({ instanceId: 9001 })
    expect(w.vast.count('rent')).toBe(1)
  })

  it('keeps the key while a rent made with it is still looked for', async () => {
    w.vast.rentMode = 'nothing'
    await w.rented()
    await expect(w.svc.setVastKey('another-key')).rejects.toThrow('still looks for a rent')
    await w.run(11 * MINUTE)
    await expect(w.svc.setVastKey('another-key')).rejects.toThrow('still looks for a rent')
    expect(w.secretFile ?? '').not.toContain(Buffer.from('xanother-key').toString('base64'))
    await w.svc.dismissRent()
    await w.svc.setVastKey('another-key')
  })

  it('an unresolved rent can be dismissed', async () => {
    w.vast.rentMode = 'nothing'
    await w.rented()
    await w.run(11 * MINUTE)
    expect((await w.svc.dismissRent()).rental).toBeNull()
    expect(w.onDisk().rental).toBeNull()
  })

  it('an account that cannot be read is not an account without the rental', async () => {
    w.vast.rentMode = 'nothing'
    await w.rented()
    w.vast.down = true
    await w.run(20 * MINUTE)
    expect((await w.rental()).phase).toBe('settling')
  })

  it('of two at once only one rents', async () => {
    await searched()
    const r = await Promise.allSettled([w.svc.rent(REQUEST), w.svc.rent(REQUEST)])
    expect(r.map((x) => x.status)).toEqual(['fulfilled', 'rejected'])
    expect(String((r[1] as PromiseRejectedResult).reason)).toContain('There is a rental already')
    expect(w.vast.count('rent')).toBe(1)
  })

  it('refuses a price or a fee that rose since it was shown', async () => {
    await searched()
    w.vast.offer = offer({ dollarsPerHour: 0.301 })
    await expect(w.svc.rent(REQUEST)).rejects.toThrow('rose from $0.300 to $0.301')
    w.vast.offer = offer({ downloadPerGb: 0.02 })
    await expect(w.svc.rent(REQUEST)).rejects.toThrow('for each GB')
    w.vast.offer = null
    await expect(w.svc.rent(REQUEST)).rejects.toThrow('not there any more')
    expect(w.vast.count('rent')).toBe(0)
    expect(existsSync(w.file)).toBe(false)
    w.vast.offer = offer({ dollarsPerHour: 0.29 })
    expect((await w.svc.rent(REQUEST)).rental?.runningDollarsPerHour).toBe(0.29)
  })

  it('says when the contract costs more than the offer did', async () => {
    w.vast.contractPrice = 0.33
    await w.rented()
    expect(await w.rental()).toMatchObject({ runningDollarsPerHour: 0.33, error: expect.stringContaining('more than the $0.300 shown') })
  })

  it('asks for nothing when the key, the ssh key, the limits, the offer or the licence are not right', async () => {
    await searched()
    const no = async (over: Partial<typeof REQUEST>, text: string): Promise<void> => {
      await expect(w.svc.rent({ ...REQUEST, ...over })).rejects.toThrow(text)
    }
    await no({ offerId: 78 }, 'Search again')
    await no({ choices: [] }, 'Choose at least one model')
    await no({ choices: [{ recipeId: 'x', variantId: 'y' }] }, 'not known any more')
    await no({ limits: { hours: 0.1, dollars: 5 } }, 'hours must be')
    await no({ limits: { hours: 4, dollars: Number.NaN } }, 'dollars must be')
    // A slow line: half an hour of downloads, and the dollars end before that.
    w.vast.offer = offer({ inetDownMbps: 200 })
    await no({ limits: { hours: 4, dollars: 0.1 }, choices: [PLAIN, GATED] }, 'before its models are there')
    w.hfAnswer = () => ({ status: 403, location: null })
    await no({ choices: [GATED] }, 'accept the licence')
    w.vast.keys = ['ssh-ed25519 another']
    await no({}, 'Use Add ssh key first')
    await w.svc.addSshKey()
    w.vast.down = true
    await no({}, 'Nothing was rented.')
    expect(w.vast.count('rent')).toBe(0)
    expect(existsSync(w.file)).toBe(false)
  })
})

describe('a rental.json that does not read', () => {
  const broken = '{"version":1,"rental":{"label":"rulz-stu'
  const copies = (): string[] => readdirSync(w.dir).filter((n) => n.startsWith('rental.damaged-'))

  it('takes over the one rental of Studio on the account, and keeps the file', async () => {
    writeFileSync(w.file, broken)
    w.vast.add('somebody-elses')
    w.vast.add('rulz-studio-0000beef')
    w.pc.cap = Math.floor((w.t + 2 * HOUR) / 1000)
    await w.begin()
    await w.run(MINUTE)
    const r = await w.rental()
    expect(r).toMatchObject({ label: 'rulz-studio-0000beef', instanceId: 9002, error: expect.stringContaining('could not read its notes') })
    // Its own limit is read from it, and not made longer.
    expect(Math.abs((r.stopsAt ?? 0) - w.t - 2 * HOUR)).toBeLessThan(2 * MINUTE)
    expect(readFileSync(`${w.dir}/${copies()[0]}`, 'utf8')).toBe(broken)
    expect(w.onDisk().rental).toMatchObject({ label: 'rulz-studio-0000beef' })
  })

  it('with two of them it takes neither, says so, and rents nothing', async () => {
    writeFileSync(w.file, broken)
    w.vast.add('rulz-studio-0000000a')
    w.vast.add('rulz-studio-0000000b')
    await searched()
    const s = await w.svc.state()
    expect(s.rental).toBeNull()
    expect(s.notice).toContain('rulz-studio-0000000a, rulz-studio-0000000b')
    await expect(w.svc.rent(REQUEST)).rejects.toThrow('2 rentals')
    // A job of a rental must not fail while nobody knows.
    expect(w.svc.unavailable('rental:rulz-studio-0000000a')).toMatchObject({ state: 'wait' })
    expect(readFileSync(w.file, 'utf8')).toBe(broken)
    w.vast.instances.delete(9001)
    await w.run(2 * MINUTE)
    expect((await w.rental()).label).toBe('rulz-studio-0000000b')
  })

  it('rents nothing while the account cannot be read; with none there it may', async () => {
    writeFileSync(w.file, broken)
    await searched()
    expect((await w.svc.state()).notice).toContain('There is none on your vast.ai account')
    expect(copies()).toHaveLength(1)
    writeFileSync(w.file, broken)
    w.vast.down = true
    await w.restart()
    expect((await w.svc.state()).notice).toContain('could not look')
    await expect(w.svc.rent(REQUEST)).rejects.toThrow('could not look')
    expect(readFileSync(w.file, 'utf8')).toBe(broken)
    w.vast.down = false
    await w.svc.searchOffers(REQUEST.filter, REQUEST.choices)
    expect((await w.svc.rent(REQUEST)).rental?.instanceId).toBe(9001)
    expect((await w.svc.state()).notice).toBeNull()
  })
})

it('names only files the shipped list has', () => {
  expect(w.svc.canHave({ folder: 'diffusion_models', file: FILES.model.name })).toBe(true)
  expect(w.svc.canHave({ folder: 'diffusion_models', file: 'a\\model.safetensors' })).toBe(true)
  expect(w.svc.canHave({ folder: 'vae', file: FILES.model.name })).toBe(false)
  expect(w.svc.canHave({ folder: 'diffusion_models', file: 'my-own.safetensors' })).toBe(false)
  expect(w.svc.canHave({ folder: 'loras', file: 'my style.safetensors' })).toBe(false)
  expect(w.vast.calls).toEqual([])
  expect(w.hf).toEqual([])
})
