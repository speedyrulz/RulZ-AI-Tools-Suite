import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { preflight, type Facts } from '../../src/main/wangp/checks'
import { generationOf, listCards, parseCards, pickCard } from '../../src/main/wangp/gpus'
import { CARD, ran } from './helpers'

const LAPTOP = '1, GPU-bbbb, NVIDIA GeForce RTX 5090, 32607, 591.44, 12.0'

describe('cards', () => {
  it('are read from nvidia-smi', () => {
    expect(parseCards(`${LAPTOP}\r\n${CARD}\r\nDLA-1, x\r\n2, DLA-cc, NPU, [N/A], 1, [N/A]\r\n\r\n`)).toEqual([
      { index: 0, uuid: 'GPU-aaaa', name: 'NVIDIA GeForce RTX 4090', memoryMb: 24564, driver: '591.44', generation: '40' },
      { index: 1, uuid: 'GPU-bbbb', name: 'NVIDIA GeForce RTX 5090', memoryMb: 32607, driver: '591.44', generation: '50' }
    ])
  })

  it('have a generation by what they can compute, or by their name', () => {
    const cases: [string, string | undefined, string | null][] = [
      ['NVIDIA RTX A6000', '8.6', '30'],
      ['NVIDIA L4', '8.9', '40'],
      ['NVIDIA GeForce RTX 2080', '7.5', '20'],
      ['NVIDIA GeForce GTX 1080', '6.1', null],
      ['Tesla V100', '7.0', null],
      ['RTX Spark', '12.1', '50'],
      ['NVIDIA GeForce RTX 3090', undefined, '30'],
      ['NVIDIA GeForce RTX 3090', '[N/A]', '30'],
      ['NVIDIA GeForce GTX 1660', undefined, null]
    ]
    for (const [name, capability, generation] of cases) expect(generationOf(name, capability), name).toBe(generation)
  })

  it('are asked for in the old way when the driver is too old, and are null without a driver', async () => {
    const old = await listCards(async (_c, args) => (args[0].includes('compute_cap') ? ran('', 2) : ran('0, GPU-c, NVIDIA GeForce RTX 3060, 12288, 471.11')), {})
    expect(old).toMatchObject([{ driver: '471.11', generation: '30' }])
    expect(await listCards(async () => ran('', null, { error: new Error('ENOENT') }), {})).toBeNull()
  })

  it('the one with the most memory is used, unless another was picked', () => {
    const cards = parseCards(`${CARD}\n${LAPTOP}`)
    expect(pickCard(cards, null)?.uuid).toBe('GPU-bbbb')
    expect(pickCard(cards, 'GPU-aaaa')?.uuid).toBe('GPU-aaaa')
    expect(pickCard(cards, 'GPU-gone')?.uuid).toBe('GPU-bbbb')
    expect(pickCard([], null)).toBeNull()
  })
})

describe('what the PC needs', () => {
  const [card] = parseCards(CARD)
  const fine: Facts = { cards: [card], card, pickedIsGone: false, minDriver: 580, engineDir: 'D:\\RulZ', freeBytes: 200e9, ownCopy: true, installed: false, missingRuntime: [] }
  const failing = (change: Partial<Facts>): string[] => preflight({ ...fine, ...change }).flatMap((c) => (c.status === 'ok' ? [] : [`${c.status} ${c.id}`]))

  it('is all there on a good PC', () => {
    expect(failing({})).toEqual([])
    expect(preflight(fine).map((c) => c.id)).toEqual(['gpu', 'driver', 'space', 'vcredist'])
  })

  it('names what is missing', () => {
    expect(failing({ cards: null, card: null })).toEqual(['fail gpu'])
    expect(failing({ cards: [], card: null })).toEqual(['fail gpu'])
    expect(failing({ card: { ...card, generation: null } })).toEqual(['fail gpu'])
    expect(failing({ card: { ...card, driver: '579.99' } })).toEqual(['fail driver'])
    expect(failing({ card: { ...card, driver: '' } })).toEqual(['fail driver'])
    expect(failing({ pickedIsGone: true })).toEqual(['warn gpu'])
    expect(failing({ freeBytes: 11e9 })).toEqual(['fail space'])
    expect(failing({ freeBytes: 54e9 })).toEqual(['warn space'])
    expect(failing({ engineDir: `D:\\${'x'.repeat(97)}` })).toEqual(['fail path'])
    expect(failing({ missingRuntime: ['msvcp140.dll'] })).toEqual(['fail vcredist'])
  })

  it('no longer asks for the space of the program once it is installed', () => {
    expect(failing({ freeBytes: 10e9, installed: true })).toEqual([])
    expect(failing({ freeBytes: 10e9, ownCopy: false })).toEqual([])
    expect(failing({ freeBytes: 3e9, installed: true })).toEqual(['warn space'])
  })

  it('is said in plain sentences', () => {
    const texts = [preflight(fine), preflight({ ...fine, cards: null, card: null, freeBytes: 10e9, missingRuntime: ['a.dll'], engineDir: join('/', 'x'.repeat(120)) })].flat().map((c) => c.text)
    for (const text of texts) {
      expect(text).toMatch(/\.$/)
      expect(text).not.toMatch(/[—!]|undefined|null|NaN/)
    }
  })
})
