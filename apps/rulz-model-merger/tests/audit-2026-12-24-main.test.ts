// Fixes of the audit of 2026-12-24 in the main process. A real client talks to a small HTTP server of its own where the
// order of answers and events matters.
import { createServer, type Server } from 'node:http'
import { mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs'
import type { AddressInfo } from 'node:net'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_RECIPE } from '@shared/merge'
import type { ServerCapabilities } from '@shared/types'
import { ComfyClient, type ComfyEventHandlers } from '../src/main/comfy/client'
import { ConnectionLost, renderPrompt, type RenderState } from '../src/main/grid/render'
import { KeyStore, type KeyEncryption } from '../src/main/keys'
import { validateRecipe } from '../src/main/merge/graph'
import { MergeRunner, type MergeClient } from '../src/main/merge/runner'

const G = 'C is the same file as B, so there is no difference to add. Choose a different model C.'

describe('cancelling a merge', () => {
  const setup = async (over: Partial<MergeClient> = {}) => {
    let h: ComfyEventHandlers = {}
    const interrupted = (message = 'Interrupted'): void => h.onError?.({ promptId: 'p1', message, nodeId: null })
    const names = { UNETLoader: { input: { required: { unet_name: [['a.safetensors', 'b.safetensors']], weight_dtype: [['default']] } } } }
    const nodes = Object.fromEntries(['ModelMergeSimple', 'ModelSave'].map((n) => [n, { input: { required: {} } }]))
    const client = {
      objectInfo: async () => ({ ...names, ...nodes }),
      queuePrompt: async () => ({ promptId: 'p1', number: 1 }),
      history: async () => null,
      queue: async () => ({ running: ['p1'], pending: [] }),
      deletePending: async () => undefined,
      interrupt: async () => undefined,
      openEvents: (_id: string, handlers: ComfyEventHandlers) => {
        h = handlers
        return { close: () => undefined }
      },
      ...over
    } as unknown as MergeClient
    const runner = new MergeRunner({
      client: () => client,
      files: {} as never,
      getConnection: async () => ({ url: 'http://x', reachable: true, own: false, sharedQueueAccepted: true, version: '1' }),
      getOwnRecord: () => null,
      ownSettings: () => ({}) as never,
      appVersion: '1',
      newId: () => 'job',
      pollMs: 60_000
    } as never)
    const seen: string[] = []
    runner.on('job', (j: { status: string }) => seen.push(j.status))
    await runner.start({ ...DEFAULT_RECIPE, a: 'a.safetensors', b: 'b.safetensors', outputName: 'm' })
    return { runner, client, interrupted, seen }
  }

  it('is cancelled when the interrupted event arrives before the answer', async () => {
    const f = await setup()
    f.client.interrupt = async () => f.interrupted()
    expect(await f.runner.cancel('job')).toMatchObject({ status: 'cancelled', error: null })
    // Nothing in between said failed: the queue would stop for that, and the launcher would report it.
    expect(f.seen).not.toContain('error')
  })

  it('is cancelled when the answers are lost but the event shows that it stopped', async () => {
    const f = await setup({
      deletePending: async () => {
        throw new Error('reset')
      }
    })
    f.client.interrupt = async () => {
      f.interrupted()
      throw new Error('reset')
    }
    expect(await f.runner.cancel('job')).toMatchObject({ status: 'cancelled', error: null })
  })

  it('keeps an error of its own that ended the merge during the cancel', async () => {
    const f = await setup()
    f.client.interrupt = async () => {
      f.interrupted('Out of memory')
      f.interrupted()
    }
    expect(await f.runner.cancel('job')).toMatchObject({ status: 'error', error: 'Out of memory' })
  })

  it('still fails a merge that something else interrupted, also after a cancel that did not work', async () => {
    const f = await setup({
      deletePending: async () => {
        throw new Error('down')
      },
      interrupt: async () => {
        throw new Error('down')
      }
    })
    await expect(f.runner.cancel('job')).rejects.toThrow('down')
    expect(f.runner.jobs()[0].status).not.toBe('cancelled')
    f.interrupted()
    expect(f.runner.jobs()[0]).toMatchObject({ status: 'error', error: 'Interrupted' })
  })
})

describe('Add difference', () => {
  it('refuses the same file as B and C', () => {
    const names = ['a.safetensors', 'b.safetensors', 'c.safetensors']
    const caps = { checkpoints: names, diffusionModels: names, loras: [], nodes: {} } as unknown as ServerCapabilities
    const r = { ...DEFAULT_RECIPE, mode: 'addDifference' as const, a: 'a.safetensors', b: 'b.safetensors', c: 'b.safetensors', outputName: 'm' }
    expect(validateRecipe(r, caps, null)).toContain(G)
    expect(validateRecipe({ ...r, c: 'c.safetensors' }, caps, null)).not.toContain(G)
  })
})

describe('a sweep image whose submit loses its answer', () => {
  let server: Server
  let mode: 'reset' | '502' | 'resetNotTaken'
  let held: string | null
  let url: string
  beforeEach(async () => {
    held = null
    server = createServer((req, res) => {
      let body = ''
      req.on('data', (c) => (body += c))
      req.on('end', () => {
        if (req.url === '/prompt') {
          if (mode !== 'resetNotTaken') held = (JSON.parse(body) as { prompt_id: string }).prompt_id
          if (mode === '502') res.writeHead(502).end('bad gateway')
          else req.socket.destroy()
        } else if (req.url?.startsWith('/history/')) {
          const id = decodeURIComponent(req.url.slice(9))
          const entry = { status: { completed: true, status_str: 'success', messages: [] }, outputs: { 9: { images: [{ filename: 'a.png', subfolder: '', type: 'output' }] } } }
          res.end(JSON.stringify(id === held ? { [id]: entry } : {}))
        } else if (req.url === '/queue') res.end(JSON.stringify({ queue_running: [], queue_pending: [] }))
        else res.end('PNG')
      })
    })
    await new Promise<void>((r) => server.listen(0, '127.0.0.1', r))
    url = `http://127.0.0.1:${(server.address() as AddressInfo).port}`
  })
  afterEach(() => new Promise((r) => server.close(r)))

  const state = (at = url): RenderState => ({ client: new ComfyClient(at), promptId: null, submitting: null, cancelled: false, outcomes: new Map(), wake: null }) as unknown as RenderState
  const run = (st: RenderState) => renderPrompt(st, {}, new Set(['9']), 'c', { pollMs: 5, historyRetryMs: 1 })

  it('finds the prompt again after a reset and after a 502 of a proxy', async () => {
    for (const m of ['reset', '502'] as const) {
      mode = m
      const st = state()
      expect(await run(st)).toMatchObject({ status: 'ok' })
      expect(st.promptId).toBe(held)
    }
  })

  it('fails only this image when the server never took it', async () => {
    mode = 'resetNotTaken'
    expect(await run(state())).toMatchObject({ status: 'error', message: expect.stringMatching(/did not take this prompt/) })
  })

  it('still ends at once when the connection is refused', async () => {
    await expect(run(state('http://127.0.0.1:1'))).rejects.toBeInstanceOf(ConnectionLost)
  })
})

describe('a damaged keys.json', () => {
  const encryption: KeyEncryption = {
    isEncryptionAvailable: () => true,
    encryptString: (s) => Buffer.from(`enc:${s}`),
    decryptString: (b) => b.toString().slice(4)
  }
  let dir: string
  beforeEach(() => {
    dir = mkdtempSync(join(tmpdir(), 'rulz-keys-'))
  })
  afterEach(() => rmSync(dir, { recursive: true, force: true }))
  const store = (env = {}): KeyStore => new KeyStore(dir, encryption, { home: join(dir, 'none'), env })

  it.each([
    ['empty', ''],
    ['zero-filled', '\0'.repeat(40)],
    ['cut off', '{"VAST_API_KEY":"ZW5j'],
    ['a list', '[]']
  ])('is skipped, kept aside and replaced by the next save (%s)', (_name, text) => {
    writeFileSync(join(dir, 'keys.json'), text)
    const k = store({ VAST_API_KEY: 'from-the-environment' })
    expect(k.read('VAST_API_KEY')).toMatchObject({ value: 'from-the-environment', from: 'env', appUnreadable: true })
    expect(k.status()).toMatchObject({ set: { VAST_API_KEY: true, HF_TOKEN: false } })
    expect(k.set('HF_TOKEN', 'hf_made_up_token_1').appUnreadable.HF_TOKEN).toBe(false)
    expect(k.get('HF_TOKEN')).toBe('hf_made_up_token_1')
    const kept = readdirSync(dir).filter((n) => /^keys\.damaged-\d+\.json$/.test(n))
    expect(kept).toHaveLength(1)
    expect(readFileSync(join(dir, kept[0]), 'utf8')).toBe(text)
  })

  it('writes nothing over a file that cannot be read at all, and names it', () => {
    mkdirSync(join(dir, 'keys.json'))
    expect(() => store().status()).toThrow(/keys\.json/)
    expect(() => store().set('HF_TOKEN', 'hf_made_up_token_1')).toThrow(/could not be read/)
    expect(readdirSync(dir)).toEqual(['keys.json'])
  })
})

vi.setConfig({ testTimeout: 20_000 })
