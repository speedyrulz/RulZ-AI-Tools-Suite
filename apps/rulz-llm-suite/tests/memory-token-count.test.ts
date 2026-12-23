/// <reference lib="dom" />
// Memory audit F2: the token count of a chat with photos does not send the photos over IPC (main counts only the image
// parts), while the request that generates the reply still carries the real data URLs and the chat is not changed.
declare global {
  interface Window {
    rulz: import('@shared/ipc').RulzApi
  }
}

import { beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_SAMPLING } from '@shared/defaults'
import type { AppSettings, Attachment, ChatRequest, Conversation, LoadedInstance, ModelEntry, StreamEvent, WireMessage } from '@shared/types'
import { gateFake, type GateFake } from './helpers/gateFake'

vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { error: vi.fn(), message: vi.fn(), success: vi.fn(), warning: vi.fn() }) }))

type Call = { channel: string; args: unknown[] }
let calls: Call[] = []
const listeners = new Map<string, ((p: unknown) => void)[]>()
let lock: GateFake = gateFake(1, (st) => (listeners.get('gate:changed') ?? []).forEach((fn) => fn(st)))

vi.stubGlobal('window', {
  matchMedia: () => ({ matches: false, addEventListener: () => undefined }),
  rulz: {
    invoke: async (channel: string, ...args: unknown[]) => {
      calls.push({ channel, args })
      const g = lock.handle(channel, args)
      if (g) return g.value
      if (channel === 'chat:start') {
        const req = args[0] as ChatRequest
        queueMicrotask(() => {
          for (const fn of listeners.get('chat:event') ?? []) fn({ type: 'delta', requestId: req.requestId, content: 'A cat.' } as StreamEvent)
          for (const fn of listeners.get('chat:event') ?? []) fn({ type: 'done', requestId: req.requestId, stats: { stopReason: 'stop' } as never } as StreamEvent)
        })
        return undefined
      }
      if (channel === 'chat:countTokens') return 42
      if (channel === 'conversations:save') {
        const c = args[0] as Conversation
        return { id: c.id, title: c.title, folder: null, pinned: false, createdAt: c.createdAt, updatedAt: c.updatedAt, messageCount: 0 }
      }
      if (channel === 'conversations:list' || channel === 'folders:list' || channel === 'presets:list' || channel === 're:poolChats') return []
      if (channel === 'models:modeDefaults') return {}
      return null
    },
    on: (channel: string, fn: (p: unknown) => void) => {
      listeners.set(channel, [...(listeners.get(channel) ?? []), fn])
      return () => undefined
    }
  }
})

const DATA_A = `data:image/png;base64,${'A'.repeat(4000)}`
const DATA_B = `data:image/jpeg;base64,${'B'.repeat(4000)}`
const photo = (id: string, dataUrl: string): Attachment => ({ id, kind: 'image', name: `${id}.png`, mime: 'image/png', sizeBytes: dataUrl.length, dataUrl })

const entry = (id: string): ModelEntry => ({ id, name: id, path: id, sizeBytes: 1, files: [], modifiedAt: 0 }) as unknown as ModelEntry
const ready = (modelId: string): LoadedInstance => ({ instanceId: `i-${modelId}`, modelId, modelName: modelId, status: 'ready', contextLength: 32768, adapters: [], hasVision: true }) as unknown as LoadedInstance
const settings = {
  defaultSampling: DEFAULT_SAMPLING,
  defaultSystemPrompt: '',
  contextOverflow: 'truncateMiddle',
  toolsEnabled: false,
  toolMode: 'all',
  toolBudgetTokens: 6000,
  disabledTools: [],
  confirmToolCalls: true,
  allowedTools: [],
  re: { modelId: '', toolBudgetTokens: 16000, autoApproveStatic: false, maxToolRounds: 80 }
} as unknown as AppSettings

const countCalls = (): { messages: WireMessage[] }[] => calls.filter((c) => c.channel === 'chat:countTokens').map((c) => ({ messages: c.args[1] as WireMessage[] }))
const imageParts = (messages: WireMessage[]): number =>
  messages.reduce((n, m) => n + (typeof m.content === 'string' ? 0 : m.content.filter((p) => p.type === 'image_url').length), 0)

let useChat: typeof import('../src/renderer/src/stores/chat').useChat
let withoutImageData: typeof import('../src/renderer/src/stores/chat').withoutImageData
let useModels: typeof import('../src/renderer/src/stores/models').useModels
let useApp: typeof import('../src/renderer/src/stores/app').useApp

beforeAll(async () => {
  vi.resetModules()
  ;({ useChat, withoutImageData } = await import('../src/renderer/src/stores/chat'))
  ;({ useModels } = await import('../src/renderer/src/stores/models'))
  ;({ useApp } = await import('../src/renderer/src/stores/app'))
  await useChat.getState().init()
})

beforeEach(() => {
  calls = []
  useApp.setState({ settings })
  useModels.setState({ models: [entry('A')], instances: [ready('A')], modeDefaults: {}, activeModelId: 'A' })
  useChat.setState({ current: null, generation: null, genConversation: null, handoff: null, autoLoadingModelId: null, toolApproval: null, poolChats: [], queued: [], tokenCount: null })
})

describe('withoutImageData', () => {
  it('blanks the image urls, keeps every part, and leaves the messages it was given as they were', () => {
    const wire: WireMessage[] = [
      { role: 'system', content: 'sys' },
      { role: 'user', content: [{ type: 'text', text: 'look' }, { type: 'image_url', image_url: { url: DATA_A } }, { type: 'image_url', image_url: { url: DATA_B } }] },
      { role: 'assistant', content: 'ok' }
    ]
    const out = withoutImageData(wire)
    expect(JSON.stringify(out)).not.toContain('data:')
    expect(imageParts(out)).toBe(2)
    expect(out[1].content).toEqual([{ type: 'text', text: 'look' }, { type: 'image_url', image_url: { url: '' } }, { type: 'image_url', image_url: { url: '' } }])
    expect(out[0]).toBe(wire[0])
    expect(out[2]).toBe(wire[2])
    // The input is untouched.
    expect((wire[1].content as { image_url?: { url: string } }[])[1].image_url?.url).toBe(DATA_A)
  })
})

describe('the token count of a chat with photos', () => {
  it('sends no image data to chat:countTokens, with the same number of image parts, and does not change the chat', async () => {
    const conv = {
      id: 'c1', title: 't', folder: null, pinned: false, createdAt: 1, updatedAt: 1, modelId: 'A', systemPrompt: '', sampling: DEFAULT_SAMPLING, presetId: null,
      messages: [{ id: 'm1', role: 'user', content: 'what is this', createdAt: 1, attachments: [photo('p1', DATA_A), photo('p2', DATA_B)] }]
    } as unknown as Conversation
    useChat.setState({ current: conv })
    vi.useFakeTimers()
    try {
      useChat.getState().refreshTokenCount()
      await vi.advanceTimersByTimeAsync(700)
    } finally {
      vi.useRealTimers()
    }
    const counts = countCalls()
    expect(counts).toHaveLength(1)
    expect(JSON.stringify(counts[0].messages)).not.toContain('data:')
    expect(imageParts(counts[0].messages)).toBe(2)
    // The chat still holds its photos.
    expect(useChat.getState().current?.messages[0].attachments?.map((a) => a.dataUrl)).toEqual([DATA_A, DATA_B])
    expect(useChat.getState().tokenCount).toBe(42)
  })

  it('still sends the real data urls with the reply request', async () => {
    await useChat.getState().send('what is this', [photo('p1', DATA_A), photo('p2', DATA_B)])
    const start = calls.find((c) => c.channel === 'chat:start')
    expect(start).toBeTruthy()
    const req = start!.args[0] as ChatRequest
    const urls = req.messages.flatMap((m) => (typeof m.content === 'string' ? [] : m.content.flatMap((p) => (p.type === 'image_url' ? [p.image_url.url] : []))))
    expect(urls).toEqual([DATA_A, DATA_B])
    // And the chat kept them.
    expect(useChat.getState().current?.messages[0].attachments?.map((a) => a.dataUrl)).toEqual([DATA_A, DATA_B])
  })
})
