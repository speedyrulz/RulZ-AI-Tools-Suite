import { describe, expect, it } from 'vitest'
import type { ContextApi } from '../src/main/chat/context'
import { countTimeoutMs, roughConversationTokens } from '../src/main/chat/service'
import type { WireMessage } from '../src/shared/types'

describe('count timeout', () => {
  it('is 15 s for small prompts and grows with size up to 2 minutes', () => {
    expect(countTimeoutMs(0)).toBe(15_000)
    expect(countTimeoutMs(1)).toBe(20_000)
    expect(countTimeoutMs(20_000)).toBe(20_000)
    expect(countTimeoutMs(100_000)).toBe(40_000)
    expect(countTimeoutMs(10_000_000)).toBe(120_000)
  })
})

describe('rough conversation count (template count failed)', () => {
  const msgs = [
    { role: 'system', content: 'abcd' },
    { role: 'user', content: 'efghij' }
  ] as WireMessage[]

  it('counts each message text plus a margin per message and the tools', async () => {
    const api: ContextApi = {
      countConversation: async () => null,
      countText: async (t) => t.length,
      countTools: async () => 5
    }
    // 64 base + (4 + 16) + (6 + 16) + 5 tools
    expect(await roughConversationTokens(msgs, api)).toBe(111)
  })

  it('is null when even the text cannot be counted', async () => {
    const api: ContextApi = { countConversation: async () => null, countText: async () => null }
    expect(await roughConversationTokens(msgs, api)).toBeNull()
  })
})
