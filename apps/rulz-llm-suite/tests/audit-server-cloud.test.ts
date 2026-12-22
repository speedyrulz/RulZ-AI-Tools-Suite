// OpenRouter side: reasoning put back after a tool call without arguments, reasoning_effort "none", free models over the
// limit, and a key check that ends after the key has changed.
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import fixture from './fixtures/openrouter-models.json'
import { mapReasoning } from '../src/main/cloud/translate'
import { createCloudService, type CloudServiceHandle } from '../src/main/cloud/service'
import { DONE, FakeNet, TEST_KEY, chunk, fakeSafeStorage, goodStream, jsonResponse, makeRig, pickInfo, sseResponse, usageChunk } from './helpers/cloudKit'

const cleanups: (() => void)[] = []
afterEach(() => {
  for (const c of cleanups.splice(0).reverse()) c()
})

describe('reasoning_details of a tool call without arguments', () => {
  it('are put back in the next request', async () => {
    const r = await makeRig({ fixture })
    cleanups.push(r.cleanup)
    const details = [{ type: 'reasoning.encrypted', data: 'abc', index: 0 }]
    r.net.handler = (c, n) =>
      n === 1
        ? // The provider sends no argument text for a tool that takes none.
          sseResponse(c, [chunk({ role: 'assistant', reasoning_details: details, tool_calls: [{ index: 0, id: 'c1', type: 'function', function: { name: 'now', arguments: '' } }] }), chunk({}, {}, 'tool_calls'), usageChunk(0.001), DONE])
        : sseResponse(c, goodStream('done', 0.001))
    const tools = [{ type: 'function', function: { name: 'now' } }]
    const ask = async (messages: unknown[]): Promise<void> => {
      const res = await r.gw.fetch(r.modelId, '/v1/chat/completions', { method: 'POST', body: JSON.stringify({ stream: true, tools, messages }) }, 'window')
      await res.text()
    }
    await ask([{ role: 'user', content: 'time?' }])
    await ask([
      { role: 'user', content: 'time?' },
      { role: 'assistant', content: '', tool_calls: [{ id: 'c1', type: 'function', function: { name: 'now', arguments: '' } }] },
      { role: 'tool', tool_call_id: 'c1', content: '12:00' }
    ])
    expect(r.net.chats[1].body?.messages[1].reasoning_details).toEqual(details)
  })
})

describe('reasoning_effort "none"', () => {
  it('turns thinking off, as it does on a model of this PC', () => {
    const info = pickInfo(fixture, 'inclusionai/ling-3.2-flash:free')
    const def = { slug: info.slug, info, contextLimit: 32768, replyLimit: 8192, allowApps: false, addedAt: 0 }
    expect(mapReasoning({ reasoning_effort: 'none' }, def, 1000)).toEqual({ effort: 'none' })
    // The template switch, the more exact field, still wins.
    expect(mapReasoning({ reasoning_effort: 'none', chat_template_kwargs: { enable_thinking: true } }, def, 1000)).not.toEqual({ effort: 'none' })
  })
})

describe('a free model', () => {
  it('still answers when the day is over the limit (a settled cost above its reservation, or a lowered limit)', async () => {
    const r = await makeRig({ fixture, slug: 'inclusionai/ling-3.2-flash:free', limitUsd: 0.5 })
    cleanups.push(r.cleanup)
    const paid = await r.ledger.reserve('a/paid', 400_000)
    if (!paid.ok) throw new Error(paid.message)
    await r.ledger.settle(paid.id, 600_000)
    expect(await r.ledger.reserve('a/paid', 1)).toMatchObject({ ok: false, kind: 'limit' })
    r.net.handler = (c) => sseResponse(c, goodStream('hi', 0))
    const res = await r.gw.fetch(r.modelId, '/v1/chat/completions', { method: 'POST', body: JSON.stringify({ messages: [{ role: 'user', content: 'hi' }] }) }, 'window')
    expect(await res.json()).toMatchObject({ choices: [{ message: { content: 'hi' } }] })
    expect(res.status).toBe(200)
  })
})

describe('a key check that ends after the key was changed', () => {
  it('does not show the old key as the state of the new one', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'cloud-key-'))
    let answerOld: (r: Response) => void = () => undefined
    let slow = false
    const net = new FakeNet((c) => {
      if (c.headers.authorization === `Bearer ${TEST_KEY}`) return slow ? new Promise<Response>((res) => (answerOld = res)) : jsonResponse({ data: { label: 'old' } })
      return jsonResponse({ data: { label: 'new' } })
    })
    const svc: CloudServiceHandle = createCloudService({
      userData: dir, safeStorage: fakeSafeStorage(), onChange: () => undefined, onModels: () => undefined, eject: async () => undefined,
      usersOf: () => 0, forgetDefaults: async () => undefined, appVersion: '0', fetch: net.fetch
    })
    cleanups.push(() => {
      svc.dispose()
      rmSync(dir, { recursive: true, force: true })
    })
    await svc.load()
    await svc.handlers['cloud:setKey'](TEST_KEY)
    slow = true
    const check = svc.handlers['cloud:checkKey']()
    expect((await svc.handlers['cloud:setKey']('sk-or-v1-another-key-0123456789')).key?.label).toBe('new')
    answerOld(jsonResponse({ error: { message: 'No such key' } }, 401))
    await check
    const s = await svc.handlers['cloud:state']()
    expect(s.key?.label).toBe('new')
    expect(s.error).toBeNull()
  })
})
