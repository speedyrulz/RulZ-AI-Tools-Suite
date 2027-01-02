// Length cuts that must not go through an emoji (llama-server refuses a request with half of one), and writing many
// failed dataset outputs again.
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, describe, expect, it } from 'vitest'
import { DatasetService } from '../src/main/dataset/service'
import { normalizeSetup } from '../src/main/adventure/store'
import { parseChoosing, worldDigest } from '../src/shared/adventurePrompts'
import { clipForJudge, judgeMessages } from '../src/shared/judge'
import { afterPiece } from '../src/shared/novelRun'
import { appendVoiceNote } from '../src/shared/novelVoice'
import { speechParts } from '../src/shared/voice'

const lone = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/
/** In one of the two an emoji is across the cut, wherever the cut is. */
const both = (n: number): string[] => ['\u{1F600}'.repeat(n), `x${'\u{1F600}'.repeat(n)}`]

describe('a length cut leaves no half emoji', () => {
  it('in the request to the judge, which still says how much was left out', () => {
    for (const t of both(9000)) expect(String(judgeMessages(t, t, 'b', '')[1].content)).not.toMatch(lone)
    const text = `${'a'.repeat(9000)}${'b'.repeat(9000)}`
    const clipped = clipForJudge(text)
    expect(clipped).toMatch(/^a{5980}\n\n\[\.\.\. 6.?040 characters left out \.\.\.\]\n\nb{5980}$/)
  })
  it('in the text after the cursor of a Writing request', () => {
    for (const t of both(1500)) expect(afterPiece(t)).not.toMatch(lone)
  })
  it('in the choices, the world and the setup of an adventure', () => {
    for (const t of both(200)) {
      const r = parseChoosing(JSON.stringify({ ended: false, choices: [t, 'b', 'c'], changes: {} }), 3)
      expect(r.ok && r.value.choices.join(' ')).not.toMatch(lone)
    }
    for (const t of both(5000)) {
      expect(worldDigest({ title: 'T', style: '', premise: '', chapters: [], bible: [{ id: 'a', name: 'A', kind: 'character', aliases: [], body: t }] } as never, 2000)).not.toMatch(lone)
      expect(normalizeSetup({ premise: t }).premise).not.toMatch(lone)
    }
  })
  it('in a voice note and in the parts read aloud', () => {
    for (const t of both(400)) {
      expect(appendVoiceNote('---\nname: A\n---\nBody\n', t)).not.toMatch(lone)
      expect(speechParts(t).join('|')).not.toMatch(lone)
    }
  })
})

describe('writing many outputs of a dataset again', () => {
  const dir = mkdtempSync(join(tmpdir(), 'rulz-dataset-'))
  afterAll(() => rmSync(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 }))

  it('does not go through the whole list of ids once per output', async () => {
    const s = new DatasetService({ userData: dir, chat: {} as never, models: { list: () => [{ id: 'm', name: 'M' }], ready: () => undefined, ensure: () => new Promise(() => undefined) } as never, gate: { take: () => 'busy' }, onChange: () => undefined, onDelta: () => undefined, sleep: () => new Promise(() => undefined) })
    const run = await s.create({
      title: 'T',
      config: { template: 'Say {{input}}', systemPrompt: '', models: [{ modelId: 'm', temperature: 1, topP: null, maxTokens: 10 }], samples: 1, thinkingOff: true },
      inputs: Array.from({ length: 300 }, (_, i) => ({ input: `n${i}` }))
    })
    let reads = 0
    const ids = new Proxy(run.items.map((i) => i.id), { get: (t, k) => (reads++, Reflect.get(t, k)) })
    // A run in progress, so only the marking is done.
    await s.start(run.id)
    await s.retry(run.id, ids)
    expect(reads).toBeLessThan(5 * ids.length)
  })
})
