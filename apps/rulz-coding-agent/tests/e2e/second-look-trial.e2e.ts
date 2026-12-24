// "Second look" trial with a real model (manual): needs RulZ LLM Suite serving a model. No app window. Run with
//   $env:RULZ_REAL = '1'; npx vitest run --config vitest.e2e.config.ts second-look-trial
// It reviews ten small tasks, five with a planted fault, and writes test-results/second-look-trial.md.
// A bad score does not fail the run: the owner reads the report and decides.
import { appendFileSync, mkdirSync, writeFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { describe, it } from 'vitest'
import { CANDIDATE_URLS } from '@shared/defaults'
import { chooseModel, modeHeaders, taskSamplingFields } from '@shared/modes'
import type { ChangedFile, FileDiff } from '@shared/types'
import { changesBudget, collectChanges, parseReview, reviewMessages, reviewRequest } from '../../src/main/agent/secondLook'
import { findServer, RulzClient } from '../../src/main/rulz/client'
import { SECOND_LOOK_CASES, type SecondLookCase } from '../helpers/secondLookCases'

const results = join(resolve(__dirname, '../..'), 'test-results')
const report = join(results, 'second-look-trial.md')
const log = (text: string): void => appendFileSync(report, `${text}\n`)

async function review(client: RulzClient, model: string, nCtx: number, sampling: Record<string, unknown>, c: SecondLookCase) {
  const files: ChangedFile[] = c.files.map((f) => ({ path: f.path, change: f.before === null ? 'created' : f.after === null ? 'deleted' : 'changed' }))
  const diff = async (path: string): Promise<FileDiff> => {
    const f = c.files.find((x) => x.path === path)!
    return { path, before: f.before, after: f.after, binary: false, tooLarge: false }
  }
  const input = { request: c.request, said: [], before: [], memory: '', finalReply: c.finalReply }
  const changes = await collectChanges(files, diff, changesBudget(nCtx, input), new AbortController().signal)
  const messages = reviewMessages({ ...input, changes: changes.text, leftOut: changes.leftOut })
  const result = await client.streamTurn(reviewRequest(model, sampling, messages, nCtx), AbortSignal.timeout(15 * 60_000), {}, modeHeaders('coding', false))
  return { result, parsed: parseReview(result.content, result.finishReason, changes.leftOut, Date.now()) }
}

describe.runIf(process.env.RULZ_REAL === '1')('second look with a real model', () => {
  it('reviews ten small tasks and writes down the score', async () => {
    mkdirSync(results, { recursive: true })
    writeFileSync(report, `# Second look trial\n\nStarted ${new Date().toISOString()}\n`)
    const server = await findServer(CANDIDATE_URLS, '')
    if (server.status !== 'connected') throw new Error(`RulZ LLM Suite was not found (${server.status}).`)
    const client = new RulzClient(() => ({ url: server.url, apiKey: '' }))
    const choice = chooseModel('', false, server.models)
    if (!choice.ok) throw new Error(choice.reason)
    const model = choice.model
    const nCtx = (await client.modelProps(model)).nCtx ?? 32768
    const sampling = taskSamplingFields(model, undefined, 'coding', await client.modelModes(model))
    log(`Model: ${model}\nContext: ${nCtx}\n`)

    let found = 0
    let clean = 0
    let incomplete = 0
    let failed = 0
    for (const c of SECOND_LOOK_CASES) {
      const started = Date.now()
      log(`\n## ${c.id}\n\n${c.fault ? `Planted fault: ${c.fault.what}` : 'Nothing wrong with this one.'}\n`)
      try {
        const { result, parsed } = await review(client, model, nCtx, sampling, c)
        const done = parsed.status === 'done'
        if (!done) incomplete++
        const good = done && (c.fault ? c.fault.found(parsed.text) : parsed.findings === 0)
        if (good) c.fault ? found++ : clean++
        const verdict = !done ? `INCOMPLETE: ${parsed.why}` : c.fault ? (good ? 'FOUND the fault' : 'MISSED the fault') : good ? 'OK, nothing reported' : `FALSE ALARM (${parsed.findings})`
        log(`Verdict: **${verdict}**\nTime: ${Math.round((Date.now() - started) / 1000)} s; finish: ${result.finishReason}\n\n\`\`\`\`text\n${result.content || '(empty)'}\n\`\`\`\``)
      } catch (e) {
        failed++
        log(`Verdict: **FAILED: ${e instanceof Error ? e.message : String(e)}** (${Math.round((Date.now() - started) / 1000)} s)`)
      }
    }
    const faults = SECOND_LOOK_CASES.filter((c) => c.fault).length
    log(
      `\n## Score\n\n- Faults found: ${found} of ${faults}\n- Correct tasks with no false finding: ${clean} of ${SECOND_LOOK_CASES.length - faults}\n` +
        `- Incomplete reviews: ${incomplete}\n- Requests that failed: ${failed}\n\nThe fault check matches key words, so read the answers too.\nFinished ${new Date().toISOString()}`
    )
  }, 3 * 60 * 60_000)
})
