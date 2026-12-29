import { rmSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { startCommand } from '../src/runner/command'
import { runOptions, type JobCommand } from '../src/main/flowOptions'
import { tempDir } from './flowMainRun'

// `options` of an app's job command, started as the runner starts a command. The app is a pretend one: a Node script.

let dir = ''
beforeEach(() => (dir = tempDir('rulz-options-')))
// (an ended command lets go of its working folder a moment later)
afterEach(() => rmSync(dir, { recursive: true, force: true, maxRetries: 30, retryDelay: 100 }))

function app(script: string): JobCommand {
  const file = join(dir, 'jobs.cjs')
  writeFileSync(file, script)
  return { name: 'Pretend App', dir, program: process.execPath, args: [file] }
}

const say = (e: object): string => `console.log('@rulz-job ' + ${JSON.stringify(JSON.stringify(e))})`

describe('options', () => {
  it('keeps every list of one answer: the Captioner gives its prompts and its models together', async () => {
    const lists = { prompt: [{ name: 'Short', value: { user: 'x' } }], model: [{ name: 'A 9B model', value: { repo: 'someone/a-9b-model', file: 'a.gguf' } }] }
    const a = app([say({ event: 'options', lists }), say({ event: 'done' })].join('\n'))
    expect(await runOptions(a, 'caption')).toEqual({ ok: lists })
  })
  it('joins the lists of the same name, and is asked with the kind', async () => {
    const a = app(
      [
        `if (process.argv.slice(2).join(' ') !== 'options --kind train') process.exit(9)`,
        say({ event: 'options', lists: { configs: [{ name: 'Fast', value: { steps: 10 } }] } }),
        `console.log('some other line')`,
        say({ event: 'options', lists: { configs: [{ name: 'Slow', value: { steps: 99 } }], prompts: [] } }),
        say({ event: 'done' })
      ].join('\n')
    )
    expect(await runOptions(a, 'train')).toEqual({
      ok: { configs: [{ name: 'Fast', value: { steps: 10 } }, { name: 'Slow', value: { steps: 99 } }], prompts: [] }
    })
  })

  it('says what went wrong when the app says it', async () => {
    const a = app([say({ event: 'error', code: 'failed', message: 'The saved configs cannot be read.', retry: false }), 'process.exit(2)'].join('\n'))
    expect(await runOptions(a, 'train')).toEqual({ error: 'The saved configs cannot be read.' })
  })

  it('is an error when the app crashes', async () => {
    const a = app([say({ event: 'options', lists: { configs: [] } }), 'process.exit(1)'].join('\n'))
    expect(await runOptions(a, 'train')).toEqual({ error: 'Pretend App could not list its saved choices.' })
  })

  it('is an error when the app cannot be started', async () => {
    const a: JobCommand = { name: 'Pretend App', dir, program: join(dir, 'missing.exe'), args: [] }
    expect(await runOptions(a, 'train')).toHaveProperty('error')
  })

  it('ends an app that does not answer in time', async () => {
    const a = app('setInterval(() => undefined, 1000)')
    let killed = 0
    let ended: Promise<unknown> = Promise.resolve()
    const r = await runOptions(
      a,
      'train',
      {
        start: (spec) => {
          const c = startCommand(spec)
          ended = c.ended
          return {
            ...c,
            kill: () => {
              killed++
              c.kill()
            }
          }
        },
        // (the programs cannot be listed here: the command is ended the plain way)
        list: async () => null,
        act: async () => null,
        sleep: (ms) => new Promise((r) => setTimeout(r, Math.min(ms, 50))),
        now: Date.now
      },
      300
    )
    expect(r).toEqual({ error: 'Pretend App did not answer in time when it was asked for its saved choices.' })
    expect(killed).toBe(1)
    await ended
  })
})
