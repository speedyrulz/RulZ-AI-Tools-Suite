// Quitting while a vast.ai rental runs (settleRentals in src/main/index.ts). index.ts needs Electron and cannot be loaded
// here, so the function is taken out of its source and run with fakes.
import { readFileSync } from 'node:fs'
import ts from 'typescript'
import { describe, expect, it } from 'vitest'
import { quitQuestion } from '../src/main/remote/quitQuestion'

const [STOP, LEAVE, CANCEL] = [0, 1, 2]

/** Answers the dialogs one after the other. `during` = whether the app counted as quitting while the rentals were stopped. */
async function quit(answers: number[], errors: string[] = []): Promise<{ ok: boolean; quitting: boolean; during: boolean | null }> {
  const src = readFileSync(new URL('../src/main/index.ts', import.meta.url), 'utf8')
  const from = src.indexOf('  let rentalsSettled = false')
  const to = src.indexOf('  const rentalsRunning = ')
  expect(from).toBeGreaterThan(0)
  expect(to).toBeGreaterThan(from)
  const js = ts.transpileModule(src.slice(from, to), { compilerOptions: { target: ts.ScriptTarget.ES2022 } }).outputText
  const make = new Function('remote', 'dialog', 'quitQuestion', `let quitting = false, mainWindow = null\n${js}\nreturn { settleRentals, quitting: () => quitting }`) as (remote: unknown, dialog: unknown, question: unknown) => { settleRentals: () => Promise<boolean>; quitting: () => boolean }
  let during: boolean | null = null
  const app = make(
    { rentals: { quitSummary: () => ({ running: [{ label: 'r', dollarsPerHour: 1, stopsItself: null }], unsure: [] }), stopAllForQuit: async () => ((during = app.quitting()), errors) } },
    { showMessageBox: async () => ({ response: answers.shift() }) },
    quitQuestion
  )
  const ok = await app.settleRentals()
  return { ok, quitting: app.quitting(), during }
}

describe('closing the window while a rental runs', () => {
  it('counts as quitting before the rentals are stopped, so a run that ends with them is not announced', async () => {
    expect(await quit([STOP])).toEqual({ ok: true, quitting: true, during: true })
    expect(await quit([LEAVE])).toEqual({ ok: true, quitting: true, during: null })
  })

  it('does not count as quitting after Cancel, also when a rental could not be stopped', async () => {
    expect(await quit([CANCEL])).toEqual({ ok: false, quitting: false, during: null })
    expect(await quit([STOP, 1], ['r: failed'])).toEqual({ ok: false, quitting: false, during: true })
  })
})
