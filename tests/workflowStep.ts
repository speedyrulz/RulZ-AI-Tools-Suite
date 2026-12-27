import { execFileSync } from 'node:child_process'
import { existsSync } from 'node:fs'
import { resolve } from 'node:path'

// For the tests that run a step of a GitHub workflow as it is.

/** Git's own bash on Windows: the one in System32 is WSL's. */
export const bash = process.platform === 'win32' ? resolve(execFileSync('git', ['--exec-path'], { encoding: 'utf8' }).trim(), '../../../bin/bash.exe') : '/bin/bash'
export const hasBash = existsSync(bash)

/** Goes ahead of a step that calls python3, a name Windows does not have. Python ends its lines with \r\n there, and the
 *  \r would become part of a tag's name. */
export const PYTHON3 = process.platform === 'win32' ? `python3() { python "$@" | tr -d '\\r'; }` : ''

/** The bash script of the step that starts with `- <first>`, e.g. "name: Push tags" or "id: pick". */
export function stepScript(yml: string, first: string): string {
  const from = yml.indexOf(`      - ${first}\n`)
  if (from < 0) throw new Error(`no step "${first}"`)
  const run = '        run: |\n'
  const lines = yml.slice(yml.indexOf(run, from) + run.length).split('\n')
  const end = lines.findIndex((l) => l !== '' && !l.startsWith('          '))
  return (end < 0 ? lines : lines.slice(0, end)).map((l) => l.slice(10)).join('\n')
}
