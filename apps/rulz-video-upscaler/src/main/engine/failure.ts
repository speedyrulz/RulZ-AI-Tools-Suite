// What it means when the engine's process ended by itself.

const NOT_USEFUL = [
  /^\s*$/,
  /^\s*(File "|\^|~|Traceback|During handling|The above exception|warnings\.warn)/,
  /\d+%\|/,
  /\b(it\/s|s\/it|B\/s)\b/,
  /\b\w*Warning\b/,
  /^\s*[-=*#_.\s]+$/
]

/** The line that says most about what happened: the last error, else the last line that is not a progress bar or a warning. */
export function lastUsefulLine(log: readonly string[]): string | null {
  const recent = log.slice(-200)
  const useful = (line: string): boolean => !NOT_USEFUL.some((r) => r.test(line))
  const found = recent.findLast((l) => useful(l) && /^\s*([\w.]+(Error|Exception|Interrupt)|Fatal Python error|Windows fatal exception)\b/.test(l)) ?? recent.findLast(useful)
  const line = found?.trim()
  return line ? (line.length > 300 ? `${line.slice(0, 300)}...` : line) : null
}

const KNOWN: [RegExp, string][] = [
  [
    /CUDA out of memory|OutOfMemoryError|CUDA error: out of memory|CUDA_ERROR_OUT_OF_MEMORY/i,
    'The graphics card ran out of memory. Close other programs that use the card, or choose Full HD instead of 2K, then start again. Finished parts are kept.'
  ],
  [
    /WinError 1455|os error 1455|paging file is too small|DefaultCPUAllocator: not enough memory|^\s*MemoryError\b/im,
    'Windows ran out of memory because its paging file is too small. Close other programs, or let Windows manage the size of the paging file (System, Advanced system settings, Performance, Advanced, Virtual memory), then start again. Finished parts are kept.'
  ],
  [/WinError 112|os error 112|Errno 28|No space left on device|not enough space on the disk/i, 'The drive is full. Free some space, then start again. Finished parts are kept.']
]

/** Windows' own exit codes, which come without a line in the log. */
const CODES: Record<number, string> = {
  0xc0000017: KNOWN[1][1],
  0xc000012d: KNOWN[1][1],
  0xc0000135: 'The engine could not start because a file of Windows is missing. Install the Visual C++ runtime from the Engine page, then start again.',
  0xc0000142: 'Windows could not start the engine. Restart the PC, then start again.'
}

/** A sentence for text that names one of the usual causes, else null. */
export const knownCause = (text: string): string | null => KNOWN.find(([sign]) => sign.test(text))?.[1] ?? null

const LAST = ' Its last message was: '

/** The sentence without what a program wrote: the end of explainExit, of importProblem and of noCard, and what WanGP said (plain_error and
 *  _why_not_loaded in engine/upscaler/wangp.py). */
export const withoutLog = (text: string): string => {
  const [said] = text.split(LAST)
  return said
    .replace(/ It said: [^]*$/, '')
    .replace(/(WanGP stopped with an error|WanGP did not start):[^]*?(?=\. The log (?:on the Engine page )?has|$)/, '$1')
    .replace(/(There is not enough space for the models\.)[^]*$/, '$1')
    .replace(/(A part of WanGP is missing or does not start) \([^]*\)(?=\. Set the engine up)/, '$1')
}

export function explainExit(code: number | null, log: readonly string[], doing: string): string {
  const known = knownCause(log.slice(-80).join('\n'))
  if (known) return known
  const byCode = code === null ? undefined : CODES[code < 0 ? code + 0x1_0000_0000 : code]
  if (byCode) return byCode
  const line = lastUsefulLine(log)
  const said = line ? `${LAST}${line}` : ` It left no message${code === null ? '' : ` (exit code ${code})`}.`
  return `The engine stopped unexpectedly ${doing}. Finished parts are kept, so start again to go on. If it happens again, look at the log on the Engine page.${said}`
}
