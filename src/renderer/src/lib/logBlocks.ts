/** Lines per block of the log view. */
const BLOCK = 200

/**
 * The log as blocks of text, for the log view: a batch of new lines changes only the last block, so the browser does not
 * lay out thousands of lines again up to ten times a second. Every block but the last ends with a line break: without it,
 * an empty line at the end of a block would not show.
 */
export function logBlocks(lines: string[]): string[] {
  const out: string[] = []
  for (let i = 0; i < lines.length; i += BLOCK) {
    const text = lines.slice(i, i + BLOCK).join('\n')
    out.push(i + BLOCK < lines.length ? `${text}\n` : text)
  }
  return out
}
