/** Lists and quotes inside each other beyond this are shown as plain text: drawing them freezes or crashes the window. */
export const MAX_NESTING = 100

/** Whether one line opens more than MAX_NESTING lists or quotes inside each other (a looping model writes "- - - -" or ">>>>"). */
export function nestsTooDeep(text: string): boolean {
  const start = /[ \t]*/y
  const marker = /(?:>|[-*+](?=[ \t\r\n]|$)|\d{1,9}[.)](?=[ \t\r\n]|$))[ \t]*/y
  for (let at = 0; at < text.length; ) {
    const eol = text.indexOf('\n', at)
    const end = eol < 0 ? text.length : eol
    start.lastIndex = at
    let spaces = columns(start.exec(text)![0])
    let markers = 0
    for (marker.lastIndex = start.lastIndex; ; ) {
      const m = marker.exec(text)
      if (!m) break
      markers++
      spaces += columns(m[0])
      // The space after each marker is no indentation; what is left is, at two columns or more a level.
      if (markers + Math.max(0, spaces - markers) / 2 > MAX_NESTING) {
        // Only "- - -" or "* * *" is a dividing line, not a list.
        if (/^(?:-+|\*+)$/.test(text.slice(at, end).replace(/[ \t\r]/g, ''))) break
        return true
      }
    }
    at = end + 1
  }
  return false
}

function columns(s: string): number {
  let n = 0
  for (const c of s) n += c === '\t' ? 4 : c === ' ' ? 1 : 0
  return n
}
