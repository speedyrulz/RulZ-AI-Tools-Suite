// Decodes a text file the user picked, in the main process (document folders) and in the window (attachments), so without Buffer.

/**
 * The text of a file, or null when it is not text. Notepad and Windows PowerShell also write UTF-16 (with a mark at the
 * start) and Windows-1252.
 */
export function decodeText(b: Uint8Array): string | null {
  const utf16 = b[0] === 0xff && b[1] === 0xfe ? 'utf-16le' : b[0] === 0xfe && b[1] === 0xff ? 'utf-16be' : null
  if (utf16) {
    const text = new TextDecoder(utf16).decode(b)
    return text.slice(0, 8192).includes('\0') ? null : text
  }
  if (b.subarray(0, 8192).includes(0)) return null
  // This leaves out the mark at the start.
  const text = new TextDecoder().decode(b)
  const wrong = text.match(/\uFFFD/g)?.length ?? 0
  // A UTF-8 file with a damaged letter still has its other letters right; in a Windows-1252 file almost none are.
  if (!wrong || (text.match(/[^\x00-\x7F\uFFFD]/g)?.length ?? 0) >= wrong) return text
  // By hand: Electron does not have every decoder of Node, and some versions of Node read 0x80 to 0x9F as control characters.
  let out = ''
  for (let i = 0; i < b.length; i += 8192) out += String.fromCharCode(...b.subarray(i, i + 8192))
  return out.replace(/[\x80-\x9F]/g, (c) => WINDOWS_1252[c.charCodeAt(0) - 0x80])
}

/** What Windows-1252 has at 0x80 to 0x9F, where Latin-1 has control characters. Five places are not used. */
const WINDOWS_1252 = '€\x81‚ƒ„…†‡ˆ‰Š‹Œ\x8DŽ\x8F\x90‘’“”•–—˜™š›œ\x9DžŸ'
