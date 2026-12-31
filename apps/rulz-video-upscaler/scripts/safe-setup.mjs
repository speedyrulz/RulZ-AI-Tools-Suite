// electron-builder's setup script asks Windows for the user's program folder and copies NSIS_MAX_STRLEN letters from the
// answer, however short it is. Now and then that read runs past the end of the memory and the setup ends with an access
// violation (0xC0000005) before it installed anything. What it read is never used ($0 is put back right after), so the
// block goes: the setup installs into the same folder as before. Runs before each build; fails when the block is not as
// expected, so an electron-builder update cannot bring the crash back unseen.
import { readFileSync, realpathSync, writeFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { dirname, join } from 'node:path'

const DONE = '      # (the unsafe read of the user program folder is taken out: scripts/safe-setup.mjs)\n'

/** The setup script without the unsafe read; the same text when it is already gone. Throws when it can't tell. */
export function withoutUnsafeRead(text) {
  const nl = text.replace(/\r\n/g, '\n')
  if (nl.includes(DONE)) return text
  const block = /^ {6}System::Store S\n(?:(?! {6}System::Store L\n).*\n)*? {8}System::Call '\*\$2\(&w\$\{NSIS_MAX_STRLEN\} \.s\)'\n(?:(?! {6}System::Store L\n).*\n)*? {6}System::Store L\n/gm
  const found = nl.match(block)
  if (found?.length !== 1 || nl.split('SHGetKnownFolderPath').length !== 2) throw new Error('multiUser.nsh is not as expected: check scripts/safe-setup.mjs against this electron-builder version')
  return nl.replace(block, () => DONE)
}

// Run by itself, not loaded by its test. The real path: the project folder may be opened through a link.
if (process.argv[1] && import.meta.filename === realpathSync(process.argv[1])) {
  const require = createRequire(import.meta.url)
  const file = join(dirname(require.resolve('app-builder-lib/package.json')), 'templates', 'nsis', 'multiUser.nsh')
  const text = readFileSync(file, 'utf8')
  const next = withoutUnsafeRead(text)
  if (next !== text) writeFileSync(file, next)
  console.log(next === text ? 'setup script: already safe' : 'setup script: unsafe read taken out')
}
