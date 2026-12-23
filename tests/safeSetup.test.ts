import { readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { dirname, join } from 'node:path'
import { describe, expect, it } from 'vitest'
import pkg from '../package.json'
// @ts-expect-error a plain script without types
import { withoutUnsafeRead } from '../scripts/safe-setup.mjs'

const file = join(dirname(createRequire(import.meta.url).resolve('app-builder-lib/package.json')), 'templates', 'nsis', 'multiUser.nsh')
const original = readFileSync(file, 'utf8')

describe("the setup script without electron-builder's unsafe read", () => {
  it('takes out the block that reads past the end, and nothing else', () => {
    const safe: string = withoutUnsafeRead(original)
    // The reads are gone; the folder is still the one the script had before the block.
    expect(safe).not.toMatch(/SHGetKnownFolderPath|&w\$\{NSIS_MAX_STRLEN\}|System::Store/)
    expect(safe).toMatch(/StrCpy \$0 "\$LocalAppData\\Programs"\n {6}# .*\n {6}StrCpy \$INSTDIR "\$0\\\$\{APP_FILENAME\}"/)
    const lines = new Set(original.split(/\r?\n/))
    expect(safe.split('\n').filter((l) => !lines.has(l))).toHaveLength(original === safe ? 0 : 1)
    expect(withoutUnsafeRead(safe)).toBe(safe)
  })

  it('stops the build when the script is not the one it knows', () => {
    expect(() => withoutUnsafeRead('!macro setInstallModePerUser\n!macroend\n')).toThrow(/not as expected/)
  })

  it('runs before every build of the setup', () => {
    expect(pkg.scripts['build:win']).toMatch(/node scripts\/safe-setup\.mjs && electron-builder/)
  })
})
