// Copies the contract shared with RulZ Studio (the desktop app) into src/shared, byte for byte.
// Run after changing it there: npm run sync-shared [path to the desktop app]
// phone.ts is the contract; types.ts and video.ts are what it (and the phone's own logic) import.
// All three are free of node: imports and heavy libraries. tests/shared.test.ts checks the copies are identical.
import { copyFileSync, existsSync, mkdirSync } from 'node:fs'
import { join, resolve } from 'node:path'

const desktop = resolve(process.argv[2] ?? join(import.meta.dirname, '..', '..', 'rulz-studio'))
const from = join(desktop, 'src', 'shared')
if (!existsSync(from)) {
  console.error(`Can't find RulZ Studio's shared code in ${from}. Pass the desktop app's folder.`)
  process.exit(1)
}
const to = join(import.meta.dirname, '..', 'src', 'shared')
mkdirSync(to, { recursive: true })
for (const file of ['phone.ts', 'types.ts', 'video.ts']) {
  copyFileSync(join(from, file), join(to, file))
  console.log(`copied ${file}`)
}
