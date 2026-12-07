// Writes dist/BUILD_STAMP: "sha256:<hex>" over the front end's source files. The Python twin is
// rulztrainer/app/buildstamp.py; a pytest recomputes it, so a source change without a rebuild cannot merge.
//
// Files (regular files only; symlinks and anything else are skipped), paths relative to web/ with forward slashes,
// in sorted path order (plain string order; every path is ASCII):
//   index.html, package.json, package-lock.json, vite.config.ts   (always; a missing one is an error)
//   tsconfig*.json, .env, .env.*                                  (those that exist, matched case-sensitively)
//   src/**, public/**                                             (public/ only if it exists)
// Bytes hashed, per file:   path (UTF-8)  0x00  content  0x00
// where content has every CRLF (0x0D 0x0A) turned into LF (0x0A), whatever the checkout's line endings.
// .env files are in because Vite inlines VITE_* values into the build.
// This script always runs its job when started (no "am I the entry point" check that could skip silently).
import { createHash } from 'node:crypto'
import { readdirSync, readFileSync, writeFileSync, mkdirSync } from 'node:fs'
import { join, dirname } from 'node:path'
import { fileURLToPath } from 'node:url'

const WEB = join(dirname(fileURLToPath(import.meta.url)), '..')

function walk(rel, out) {
  let entries
  try {
    entries = readdirSync(join(WEB, rel), { withFileTypes: true })
  } catch (e) {
    if (e.code === 'ENOENT') return // an optional folder that is not there
    throw e
  }
  for (const d of entries) {
    const r = `${rel}/${d.name}`
    if (d.isDirectory()) walk(r, out)
    else if (d.isFile()) out.push(r)
  }
}

function stampFiles() {
  const files = ['index.html', 'package.json', 'package-lock.json', 'vite.config.ts']
  for (const d of readdirSync(WEB, { withFileTypes: true })) {
    if (!d.isFile()) continue
    if (/^tsconfig.*\.json$/.test(d.name) || d.name === '.env' || d.name.startsWith('.env.')) files.push(d.name)
  }
  walk('src', files)
  walk('public', files)
  return files.sort((a, b) => (a < b ? -1 : a > b ? 1 : 0))
}

function lfBytes(buf) {
  const out = Buffer.allocUnsafe(buf.length)
  let n = 0
  for (let i = 0; i < buf.length; i++) {
    if (buf[i] === 0x0d && buf[i + 1] === 0x0a) continue // drop the CR of a CRLF
    out[n++] = buf[i]
  }
  return out.subarray(0, n)
}

const h = createHash('sha256')
const zero = Buffer.from([0])
for (const rel of stampFiles()) {
  h.update(Buffer.from(rel, 'utf8'))
  h.update(zero)
  h.update(lfBytes(readFileSync(join(WEB, rel))))
  h.update(zero)
}
const stamp = `sha256:${h.digest('hex')}`
mkdirSync(join(WEB, 'dist'), { recursive: true })
writeFileSync(join(WEB, 'dist', 'BUILD_STAMP'), stamp)
console.log(`BUILD_STAMP ${stamp}`)
