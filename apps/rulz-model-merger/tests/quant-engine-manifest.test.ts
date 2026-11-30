import { createHash } from 'node:crypto'
import { existsSync, readFileSync, readdirSync } from 'node:fs'
import { join, relative, sep } from 'node:path'
import { fileURLToPath } from 'node:url'
import { describe, expect, it } from 'vitest'

const APP_DIR = fileURLToPath(new URL('..', import.meta.url))
const ENGINE_DIR = join(APP_DIR, 'engine')
const BUNDLE_DIR = join(ENGINE_DIR, 'mqo')
const MANIFEST_PATH = join(ENGINE_DIR, 'MQO_VERSION.json')

type Manifest = { source: string; commit: string; version: string; files: Record<string, string> }

// Every file under dir, skipping __pycache__ folders and .pyc files.
function walk(dir: string, out: string[] = []): string[] {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = join(dir, entry.name)
    if (entry.isDirectory()) {
      if (entry.name !== '__pycache__') walk(full, out)
    } else if (entry.isFile() && !entry.name.endsWith('.pyc')) {
      out.push(full)
    }
  }
  return out
}

function sha256(file: string): string {
  return createHash('sha256').update(readFileSync(file)).digest('hex')
}

function rel(file: string): string {
  return relative(ENGINE_DIR, file).split(sep).join('/')
}

describe('bundled Model Quantization Optimizer engine', () => {
  const manifest = JSON.parse(readFileSync(MANIFEST_PATH, 'utf8')) as Manifest

  it('records a full 40-hex commit', () => {
    expect(manifest.commit).toMatch(/^[0-9a-f]{40}$/)
  })

  it('lists exactly the files under engine/mqo, with matching sha256 hashes', () => {
    const actual: Record<string, string> = {}
    for (const file of walk(BUNDLE_DIR)) actual[rel(file)] = sha256(file)

    expect(Object.keys(actual).sort()).toEqual(Object.keys(manifest.files).sort())
    for (const [path, hash] of Object.entries(manifest.files)) {
      expect(actual[path], `hash of ${path}`).toBe(hash)
    }
  })

  it('states the mqo version that __init__.py declares', () => {
    const init = readFileSync(join(BUNDLE_DIR, '__init__.py'), 'utf8')
    expect(init).toContain(`__version__ = "${manifest.version}"`)
  })

  it('contains no .env file anywhere under engine', () => {
    const envFiles = walk(ENGINE_DIR).filter((file) => file.split(sep).pop() === '.env')
    expect(envFiles).toEqual([])
  })

  it('keeps remote/bootstrap.sh free of carriage returns', () => {
    const bootstrap = join(BUNDLE_DIR, 'remote', 'bootstrap.sh')
    expect(existsSync(bootstrap)).toBe(true)
    expect(readFileSync(bootstrap).includes(0x0d)).toBe(false)
  })
})
