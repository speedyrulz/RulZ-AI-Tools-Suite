// Bundles the Model Quantization Optimizer's mqo/ package into engine/mqo, unchanged apart from
// LF line endings and without mqo/app (the engine's own web app, which this app never starts), and writes
// engine/MQO_VERSION.json with the commit and a sha256 per file.
// Usage: node tools/sync-mqo.mjs <path to mqo checkout> <commit>
import { spawnSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { existsSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs'
import { dirname, join, relative, resolve, sep } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const APP_DIR = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const ENGINE_DIR = join(APP_DIR, 'engine')
const BUNDLE_DIR = join(ENGINE_DIR, 'mqo')
const MANIFEST_PATH = join(ENGINE_DIR, 'MQO_VERSION.json')
const TEXT_EXTENSIONS = ['.py', '.sh', '.md', '.json', '.txt']
const SOURCE_NAME = 'Model Quantization Optimizer'

function sha256(buffer) {
  return createHash('sha256').update(buffer).digest('hex')
}

// Lists every file under dir, skipping __pycache__ folders and .pyc files.
function walk(dir, out = []) {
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

// Returns { "mqo/<relative path>": sha256 } for every file under <engineDir>/mqo, keys sorted.
export function hashTree(engineDir) {
  const bundle = join(engineDir, 'mqo')
  if (!existsSync(bundle)) return {}
  const files = {}
  for (const file of walk(bundle)) {
    files[relative(engineDir, file).split(sep).join('/')] = sha256(readFileSync(file))
  }
  const sorted = {}
  for (const key of Object.keys(files).sort()) sorted[key] = files[key]
  return sorted
}

function git(repo, args, options = {}) {
  const result = spawnSync('git', ['-C', repo, ...args], { maxBuffer: 512 * 1024 * 1024, ...options })
  if (result.error) throw result.error
  return result
}

function isForbidden(relPath) {
  const parts = relPath.split('/')
  const name = parts[parts.length - 1]
  return (
    name === '.env' ||
    name === 'job.json' ||
    name.endsWith('.pyc') ||
    parts.some((part) => part === '__pycache__' || part === 'runs' || part === 'captures')
  )
}

export function syncMqo(repoArg, commitArg) {
  const repo = resolve(repoArg)
  if (!/^[0-9a-f]{4,40}$/i.test(commitArg)) throw new Error(`not a commit id: ${commitArg}`)

  const rev = git(repo, ['rev-parse', '--verify', '--quiet', `${commitArg}^{commit}`])
  if (rev.status !== 0) throw new Error(`commit ${commitArg} is not known in ${repo}`)
  const commit = rev.stdout.toString('utf8').trim()

  // Read the archive into memory first, so a failure leaves the existing bundle in place.
  const archive = git(repo, ['archive', '--format=tar', commit, 'mqo/'])
  if (archive.status !== 0) {
    throw new Error(`git archive failed for ${commit}: ${archive.stderr.toString('utf8').trim()}`)
  }

  rmSync(BUNDLE_DIR, { recursive: true, force: true })
  mkdirSync(ENGINE_DIR, { recursive: true })
  // Extract with cwd set to the engine folder: a "C:" path in -C breaks Git Bash's GNU tar.
  const tar = spawnSync('tar', ['-x', '-f', '-'], { input: archive.stdout, cwd: ENGINE_DIR })
  if (tar.error) throw tar.error
  if (tar.status !== 0) throw new Error(`tar failed: ${tar.stderr.toString('utf8').trim()}`)

  if (!existsSync(BUNDLE_DIR)) throw new Error(`commit ${commit} has no mqo/ folder`)
  // The engine's own web app (a local server with its page): only `mqo app` uses it, which this app never runs.
  rmSync(join(BUNDLE_DIR, 'app'), { recursive: true, force: true })

  const files = walk(BUNDLE_DIR)
  for (const file of files) {
    const rel = relative(ENGINE_DIR, file).split(sep).join('/')
    if (isForbidden(rel)) throw new Error(`refusing to bundle ${rel}: not a source file`)
    if (TEXT_EXTENSIONS.some((ext) => file.endsWith(ext))) {
      const buffer = readFileSync(file)
      if (buffer.includes(0x0d)) {
        // latin1 round-trips every byte, so only the CR bytes change.
        const lf = Buffer.from(buffer.toString('latin1').replace(/\r\n?/g, '\n'), 'latin1')
        writeFileSync(file, lf)
      }
    }
  }

  const initText = readFileSync(join(BUNDLE_DIR, '__init__.py'), 'utf8')
  const match = initText.match(/__version__\s*=\s*["']([^"']+)["']/)
  if (!match) throw new Error('mqo/__init__.py has no __version__')
  const version = match[1]

  const hashes = hashTree(ENGINE_DIR)
  const manifest = { source: SOURCE_NAME, commit, version, files: hashes }
  writeFileSync(MANIFEST_PATH, JSON.stringify(manifest, null, 2) + '\n')

  const count = Object.keys(hashes).length
  return { commit, version, count }
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  const [, , repoArg, commitArg] = process.argv
  if (!repoArg || !commitArg) {
    console.error('usage: node tools/sync-mqo.mjs <path to mqo checkout> <commit>')
    process.exit(1)
  }
  try {
    const { commit, version, count } = syncMqo(repoArg, commitArg)
    console.log(`Bundled ${count} files of ${SOURCE_NAME} ${version} at commit ${commit} into engine/mqo`)
  } catch (error) {
    console.error(`sync-mqo: ${error.message}`)
    process.exit(1)
  }
}
