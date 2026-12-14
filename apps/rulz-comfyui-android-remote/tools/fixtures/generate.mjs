#!/usr/bin/env node
// Fixture generator for the workflow converter's golden tests.
//
// For every workflow saved on a ComfyUI server it records what the real ComfyUI frontend sends when
// that workflow is queued, so the Kotlin converter can be compared against it:
//
//   fixtures/local/workflows/<name>.json      the saved workflow file, byte for byte
//   fixtures/local/prompts/<name>.json        the frontend's graphToPrompt() output for that file
//   fixtures/local/history/<prompt id>.json   {graph, prompt} pairs the desktop really queued
//   fixtures/local/object_info.json           node definitions for every class those files use
//   fixtures/local/manifest.json              server and frontend versions, file list
//
// It also runs the hand-written workflows in synthetic.mjs through the same frontend and stores them
// under fixtures/synthetic. Those contain nothing private and are committed; fixtures/local is not.
//
// It only reads from the server (GET requests, plus loading the web UI in a throwaway headless
// browser profile). Nothing is queued, saved or uploaded.
//
// No npm dependencies: it drives an installed Chrome or Edge over the DevTools protocol using the
// WebSocket client built into Node 22+.
//
// Usage: node tools/fixtures/generate.mjs [--server http://127.0.0.1:8188] [--out fixtures/local]
//                                         [--synthetic fixtures/synthetic] [--history 400]
//                                         [--browser <path to chrome or msedge>]

import { spawn } from 'node:child_process'
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { setTimeout as sleep } from 'node:timers/promises'
import { fileURLToPath } from 'node:url'

import { syntheticWorkflows } from './synthetic.mjs'

const repoRoot = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..')

function parseArgs(argv) {
  const args = {
    server: process.env.COMFY_URL ?? 'http://127.0.0.1:8188',
    out: join(repoRoot, 'fixtures', 'local'),
    synthetic: join(repoRoot, 'fixtures', 'synthetic'),
    history: 400,
    browser: process.env.CHROME_PATH ?? null,
  }
  for (let i = 0; i < argv.length; i++) {
    const key = argv[i].replace(/^--/, '')
    if (!(key in args)) throw new Error(`Unknown option ${argv[i]}`)
    const value = argv[++i]
    args[key] = key === 'history' ? Number(value) : value
  }
  args.server = args.server.replace(/\/+$/, '')
  return args
}

function findBrowser(explicit) {
  const candidates = [
    explicit,
    'C:/Program Files/Google/Chrome/Application/chrome.exe',
    'C:/Program Files (x86)/Google/Chrome/Application/chrome.exe',
    'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
    'C:/Program Files/Microsoft/Edge/Application/msedge.exe',
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    '/usr/bin/google-chrome',
    '/usr/bin/chromium',
    '/usr/bin/chromium-browser',
  ].filter(Boolean)
  const found = candidates.find((path) => existsSync(path))
  if (!found) throw new Error('No Chrome or Edge found. Pass --browser <path>.')
  return found
}

/** Minimal DevTools protocol client over one browser-level WebSocket. */
class Cdp {
  #socket
  #nextId = 1
  #pending = new Map()

  static async connect(url) {
    const cdp = new Cdp()
    cdp.#socket = new WebSocket(url)
    await new Promise((ok, fail) => {
      cdp.#socket.addEventListener('open', ok, { once: true })
      cdp.#socket.addEventListener('error', () => fail(new Error(`Cannot connect to ${url}`)), { once: true })
    })
    cdp.#socket.addEventListener('message', (event) => {
      const message = JSON.parse(event.data)
      const waiter = cdp.#pending.get(message.id)
      if (!waiter) return // an event, not a reply
      cdp.#pending.delete(message.id)
      if (message.error) waiter.fail(new Error(`${waiter.method}: ${message.error.message}`))
      else waiter.ok(message.result)
    })
    return cdp
  }

  send(method, params = {}, sessionId) {
    const id = this.#nextId++
    return new Promise((ok, fail) => {
      this.#pending.set(id, { ok, fail, method })
      this.#socket.send(JSON.stringify({ id, method, params, sessionId }))
    })
  }

  close() {
    this.#socket.close()
  }
}

async function launchBrowser(executable) {
  const profile = mkdtempSync(join(tmpdir(), 'comfy-fixtures-'))
  const child = spawn(
    executable,
    [
      '--headless=new',
      '--remote-debugging-port=0',
      `--user-data-dir=${profile}`,
      '--no-first-run',
      '--no-default-browser-check',
      '--disable-extensions',
      '--disable-background-networking',
      '--window-size=1600,1000',
      'about:blank',
    ],
    { stdio: 'ignore' },
  )
  const portFile = join(profile, 'DevToolsActivePort')
  for (let i = 0; i < 100 && !existsSync(portFile); i++) await sleep(100)
  if (!existsSync(portFile)) {
    child.kill()
    throw new Error('The browser did not open a DevTools port.')
  }
  const [port, path] = readFileSync(portFile, 'utf8').trim().split('\n')
  const cdp = await Cdp.connect(`ws://127.0.0.1:${port}${path}`)
  return {
    cdp,
    async close() {
      try {
        await cdp.send('Browser.close')
      } catch {}
      cdp.close()
      child.kill()
      for (let i = 0; i < 20; i++) {
        try {
          rmSync(profile, { recursive: true, force: true })
          return
        } catch {
          await sleep(250) // the browser may still be releasing files
        }
      }
    },
  }
}

async function openPage(cdp, url) {
  const { targetId } = await cdp.send('Target.createTarget', { url })
  const { sessionId } = await cdp.send('Target.attachToTarget', { targetId, flatten: true })
  await cdp.send('Runtime.enable', {}, sessionId)
  return {
    /** Runs an async function body in the page and returns its JSON-serialisable result. */
    async run(body, arg) {
      const expression = `(async (arg) => { ${body} })(${JSON.stringify(arg ?? null)})`
      const { result, exceptionDetails } = await cdp.send(
        'Runtime.evaluate',
        { expression, awaitPromise: true, returnByValue: true },
        sessionId,
      )
      if (exceptionDetails) {
        const detail = exceptionDetails.exception?.description ?? exceptionDetails.text
        throw new Error(`Page script failed: ${detail}`)
      }
      return result.value
    },
  }
}

async function getJson(url) {
  const response = await fetch(url)
  if (!response.ok) throw new Error(`${response.status} for ${url}`)
  return response.json()
}

/** File-system safe name for a workflow path such as "folder/My flow.json". */
const fixtureName = (path) => path.replace(/\.json$/i, '').replace(/[\\/:*?"<>|]/g, '__')

function writeJson(file, value) {
  mkdirSync(dirname(file), { recursive: true })
  writeFileSync(file, JSON.stringify(value, null, 1) + '\n')
}

/** Empties a fixture folder, but only one this tool wrote, so a mistyped --out cannot wipe other files. */
function clearOwnDirectory(dir) {
  if (existsSync(dir)) {
    const entries = readdirSync(dir)
    if (entries.length && !entries.includes('manifest.json')) {
      throw new Error(`${dir} is not empty and has no manifest.json from this tool; refusing to clear it.`)
    }
    rmSync(dir, { recursive: true, force: true })
  }
  mkdirSync(dir, { recursive: true })
}

/**
 * Reduces a node definition to what the converter reads, without the lists of installed models and
 * input files that the combos of a real server contain. This makes the synthetic fixtures safe to commit.
 */
function scrubDefinition(definition) {
  const withoutChoices = ({ options, default: _default, ...rest } = {}) => rest
  const scrubSpec = (spec) => {
    if (!Array.isArray(spec)) return spec
    const [type, options] = spec
    if (Array.isArray(type)) return [[], withoutChoices(options)]
    if (type === 'COMBO') return [type, withoutChoices(options)]
    return options === undefined ? [type] : [type, options]
  }
  const input = {}
  for (const section of ['required', 'optional']) {
    const specs = definition.input?.[section]
    if (specs) input[section] = Object.fromEntries(Object.entries(specs).map(([name, spec]) => [name, scrubSpec(spec)]))
  }
  return {
    name: definition.name,
    display_name: definition.display_name,
    input,
    input_order: definition.input_order,
    output_node: definition.output_node,
  }
}

/**
 * Node definitions for the given types. Subgraph instances use a UUID as their type and
 * frontend-only nodes have no definition; both simply come back empty.
 */
async function fetchDefinitions(server, types) {
  const definitions = {}
  for (const type of [...types].sort()) {
    const response = await fetch(`${server}/object_info/${encodeURIComponent(type)}`)
    const body = response.ok ? await response.json() : {}
    if (body[type]) definitions[type] = body[type]
  }
  return definitions
}

/** Every node `type` in a graph, including the interiors of its subgraph definitions. */
function nodeTypes(graph, into = new Set()) {
  for (const node of graph?.nodes ?? []) into.add(node.type)
  for (const subgraph of graph?.definitions?.subgraphs ?? []) nodeTypes(subgraph, into)
  return into
}

async function waitForFrontend(page) {
  const started = Date.now()
  while (Date.now() - started < 120_000) {
    const ready = await page
      .run(
        // Node classes are registered some time after the app itself is up. A workflow loaded before
        // that turns every node into a "missing node" placeholder, so wait for a class that always exists.
        `const app = window.app ?? window.comfyAPI?.app?.app
         return !!(app && app.vueAppReady && app.canvas && app.rootGraph && typeof app.graphToPrompt === 'function'
           && window.LiteGraph?.registered_node_types?.KSampler)`,
      )
      .catch(() => false)
    if (ready) return
    await sleep(500)
  }
  throw new Error('The ComfyUI frontend did not finish loading within two minutes.')
}

// The page gets the exact text that was written to disk, not a second download: a workflow that the
// desktop saves again in between (a seed that advances after every run) would not match its prompt.
const CONVERT_IN_PAGE = `
  const app = window.app ?? window.comfyAPI?.app?.app
  await app.loadGraphData(JSON.parse(arg.text), true, false, null)
  // Let extensions that finish their setup on a later tick settle before reading values.
  await new Promise((done) => setTimeout(done, arg.settleMs))
  const { output } = await app.graphToPrompt()
  const broken = Object.entries(output).filter(([, node]) => typeof node.class_type !== 'string')
  if (broken.length) throw new Error('nodes without a class (not registered yet?): ' + broken.map(([id]) => id).join(', '))
  return JSON.stringify(output)
`

// For a hand-written workflow the saved form matters too: the frontend fills in everything a real
// save contains (all inputs, named widget values, node pack properties), and that is what gets stored.
const SYNTHETIC_IN_PAGE = `
  const app = window.app ?? window.comfyAPI?.app?.app
  await app.loadGraphData(arg.graph, true, false, null)
  await new Promise((done) => setTimeout(done, arg.settleMs))
  const saved = app.rootGraph.serialize()
  const { output } = await app.graphToPrompt()
  const broken = Object.entries(output).filter(([, node]) => typeof node.class_type !== 'string')
  if (broken.length) throw new Error('nodes without a class: ' + broken.map(([id]) => id).join(', '))
  return JSON.stringify({ saved, output })
`

async function main() {
  const args = parseArgs(process.argv.slice(2))
  const out = resolve(args.out)
  const synthetic = resolve(args.synthetic)
  clearOwnDirectory(out)
  clearOwnDirectory(synthetic)

  const stats = await getJson(`${args.server}/system_stats`)
  const frontendVersion =
    stats.system.comfy_package_versions?.find((p) => p.name === 'comfyui-frontend-package')?.installed ??
    stats.system.required_frontend_version
  console.log(`ComfyUI ${stats.system.comfyui_version}, frontend ${frontendVersion}`)

  const listing = await getJson(
    `${args.server}/userdata?dir=workflows&recurse=true&split=false&full_info=true`,
  )
  const workflows = listing
    .filter((entry) => entry.path.toLowerCase().endsWith('.json'))
    .sort((a, b) => a.path.localeCompare(b.path))

  const classes = new Set()
  for (const workflow of workflows) {
    const url = `${args.server}/userdata/${encodeURIComponent('workflows/' + workflow.path)}`
    const text = await (await fetch(url)).text()
    workflow.name = fixtureName(workflow.path)
    workflow.text = text
    mkdirSync(join(out, 'workflows'), { recursive: true })
    writeFileSync(join(out, 'workflows', workflow.name + '.json'), text)
    nodeTypes(JSON.parse(text), classes)
  }

  const browser = await launchBrowser(findBrowser(args.browser))
  const failures = []
  const syntheticClasses = new Set()
  try {
    const page = await openPage(browser.cdp, args.server + '/')
    await waitForFrontend(page)
    await sleep(2000)
    for (const workflow of workflows) {
      try {
        const output = await page.run(CONVERT_IN_PAGE, { text: workflow.text, settleMs: 750 })
        writeJson(join(out, 'prompts', workflow.name + '.json'), JSON.parse(output))
        console.log(`  prompt   ${workflow.path}`)
      } catch (error) {
        failures.push(workflow.path)
        console.error(`  FAILED   ${workflow.path}: ${error.message}`)
      }
    }
    for (const { name, graph } of syntheticWorkflows) {
      try {
        const { saved, output } = JSON.parse(await page.run(SYNTHETIC_IN_PAGE, { graph, settleMs: 750 }))
        writeJson(join(synthetic, 'workflows', name + '.json'), saved)
        writeJson(join(synthetic, 'prompts', name + '.json'), output)
        nodeTypes(saved, syntheticClasses)
        console.log(`  synthetic ${name}`)
      } catch (error) {
        failures.push('synthetic/' + name)
        console.error(`  FAILED   synthetic/${name}: ${error.message}`)
      }
    }
  } finally {
    await browser.close()
  }

  // Pairs that the desktop really queued: the prompt that ran and the graph it was built from.
  const history = args.history > 0 ? await getJson(`${args.server}/history?max_items=${args.history}`) : {}
  const seen = new Set()
  let historyCount = 0
  for (const [promptId, entry] of Object.entries(history)) {
    const [, , prompt, extra] = entry.prompt ?? []
    const graph = extra?.extra_pnginfo?.workflow
    if (!prompt || !graph?.nodes) continue
    // Runs that differ only in widget values (a new seed, say) exercise the same code paths.
    const shape = JSON.stringify([
      graph.id,
      Object.entries(prompt).map(([id, node]) => [id, node.class_type, Object.keys(node.inputs)]),
      graph.nodes.map((node) => [node.id, node.mode]),
    ])
    if (seen.has(shape)) continue
    seen.add(shape)
    nodeTypes(graph, classes)
    writeJson(join(out, 'history', promptId + '.json'), { graph, prompt })
    historyCount++
  }
  console.log(`  history  ${historyCount} distinct pairs from ${Object.keys(history).length} entries`)

  // Node definitions for exactly the classes in use.
  const objectInfo = await fetchDefinitions(args.server, classes)
  writeJson(join(out, 'object_info.json'), objectInfo)
  const syntheticInfo = await fetchDefinitions(args.server, syntheticClasses)
  writeJson(
    join(synthetic, 'object_info.json'),
    Object.fromEntries(Object.entries(syntheticInfo).map(([type, definition]) => [type, scrubDefinition(definition)])),
  )
  writeJson(join(synthetic, 'manifest.json'), {
    comfyuiVersion: stats.system.comfyui_version,
    frontendVersion,
    workflows: syntheticWorkflows.map(({ name }) => name),
  })
  console.log(`  classes  ${Object.keys(objectInfo).length} definitions (${classes.size} node types seen)`)

  writeJson(join(out, 'manifest.json'), {
    comfyuiVersion: stats.system.comfyui_version,
    frontendVersion,
    workflows: workflows.map(({ path, name, modified }) => ({ path, name, modified })),
    failed: failures,
    historyPairs: historyCount,
  })
  if (failures.length) process.exitCode = 1
}

main().catch((error) => {
  console.error(error.message)
  process.exit(1)
})
