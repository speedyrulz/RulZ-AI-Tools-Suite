import { realpathSync } from 'node:fs'
import { readFile } from 'node:fs/promises'
import http from 'node:http'
import https from 'node:https'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { parseArgs } from 'node:util'
import { createInterface } from 'node:readline/promises'

const common = {
  help: { type: 'boolean', short: 'h' }, json: { type: 'boolean' },
  host: { type: 'string' }, port: { type: 'string' }, 'api-key': { type: 'string' }
}
const options = {
  list: {}, status: {},
  load: { mode: { type: 'string' }, ctx: { type: 'string' }, 'gpu-layers': { type: 'string' }, timeout: { type: 'string' } },
  unload: { all: { type: 'boolean' } },
  chat: { system: { type: 'string' }, mode: { type: 'string' }, 'max-tokens': { type: 'string' }, temperature: { type: 'string' }, 'show-thinking': { type: 'boolean' } }
}
const usage = {
  list: 'list', status: 'status',
  load: 'load <model> [--mode chat|coding|re] [--ctx N] [--gpu-layers N] [--timeout SECONDS]',
  unload: 'unload <model> | --all',
  chat: 'chat <model> [--system TEXT] [--mode coding|re] [--max-tokens N] [--temperature X] [--show-thinking]'
}
const generalUsage = 'Usage: rulz-llm <list|status|load|unload|chat> [options]'

class CliError extends Error {
  constructor(message, exitCode) {
    super(message)
    this.exitCode = exitCode
  }
}
const usageError = message => new CliError(message, 1)

export function parseArguments(args) {
  const valueFlags = new Set(['--host', '--port', '--api-key', '--mode', '--system', '--ctx', '--gpu-layers', '--timeout', '--max-tokens', '--temperature'])
  let index = -1
  for (let i = 0; i < args.length; i++) {
    if (valueFlags.has(args[i])) {
      i++
      continue
    }
    if (!args[i].startsWith('-')) {
      index = i
      break
    }
  }
  const command = index < 0 ? undefined : args[index]
  if (command === 'help') return { help: true }
  if (!command && (args.includes('--help') || args.includes('-h'))) return { help: true }
  if (!options[command]) throw usageError(command ? `Unknown command: ${command}` : `A command is required.\n${generalUsage}`)
  let parsed
  try {
    parsed = parseArgs({ args: [...args.slice(0, index), ...args.slice(index + 1)], options: { ...common, ...options[command] }, allowPositionals: true, strict: true })
  } catch (e) {
    throw usageError(e.message)
  }
  const { values, positionals } = parsed
  if (values.help) return { command, values, help: true }
  const needModel = ['load', 'chat', 'unload'].includes(command)
  if (positionals.length > (needModel ? 1 : 0) || (needModel && !positionals.length && !(command === 'unload' && values.all)) || (command === 'unload' && values.all && positionals.length)) {
    throw usageError(`Usage: rulz-llm ${usage[command]}`)
  }
  if (values.mode && !(command === 'load' ? ['chat', 'coding', 're'] : ['coding', 're']).includes(values.mode)) throw usageError('Invalid mode.')
  if (command === 'load' && values.mode && values.mode !== 'chat' && (values.ctx !== undefined || values['gpu-layers'] !== undefined)) {
    throw usageError('--ctx and --gpu-layers apply to chat/default settings; omit --mode coding|re when setting them.')
  }
  const integer = (name, min, max) => {
    if (values[name] === undefined) return
    const s = values[name]
    const n = Number(s)
    if (!/^\d+$/.test(s) || !Number.isSafeInteger(n) || n < min || n > max) throw usageError(`Invalid --${name}.`)
    values[name] = n
  }
  integer('port', 1, 65535)
  integer('ctx', 512, 4194304)
  integer('gpu-layers', 0, 1000)
  integer('max-tokens', 1, 2147483647)
  integer('timeout', 1, 2147483)
  if (values.temperature !== undefined) {
    const n = Number(values.temperature)
    if (!values.temperature.trim() || !Number.isFinite(n) || n < 0) throw usageError('Invalid --temperature.')
    values.temperature = n
  }
  if (command === 'chat' && values.json) throw usageError('--json is not available for chat.')
  return { command, model: positionals[0], values }
}

export async function readSettings(env = process.env) {
  if (!env.APPDATA) return {}
  try {
    const data = JSON.parse(await readFile(join(env.APPDATA, 'RulZ LLM Suite', 'settings.json'), 'utf8'))
    return data?.apiServer ?? {}
  } catch (e) {
    if (e.code === 'ENOENT') return {}
    throw new CliError('Could not read API server settings.', 1)
  }
}

export function connectionSettings(values, settings, env = process.env) {
  const port = values.port ?? settings.port ?? 1234
  const host = values.host ?? '127.0.0.1'
  if (!Number.isInteger(port) || port < 1 || port > 65535 || typeof host !== 'string' || !host || /[\s/@?#\\]/.test(host)) throw usageError('Invalid host or port.')
  let url
  try {
    url = new URL(`http://${host.includes(':') && !host.startsWith('[') ? `[${host}]` : host}:${port}`)
  } catch {
    throw usageError('Invalid host or port.')
  }
  if ((url.port || '80') !== String(port) || url.pathname !== '/') throw usageError('Invalid host or port.')
  const loopback = ['127.0.0.1', 'localhost', '[::1]'].includes(url.hostname.toLowerCase())
  const explicitKey = values['api-key'] ?? env.RULZ_LLM_API_KEY
  if (!loopback && !explicitKey) throw usageError('A non-loopback host requires --api-key or RULZ_LLM_API_KEY.')
  return { host, port, base: url.origin, apiKey: explicitKey || (loopback ? settings.apiKey : '') || '' }
}

export function buildRequest(connection, path, body, mode, signal) {
  const headers = {}
  if (connection.apiKey) headers.Authorization = `Bearer ${connection.apiKey}`
  if (body !== undefined) headers['Content-Type'] = 'application/json'
  if (mode && mode !== 'chat') headers['X-RulZ-Mode'] = mode
  return { url: connection.base + path, init: { method: body === undefined ? 'GET' : 'POST', headers, ...(body === undefined ? {} : { body: JSON.stringify(body) }), signal } }
}

export function formatModels(models) {
  if (!models.length) return 'No models.'
  return models.map(m => [m.id, m.name && m.name !== m.id ? m.name : null, m.state ?? (typeof m.loaded === 'boolean' ? (m.loaded ? 'loaded' : 'not-loaded') : 'state unknown'), m.size !== undefined ? `size: ${m.size}` : null].filter(Boolean).join('\t')).join('\n')
}

async function request(connection, path, body, mode, signal) {
  const { url, init } = buildRequest(connection, path, body, mode, signal)
  const response = await new Promise((resolve, reject) => {
    let received = false
    const transport = url.startsWith('https:') ? https : http
    const req = transport.request(url, { method: init.method, headers: init.headers, signal }, res => {
      received = true
      resolve(res)
    })
    req.on('error', e => {
      if (signal?.aborted) reject(new CliError('Request aborted or timed out.', 3))
      else if (!received && ['ECONNREFUSED', 'ECONNRESET'].includes(e.code)) {
        reject(new CliError(`RulZ LLM Suite's API server is not running on ${connection.host}:${connection.port}. Start LLM Suite and turn on the API server in the Developer tab.`, 2))
      } else if (!received && ['ETIMEDOUT', 'EHOSTUNREACH', 'ENETUNREACH', 'ENOTFOUND', 'EAI_AGAIN'].includes(e.code)) {
        reject(new CliError(`Could not reach ${connection.host}:${connection.port} (${e.code}). Check the host name, and that the computer is on and RulZ LLM Suite's API server is turned on there.`, 2))
      } else reject(new CliError(e.message || e.code || 'The connection failed.', 3)) // With several addresses the message is empty.
    })
    req.end(init.body)
  })
  if (response.statusCode < 200 || response.statusCode >= 300) {
    let error
    try { error = JSON.parse(await readResponse(response)).error } catch {}
    throw new CliError(`${error?.message ?? `HTTP ${response.statusCode}`}${error?.code || error?.type ? ` (${error.code ?? error.type})` : ''}`, 3)
  }
  return response
}

async function readResponse(response) {
  const chunks = []
  for await (const chunk of response) chunks.push(chunk)
  return Buffer.concat(chunks).toString('utf8')
}
const modelPath = model => `/v1/models/${encodeURIComponent(model)}`
function pause(signal) {
  return new Promise((resolve, reject) => {
    if (signal.aborted) return reject(new CliError('Timed out waiting for the model.', 3))
    const abort = () => {
      clearTimeout(timer)
      reject(new CliError('Timed out waiting for the model.', 3))
    }
    const timer = setTimeout(() => {
      signal.removeEventListener('abort', abort)
      resolve()
    }, 250)
    signal.addEventListener('abort', abort, { once: true })
  })
}
async function jsonRequest(c, path, body, mode, signal) {
  const response = await request(c, path, body, mode, signal)
  const text = await readResponse(response)
  try { return JSON.parse(text) } catch { throw new CliError('Invalid JSON response from API server.', 3) }
}
async function models(c, signal) {
  const result = await jsonRequest(c, '/v1/models', undefined, undefined, signal)
  if (!Array.isArray(result.data)) throw new CliError('Invalid model list from API server.', 3)
  return result.data
}
function output(value, json, text) {
  process.stdout.write(json ? `${JSON.stringify(value)}\n` : `${text}\n`)
}

async function waitForReload(c, path, previous, mode, signal) {
  // "not-loaded" is normal for a moment between the old instance and the new one. For good, the new one failed: a few
  // seconds after it was seen loading, or a minute when it was not (the old one may still be closing).
  let loading = false
  let gone = 0
  while (true) {
    await pause(signal)
    const state = await jsonRequest(c, `${path}/modes`, undefined, undefined, signal)
    if (state.state === 'ready' && state.instance && state.instance !== previous && (!mode || state.modes?.[mode]?.matches === true)) return
    if (state.state === 'loading' && state.instance !== previous) loading = true
    gone = state.state === 'not-loaded' ? gone + 1 : 0
    if (gone >= (loading ? 12 : 240)) throw new CliError('The model could not be loaded with these settings. RulZ LLM Suite shows why.', 3)
  }
}

async function load(c, model, v) {
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), (v.timeout ?? 600) * 1000)
  const dots = v.json ? null : setInterval(() => process.stderr.write('.'), 1000)
  const signal = controller.signal
  const path = modelPath(model)
  let saved = false
  try {
    const config = {}
    if (v.ctx !== undefined) config.contextLength = v.ctx
    if (v['gpu-layers'] !== undefined) config.gpuLayers = v['gpu-layers']
    if (Object.keys(config).length) {
      const before = await jsonRequest(c, `${path}/modes`, undefined, undefined, signal)
      const after = await jsonRequest(c, `${path}/load-config`, { config, reload: true }, undefined, signal)
      saved = true
      if (!v.json) process.stderr.write('Load settings saved.\n')
      // The server keeps a loaded model whose settings already match (no restart, same instance), so only wait
      // for a new instance when the loaded settings differ from the saved ones.
      const unchanged = after.loaded_config !== undefined && JSON.stringify(after.loaded_config) === JSON.stringify(after.config)
      if (before.instance && !unchanged) await waitForReload(c, path, before.instance, undefined, signal)
    }
    if (v.mode && v.mode !== 'chat') {
      const before = await jsonRequest(c, `${path}/modes`, undefined, undefined, signal)
      const result = await jsonRequest(c, `${path}/reload`, { mode: v.mode }, undefined, signal)
      if (result.state === 'loading') await waitForReload(c, path, before.instance, v.mode, signal)
    }
    await jsonRequest(c, '/v1/chat/completions', { model, messages: [{ role: 'user', content: 'Hello' }], max_tokens: 1, stream: false }, v.mode, signal)
    output({ model, loaded: true, settings_saved: saved }, v.json, `${model} is ready.${saved ? ' Load settings saved.' : ''}`)
  } finally {
    clearTimeout(timer)
    if (dots) {
      clearInterval(dots)
      process.stderr.write('\n')
    }
  }
}

async function streamChat(c, model, messages, v, signal) {
  const body = { model, messages, stream: true }
  if (v['max-tokens'] !== undefined) body.max_tokens = v['max-tokens']
  if (v.temperature !== undefined) body.temperature = v.temperature
  const response = await request(c, '/v1/chat/completions', body, v.mode, signal)
  let buffer = '', answer = '', done = false
  const handle = event => {
    const lines = event.split('\n')
    const type = lines.filter(line => line.startsWith('event:')).map(line => line.slice(6).replace(/^ /, '')).at(-1)
    const data = lines.filter(line => line.startsWith('data:')).map(line => line.slice(5).replace(/^ /, '')).join('\n')
    if (data === '[DONE]') { done = true; return }
    if (!data && type !== 'error') return
    let chunk
    try { chunk = JSON.parse(data) } catch {
      if (type === 'error') throw new CliError(data || 'Streaming API error', 3)
      throw new CliError('Invalid streaming response from API server.', 3)
    }
    if (type === 'error' || chunk.error) {
      const error = chunk.error ?? chunk
      throw new CliError(`${error.message ?? 'Streaming API error'}${error.code || error.type ? ` (${error.code ?? error.type})` : ''}`, 3)
    }
    const delta = chunk.choices?.[0]?.delta
    if (typeof delta?.reasoning_content === 'string' && v['show-thinking']) process.stderr.write(`\x1b[2m${delta.reasoning_content}\x1b[0m`)
    if (typeof delta?.content === 'string') {
      answer += delta.content
      process.stdout.write(delta.content)
    }
  }
  const decoder = new TextDecoder()
  let pendingCR = false
  for await (const chunk of response) {
    let text = decoder.decode(chunk, { stream: true })
    if (pendingCR) { text = '\r' + text; pendingCR = false }
    if (text.endsWith('\r')) { text = text.slice(0, -1); pendingCR = true }
    buffer += text.replace(/\r\n|\r/g, '\n')
    let index
    while ((index = buffer.indexOf('\n\n')) !== -1) {
      handle(buffer.slice(0, index))
      buffer = buffer.slice(index + 2)
    }
  }
  buffer += (pendingCR ? '\n' : '') + decoder.decode().replace(/\r\n|\r/g, '\n')
  if (buffer.trim()) handle(buffer)
  if (!done) throw new CliError('Streaming response ended before [DONE].', 3)
  return answer
}

function safeMessage(error, key) {
  let message = error instanceof Error ? error.message : String(error)
  if (key?.length >= 8) message = message.split(key).join('[redacted]')
  return message
}
async function chat(c, model, v) {
  const messages = v.system !== undefined ? [{ role: 'system', content: v.system }] : []
  if (!process.stdin.isTTY) {
    const chunks = []
    for await (const chunk of process.stdin) chunks.push(chunk)
    const prompt = Buffer.concat(chunks).toString('utf8').replace(/^\uFEFF/, '')
    if (!prompt.trim()) throw usageError('A non-empty prompt is required.')
    messages.push({ role: 'user', content: prompt })
    try { await streamChat(c, model, messages, v) } finally { process.stdout.write('\n') }
    return
  }
  const rl = createInterface({ input: process.stdin, output: process.stderr })
  let closed = false
  let replyController
  rl.on('close', () => { closed = true; replyController?.abort() })
  rl.on('SIGINT', () => {
    if (replyController) replyController.abort()
    else rl.close()
  })
  try {
    while (!closed) {
      const line = await new Promise((resolve, reject) => {
        const onClose = () => resolve(null)
        rl.once('close', onClose)
        rl.question('> ').then(value => { rl.removeListener('close', onClose); resolve(value) }, error => {
          rl.removeListener('close', onClose)
          if (closed || error.code === 'ERR_USE_AFTER_CLOSE') resolve(null)
          else reject(error)
        })
      })
      if (line === null || line === '/exit') break
      if (line === '/clear') { messages.splice(v.system !== undefined ? 1 : 0); continue }
      if (!line.trim()) continue
      messages.push({ role: 'user', content: line })
      replyController = new AbortController()
      try {
        const answer = await streamChat(c, model, messages, v, replyController.signal)
        if (answer) messages.push({ role: 'assistant', content: answer })
        else messages.pop()
      } catch (e) {
        messages.pop()
        process.stderr.write(`${safeMessage(e, c.apiKey)}\n`)
      } finally {
        replyController = undefined
        process.stdout.write('\n')
      }
    }
  } finally { rl.close() }
}

export async function main(args = process.argv.slice(2)) {
  let apiKey = ''
  try {
    const parsed = parseArguments(args)
    if (parsed.help) {
      process.stdout.write(`${parsed.command ? `Usage: rulz-llm ${usage[parsed.command]}` : generalUsage}\nGlobal: --host HOST --port PORT --api-key KEY --json --help\n`)
      return 0
    }
    const { command, model, values: v } = parsed
    const c = connectionSettings(v, await readSettings())
    apiKey = c.apiKey
    if (command === 'list') {
      const data = await models(c)
      output(data, v.json, formatModels(data))
    }
    if (command === 'status') {
      const data = await models(c)
      const loaded = data.filter(m => m.state === 'loaded' || m.loaded === true)
      const unknown = data.some(m => m.state === undefined && typeof m.loaded !== 'boolean')
      output({ reachable: true, host: c.host, port: c.port, loaded_models: loaded, loaded_state_unknown: unknown }, v.json, `API server reachable at ${c.host}:${c.port}.\nLoaded models: ${loaded.map(m => m.id).join(', ') || (unknown ? 'unknown' : 'none')}${unknown && loaded.length ? ' (some states unknown)' : ''}`)
    }
    if (command === 'load') await load(c, model, v)
    if (command === 'unload') {
      const targets = v.all ? (await models(c)).filter(m => (m.state === 'loaded' || m.loaded === true) && !m.cloud && !m.rental).map(m => m.id) : [model]
      const results = []
      let failed = false
      for (const id of targets) {
        try { results.push(await jsonRequest(c, `${modelPath(id)}/unload`, {})) } catch (e) {
          if (!v.all) throw e
          failed = true
          process.stderr.write(`${id}: ${safeMessage(e, apiKey)}\n`)
        }
      }
      output(results, v.json, results.length ? results.map(r => `${r.id}: unloaded ${r.unloaded}`).join('\n') : 'No models unloaded.')
      if (failed) return 3
    }
    if (command === 'chat') await chat(c, model, v)
    return 0
  } catch (e) {
    process.stderr.write(`${safeMessage(e, apiKey)}\n`)
    return e.exitCode ?? 3
  }
}

if (process.argv[1] && realpathSync(process.argv[1]) === realpathSync(fileURLToPath(import.meta.url))) process.exitCode = await main()
