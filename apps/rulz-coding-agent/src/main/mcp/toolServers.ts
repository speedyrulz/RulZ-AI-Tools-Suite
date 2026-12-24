// Tool servers (MCP) set up in RulZ LLM Suite, such as REA. They start the first time the agent
// looks for a tool, and their tools are offered to the model only once it loads them (REA alone
// has over 200, far more than fit in the model's context). Adapted from RulZ LLM Suite's McpManager.
import { existsSync, promises as fs } from 'node:fs'
import { homedir } from 'node:os'
import { join } from 'node:path'
import type { Client } from '@modelcontextprotocol/sdk/client/index.js'
import type { ToolServerStatus } from '@shared/types'
import { contentToText, qualifyToolNames, readToolConfig, searchTools, type ToolServerConfig } from './config'

/** Tool calls that take longer than this are given up (REA's decompiler can take a while). */
const CALL_TIMEOUT_MS = 5 * 60_000
const MAX_LOG = 100
/** The most pages of tools read from one server. */
const MAX_TOOL_PAGES = 200

/** The protocol's library is only needed once a server starts, so it is loaded then (a chunk of its own), not at every start of the app. */
type Sdk = typeof import('./sdk')
let sdk: Sdk | undefined
const loadSdk = async (): Promise<Sdk> => (sdk ??= await import('./sdk'))

export interface ToolInfo {
  /** Name the model calls, e.g. "rea__open_binary". */
  qualifiedName: string
  server: string
  name: string
  description?: string
  inputSchema: unknown
  /** The server says the tool may change things or run programs (asked about every time). */
  destructive: boolean
}

interface Connection {
  status: ToolServerStatus
  tools: ToolInfo[]
  instructions?: string
  client?: Client
  starting?: Promise<void>
  /** Set by dispose(): a connection that finishes after that is closed at once, not kept. */
  disposed?: boolean
  /** Calls waiting for an answer. */
  calls: number
  /** The web server ended this session: closed once its last call is answered (closing cuts off the others). */
  retired?: Client
}

const SHUT_DOWN = 'The tool server was shut down while it was starting.'

/** Folders where npx-style launchers live but that an app started from Explorer may lack on its PATH. */
function launcherDirs(): string[] {
  const home = homedir()
  return [
    'C:\\Program Files\\nodejs',
    join(process.env.APPDATA ?? join(home, 'AppData', 'Roaming'), 'npm'),
    join(home, '.local', 'bin'),
    join(home, '.cargo', 'bin')
  ].filter((d) => existsSync(d))
}

/**
 * A web tool server no longer knows this session (it was restarted, or the session ran out). The protocol's answer is
 * 404; many servers say 400 and name the session. Either way the request was refused, so nothing ran.
 */
const sessionGone = (e: unknown): boolean => !!sdk && e instanceof sdk.StreamableHTTPError && (e.code === 404 || (e.code === 400 && /session/i.test(e.message)))

export class ToolServers {
  private connections = new Map<string, Connection>()
  private configError: string | null = null

  constructor(
    readonly configPath: string,
    private readonly onChange: () => void = () => undefined
  ) {}

  /** Names of the servers set up (and not switched off) in mcp.json; read fresh each time. */
  async configured(): Promise<string[]> {
    const read = await readToolConfig(this.configPath, (p) => fs.readFile(p, 'utf8'))
    this.configError = read.error
    return Object.entries(read.servers)
      .filter(([, c]) => !c.disabled)
      .map(([name]) => name)
  }

  status(): { configPath: string; error: string | null; servers: ToolServerStatus[] } {
    return { configPath: this.configPath, error: this.configError, servers: [...this.connections.values()].map((c) => ({ ...c.status, log: c.status.log.slice() })) }
  }

  /** Starts every configured server that isn't running yet (or just the one named `only`), and waits for them. */
  async start(only?: string): Promise<void> {
    const read = await readToolConfig(this.configPath, (p) => fs.readFile(p, 'utf8'))
    this.configError = read.error
    const waits: Promise<void>[] = []
    for (const [name, cfg] of Object.entries(read.servers)) {
      if (cfg.disabled || (only !== undefined && name !== only)) continue
      const conn = this.connections.get(name)
      if (conn?.status.state === 'connected') continue
      if (conn?.starting) {
        waits.push(conn.starting)
        continue
      }
      waits.push(this.connect(name, cfg, Object.keys(read.servers)))
    }
    await Promise.all(waits)
  }

  private connect(name: string, cfg: ToolServerConfig, allServers: string[]): Promise<void> {
    const status: ToolServerStatus = { name, state: 'starting', tools: 0, log: [] }
    const conn: Connection = { status, tools: [], calls: 0 }
    this.connections.set(name, conn)
    this.onChange()
    const log = (line: string): void => {
      status.log.push(line)
      if (status.log.length > MAX_LOG) status.log.splice(0, status.log.length - MAX_LOG)
    }
    conn.starting = (async () => {
      try {
        const { Client, getDefaultEnvironment, StdioClientTransport, StreamableHTTPClientTransport } = await loadSdk()
        // dispose() ran meanwhile: no server is started any more.
        if (conn.disposed) throw new Error(SHUT_DOWN)
        const client = new Client({ name: 'RulZ Coding Agent', version: '1.0.0' })
        if (cfg.url) {
          await client.connect(new StreamableHTTPClientTransport(new URL(cfg.url), { requestInit: cfg.headers ? { headers: cfg.headers } : undefined }))
        } else {
          const base = getDefaultEnvironment()
          const pathKey = Object.keys(base).find((k) => k.toLowerCase() === 'path') ?? 'PATH'
          const env = { ...base, [pathKey]: [...launcherDirs(), base[pathKey] ?? ''].join(';'), ...cfg.env }
          const transport = new StdioClientTransport({ command: cfg.command!, args: cfg.args ?? [], env, cwd: cfg.cwd, stderr: 'pipe' })
          transport.stderr?.on('data', (d: Buffer) => {
            for (const line of d.toString().split(/\r?\n/)) if (line.trim()) log(line)
          })
          await client.connect(transport)
        }
        if (conn.disposed) {
          // dispose() ran while this was still connecting, so it found no client to close: this one (and a stdio
          // server's process) would otherwise live on after the app is gone.
          await client.close().catch(() => undefined)
          status.state = 'error'
          status.error = SHUT_DOWN
          return
        }
        conn.client = client
        client.onclose = () => {
          if (this.connections.get(name) !== conn || status.state !== 'connected') return
          status.state = 'error'
          status.error = 'The tool server closed the connection.'
          conn.client = undefined
          this.onChange()
        }
        const tools: ToolInfo[] = []
        const names = new Set<string>()
        const cursors = new Set<string>()
        let cursor: string | undefined
        do {
          const page = await client.listTools(cursor ? { cursor } : undefined)
          for (const t of page.tools) {
            // A page sent twice: a tool counts once.
            if (names.has(t.name)) continue
            names.add(t.name)
            tools.push({
              qualifiedName: '',
              server: name,
              name: t.name,
              description: t.description,
              inputSchema: t.inputSchema ?? { type: 'object', properties: {} },
              destructive: t.annotations?.destructiveHint === true
            })
          }
          cursor = page.nextCursor
          // A faulty server that keeps repeating its pages would otherwise be asked for ever.
          if (cursor && (cursors.has(cursor) || cursors.size >= MAX_TOOL_PAGES - 1)) {
            log(`[warning] The server's list of tools did not end; only the first ${tools.length} tools are used.`)
            break
          }
          if (cursor) cursors.add(cursor)
        } while (cursor && !conn.disposed)
        const qualified = qualifyToolNames(name, tools.map((t) => t.name), allServers)
        tools.forEach((t, i) => (t.qualifiedName = qualified[i]))
        conn.tools = tools
        conn.instructions = client.getInstructions()
        status.tools = tools.length
        status.state = 'connected'
        status.error = undefined
      } catch (e) {
        status.state = 'error'
        status.error = (e as Error).message
        log(`[error] ${(e as Error).message}`)
        await conn.client?.close().catch(() => undefined)
        conn.client = undefined
      } finally {
        conn.starting = undefined
        this.onChange()
      }
    })()
    return conn.starting
  }

  /** Every tool of every connected server. */
  tools(): ToolInfo[] {
    return [...this.connections.values()].filter((c) => c.status.state === 'connected').flatMap((c) => c.tools)
  }

  /** A tool by its full name ("rea__open_binary") or, when only one server has it, its own name. */
  find(name: string): ToolInfo | undefined {
    const all = this.tools()
    // Two servers' tools can still share a name (a server added since the other connected): never guess which one is meant.
    const exact = all.filter((t) => t.qualifiedName === name)
    if (exact.length) return exact.length === 1 ? exact[0] : undefined
    const bare = all.filter((t) => t.name === name)
    return bare.length === 1 ? bare[0] : undefined
  }

  search(query: string, limit = 10): ToolInfo[] {
    return searchTools(this.tools(), query, limit)
  }

  /** Each connected server's own advice to the model, if it gives any. */
  instructions(): { server: string; text: string }[] {
    return [...this.connections.values()]
      .filter((c) => c.status.state === 'connected' && c.instructions?.trim())
      .map((c) => ({ server: c.status.name, text: c.instructions!.trim() }))
  }

  /** `again`: one new session may be started when the server no longer knows the old one, and the call sent once more. */
  async call(tool: ToolInfo, args: Record<string, unknown>, signal?: AbortSignal, again = true): Promise<{ text: string; isError: boolean }> {
    const conn = this.connections.get(tool.server)
    const client = conn?.client
    if (!conn || !client) return { text: `The tool server "${tool.server}" is not running.`, isError: true }
    conn.calls++
    try {
      const res = await client.callTool({ name: tool.name, arguments: args }, undefined, { timeout: CALL_TIMEOUT_MS, resetTimeoutOnProgress: true, signal })
      let text = contentToText(res.content)
      if (!text && res.structuredContent) text = JSON.stringify(res.structuredContent)
      return { text: text || '(no output)', isError: !!res.isError }
    } catch (e) {
      if (signal?.aborted) throw e
      if (sessionGone(e)) {
        // Not "connected" any more, so the next start() (or the one here) makes a new session.
        if (conn.client === client) {
          conn.client = undefined
          conn.status.state = 'error'
          conn.status.error = 'The tool server ended the connection (it was probably restarted).'
          conn.retired = client
          this.onChange()
        }
        if (again) {
          await this.reconnect(tool.server, signal)
          // The restarted server may have changed: a tool that is gone, or now marked as one that changes things (the owner was not asked about that), is not run.
          const now = this.connections.get(tool.server)
          const same = now?.tools.find((t) => t.name === tool.name)
          if (now?.client && (!same || (same.destructive && !tool.destructive))) return { text: `The tool server "${tool.server}" was restarted and its tools changed. Look for the tool again with find_tools.`, isError: true }
          if (now?.client) return this.call(tool, args, signal, false)
        }
      }
      return { text: `The tool failed: ${(e as Error).message}`, isError: true }
    } finally {
      if (--conn.calls === 0 && conn.retired) {
        void conn.retired.close().catch(() => undefined)
        conn.retired = undefined
      }
    }
  }

  /** Starts one server again; Stop ends the wait at once (it keeps starting, for next time). */
  private async reconnect(server: string, signal?: AbortSignal): Promise<void> {
    let onAbort = (): void => undefined
    const stopped = new Promise<never>((_, reject) => {
      onAbort = () => reject(new Error('Stopped.'))
      signal?.addEventListener('abort', onAbort, { once: true })
    })
    try {
      await Promise.race([this.start(server), stopped])
    } finally {
      signal?.removeEventListener('abort', onAbort)
    }
  }

  async dispose(): Promise<void> {
    const all = [...this.connections.values()]
    this.connections.clear()
    for (const c of all) c.disposed = true
    await Promise.all(all.map((c) => c.client?.close().catch(() => undefined)))
  }
}
