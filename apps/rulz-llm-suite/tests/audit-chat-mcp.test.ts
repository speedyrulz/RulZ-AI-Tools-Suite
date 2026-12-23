// Reconnect clicked twice on a server that is slow to exit: one process of it may be left, not two.
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { expect, it } from 'vitest'
import { McpManager } from '../src/main/mcp/manager'

// A small stdio MCP server that notes its pid. SLOW: it stays about a second after its input closed.
const SERVER = `
const fs = require('fs')
fs.appendFileSync(process.env.PIDS, process.pid + '\\n')
const send = (id, result) => process.stdout.write(JSON.stringify({ jsonrpc: '2.0', id, result }) + '\\n')
let buf = ''
process.stdin.on('data', (d) => {
  buf += d
  for (let i; (i = buf.indexOf('\\n')) >= 0; buf = buf.slice(i + 1)) {
    const m = JSON.parse(buf.slice(0, i))
    if (m.method === 'initialize') send(m.id, { protocolVersion: m.params.protocolVersion, capabilities: { tools: {} }, serverInfo: { name: 's', version: '1' } })
    else if (m.method === 'tools/list') send(m.id, { tools: [{ name: 't', inputSchema: { type: 'object' } }] })
  }
})
process.stdin.on('end', () => setTimeout(() => process.exit(0), 1000))
`

const alive = (pid: number): boolean => {
  try {
    process.kill(pid, 0)
    return true
  } catch {
    return false
  }
}

it('starts the servers of the config saved last when two saves overlap', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'rulz-mcp-audit-'))
  const file = join(dir, 'mcp.json')
  const pidFile = join(dir, 'pids')
  const script = join(dir, 'server.cjs')
  writeFileSync(script, SERVER)
  const config = (name: string): string => JSON.stringify({ mcpServers: { [name]: { command: process.execPath, args: [script], env: { PIDS: pidFile } } } })
  writeFileSync(file, config('a'))
  const mgr = new McpManager(file, () => undefined)
  try {
    await mgr.init()
    await Promise.all([mgr.saveConfig(config('b')), mgr.saveConfig(config('c'))])
    await new Promise((r) => setTimeout(r, 2500))
    expect(mgr.status().filter((s) => s.transport === 'stdio').map((s) => [s.name, s.state])).toEqual([['c', 'connected']])
    expect(readFileSync(pidFile, 'utf8').trim().split('\n').map(Number).filter(alive)).toHaveLength(1)
  } finally {
    await mgr.dispose()
    await new Promise((r) => setTimeout(r, 200))
    rmSync(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 })
  }
}, 30_000)

it('leaves one process after two quick reconnects', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'rulz-mcp-audit-'))
  const file = join(dir, 'mcp.json')
  const pidFile = join(dir, 'pids')
  const script = join(dir, 'server.cjs')
  writeFileSync(script, SERVER)
  writeFileSync(file, JSON.stringify({ mcpServers: { a: { command: process.execPath, args: [script], env: { PIDS: pidFile } } } }))
  const pids = (): number[] => readFileSync(pidFile, 'utf8').trim().split('\n').map(Number)
  const mgr = new McpManager(file, () => undefined)
  try {
    await mgr.init()
    expect(mgr.status().find((s) => s.name === 'a')?.state).toBe('connected')
    const first = mgr.restart('a')
    await new Promise((r) => setTimeout(r, 50))
    await Promise.all([first, mgr.restart('a')])
    await new Promise((r) => setTimeout(r, 2500))
    expect(mgr.status().find((s) => s.name === 'a')?.state).toBe('connected')
    expect(pids().filter(alive)).toHaveLength(1)
  } finally {
    await mgr.dispose()
    // Only the processes this test's own config started.
    for (const p of pids().filter(alive)) process.kill(p)
    await new Promise((r) => setTimeout(r, 200))
    rmSync(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 })
  }
}, 30_000)
