import { create } from 'zustand'
import {
  availableToolsOf,
  effectiveToolModeOf,
  chatRoomOf,
  tokensOfNames,
  toolBudgetOf,
  toolRequestOf,
  type ToolOptions
} from '@shared/toolSession'
import type { McpConfigState, McpServerStatus, McpToolInfo, ToolRequest } from '@shared/types'
import { invoke, on } from '../lib/api'
import { once } from '../lib/once'
import { useApp } from './app'

interface McpState {
  servers: McpServerStatus[]
  /** mcp.json as the main process last read it, with any read or parse error. */
  config: McpConfigState | null
  /** Unsaved text of the mcp.json editor, kept while another page is shown; null = the editor shows the file. */
  draft: string | null
  setDraft: (text: string | null) => void
  init: () => Promise<void>
}

export const useMcp = create<McpState>((set) => ({
  servers: [],
  config: null,
  draft: null,
  setDraft: (text) => set((s) => ({ draft: text === s.config?.text ? null : text })),
  init: once(async () => {
    on('mcp:changed', (servers) => set({ servers }))
    on('mcp:config', (config) => set((s) => ({ config, draft: s.draft === config.text ? null : s.draft })))
    const [servers, config] = await Promise.all([invoke('mcp:status'), invoke('mcp:getConfig')])
    set({ servers, config })
  })
}))

export function findTool(qualifiedName: string): McpToolInfo | undefined {
  for (const s of useMcp.getState().servers) {
    const t = s.tools.find((x) => x.qualifiedName === qualifiedName)
    if (t) return t
  }
  return undefined
}

/** Connected, switched-on tools. The write/read file tools are included only for clone sessions, read_pdf never in practice sessions. */
export function availableTools(opts: { clone?: boolean; practice?: boolean; skills?: boolean; triage?: boolean } = {}): McpToolInfo[] {
  return availableToolsOf(useMcp.getState().servers, useApp.getState().settings, opts)
}

export function tokensOf(names: string[]): number {
  return tokensOfNames(useMcp.getState().servers, names)
}

export type { ToolOptions }

/** Token budget for loaded tool descriptions. */
export function toolBudget(opts: ToolOptions = {}): number {
  return toolBudgetOf(useApp.getState().settings, opts)
}

/** 'all' or 'dynamic' after resolving 'auto' against the budget; null when tools are off or none exist. */
export function effectiveToolMode(opts: ToolOptions = {}): 'all' | 'dynamic' | null {
  return effectiveToolModeOf(useMcp.getState().servers, useApp.getState().settings, opts)
}

/** Tokens of the context left for the chat after the tool descriptions and the reply. */
export function chatRoomFor(contextLength: number | null, maxTokens: number | null | undefined, opts: ToolOptions = {}): number | undefined {
  return chatRoomOf(useMcp.getState().servers, useApp.getState().settings, contextLength, maxTokens, opts)
}

/** The tool selection to send with a chat request. */
export function toolRequestFor(activeTools: string[] | undefined, opts: ToolOptions = {}): ToolRequest | undefined {
  return toolRequestOf(useMcp.getState().servers, useApp.getState().settings, activeTools, opts)
}
