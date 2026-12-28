// Document folders (RAG, 0.80.0): folders of notes, PDFs, Office files and code are split into chunks and indexed with a small
// embedding model (its own llama-server, on the CPU by default); a chat that has folders attached gets the most relevant
// chunks added to each of your messages, and the reply lists the files they came from. Read-only on your files; nothing
// leaves this PC unless you allow the chunks to go to OpenRouter chats. Shared by main and the renderer.
import { cutAt } from './tools'

export interface RagSettings {
  /** The embedding model: a library model id (a GGUF made for embeddings), or null when none is chosen. */
  embeddingModelId: string | null
  /** GPU layers for the embedding model; 0 = CPU only (the default, so the chat model keeps the GPUs). */
  gpuLayers: number
  /** Chunks added to a message. */
  topK: number
  /** The most tokens the chunks may take in a message (roughly; counted as characters / 3.5). */
  budgetTokens: number
  /** Also add the chunks to chats with OpenRouter models (they then leave this PC). */
  allowCloud: boolean
}

export const DEFAULT_RAG_SETTINGS: RagSettings = { embeddingModelId: null, gpuLayers: 0, topK: 6, budgetTokens: 3000, allowCloud: false }
export const RAG_TOPK_MAX = 30
export const RAG_BUDGET_MIN = 300
export const RAG_BUDGET_MAX = 32000

export type RagFolderState = 'idle' | 'indexing' | 'error'

export interface RagFolder {
  id: string
  path: string
  /** The folder's own name, for lists. */
  name: string
  state: RagFolderState
  files: number
  chunks: number
  /** Files that were skipped (too large, unreadable, unsupported). */
  skipped: number
  /** Office files of which only the start is indexed (their text is very long). */
  cut?: number
  indexedAt: number | null
  /** The embedding model the index was made with (its name). */
  model: string | null
  error?: string
  /** While indexing: files done and to do. */
  progress?: { done: number; total: number }
}

/** A chunk found for a message, as shown under the reply. */
export interface RagSource {
  folderId: string
  folder: string
  /** Path relative to the folder, with forward slashes. */
  file: string
  /** 1-based lines of a text file, or the page of a PDF or slide of a presentation. */
  lines?: [number, number]
  page?: number
  score: number
}

export interface RagHit extends RagSource {
  text: string
}

export interface RagIpcInvoke {
  'rag:list': () => RagFolder[]
  /** Adds a folder and starts indexing it. */
  'rag:add': (path: string) => { ok: true; folder: RagFolder } | { ok: false; error: string }
  'rag:remove': (id: string) => void
  /** Re-indexes changed files (or everything when `full`). */
  'rag:reindex': (id: string, full?: boolean) => void
  /** Searches the given folders, for the Test box in Settings. */
  'rag:search': (folderIds: string[], query: string) => { ok: true; hits: RagHit[] } | { ok: false; error: string }
}

export interface RagIpcEvents {
  'rag:changed': RagFolder[]
}

/** Text files the indexer reads, by extension (lower case, without the dot). */
export const RAG_TEXT_EXTENSIONS = new Set([
  'md', 'markdown', 'mdx', 'txt', 'text', 'rst', 'org', 'adoc', 'tex', 'csv', 'tsv', 'json', 'jsonl', 'yaml', 'yml', 'toml', 'ini', 'cfg', 'conf', 'xml', 'html', 'htm',
  'ts', 'tsx', 'js', 'jsx', 'mjs', 'cjs', 'py', 'rs', 'go', 'java', 'kt', 'kts', 'swift', 'c', 'h', 'cc', 'cpp', 'cxx', 'hpp', 'hh', 'cs', 'fs', 'rb', 'php', 'lua', 'pl', 'r', 'scala', 'dart',
  'sh', 'bash', 'zsh', 'ps1', 'psm1', 'bat', 'cmd', 'sql', 'graphql', 'proto', 'css', 'scss', 'less', 'vue', 'svelte', 'cmake', 'gradle', 'qml', 'glsl', 'hlsl', 'cu', 'zig', 'nim', 'ex', 'exs', 'erl', 'hs', 'ml', 'clj', 'el', 'vim'
])
export const RAG_PDF_EXTENSIONS = new Set(['pdf'])
export const RAG_OFFICE_EXTENSIONS = new Set(['docx', 'docm', 'xlsx', 'xlsm', 'pptx', 'pptm'])
/** Folders never walked into. */
export const RAG_SKIP_DIRS = new Set(['node_modules', '__pycache__', 'venv', '.venv', 'dist', 'build', 'out', 'target', 'bin', 'obj', '.git', '$recycle.bin', 'system volume information'])

export function ragExtension(path: string): string {
  const name = path.split(/[\\/]/).pop() ?? ''
  const i = name.lastIndexOf('.')
  return i > 0 ? name.slice(i + 1).toLowerCase() : ''
}

export function isRagFile(path: string): boolean {
  const ext = ragExtension(path)
  return RAG_TEXT_EXTENSIONS.has(ext) || RAG_PDF_EXTENSIONS.has(ext) || RAG_OFFICE_EXTENSIONS.has(ext)
}

/** Where a source is, for people: "notes/a.md, lines 10-24", "book.pdf, page 3" or "talk.pptx, slide 3". */
export function sourceLabel(s: Pick<RagSource, 'file' | 'lines' | 'page'>): string {
  if (s.page) return `${s.file}, ${/\.ppt[xm]$/i.test(s.file) ? 'slide' : 'page'} ${s.page}`
  if (s.lines) return s.lines[0] === s.lines[1] ? `${s.file}, line ${s.lines[0]}` : `${s.file}, lines ${s.lines[0]}-${s.lines[1]}`
  return s.file
}

/** Keeps hits within the token budget (characters / 3.5), best first; at least one when any fits whole or cut. */
export function withinBudget(hits: RagHit[], budgetTokens: number): RagHit[] {
  const maxChars = Math.floor(budgetTokens * 3.5)
  const out: RagHit[] = []
  let used = 0
  for (const h of hits) {
    if (used + h.text.length > maxChars) {
      if (!out.length) out.push({ ...h, text: h.text.slice(0, cutAt(h.text, maxChars)) })
      continue
    }
    out.push(h)
    used += h.text.length
  }
  return out
}

/** The block added in front of the user's message. */
export function ragBlock(hits: RagHit[]): string {
  const parts = hits.map((h, i) => `[${i + 1}] ${h.folder}/${sourceLabel(h)}\n${h.text.trim()}`)
  return (
    'Excerpts from the user\'s documents that may help with the message below. Use them when they are relevant, say which ' +
    'file you used (by its name), and say so when they do not answer the question.\n\n' +
    `<documents>\n${parts.join('\n\n')}\n</documents>\n\n`
  )
}

/** Embedding models that want a prefix on documents and queries, by their file or model name. */
export function embedPrefixes(modelName: string): { doc: string; query: string } {
  const n = modelName.toLowerCase()
  if (n.includes('nomic-embed')) return { doc: 'search_document: ', query: 'search_query: ' }
  if (/\be5\b|[-_]e5[-_]|multilingual-e5/.test(n)) return { doc: 'passage: ', query: 'query: ' }
  if (n.includes('bge') && !n.includes('bge-m3')) return { doc: '', query: 'Represent this sentence for searching relevant passages: ' }
  if (n.includes('mxbai-embed')) return { doc: '', query: 'Represent this sentence for searching relevant passages: ' }
  if (n.includes('snowflake-arctic-embed')) return { doc: '', query: 'Represent this sentence for searching relevant passages: ' }
  return { doc: '', query: '' }
}
