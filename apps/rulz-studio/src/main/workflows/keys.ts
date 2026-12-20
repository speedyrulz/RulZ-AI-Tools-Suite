// Finds API keys in what a workflow would store or send, and in what the user typed. Studio keeps a workflow's job in
// files (the snapshot, jobs.json, the settings file beside each picture) and ComfyUI writes it into the pictures, so a
// key must never get that far: the workflow is refused instead.
//
// Nothing here returns, throws or logs the text it looked at: a finding names the node and the input, never the value.
import type { ApiGraph } from '@shared/types'
import { isLink } from '../recipes/objectInfo'

/** An input whose name says it holds a secret. Whole words only: max_tokens and token_normalization are not secrets. */
const NAME =
  /(?:^|[^a-z0-9])(?:api[ _-]?keys?|secrets?|passwords?|passwd|(?:access|auth|hf|bearer|api|secret)[ _-]?tokens?|authorization|bearer|credentials?)(?:[^a-z0-9]|$)/i

/** The shapes of well-known keys. 'sk-' counts only at the start of a word, so 'task-...' and 'mask-...' are text. */
const VALUES: RegExp[] = [
  /(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{16,}/,
  /(?<![A-Za-z0-9])sk_(?:live|test)_[A-Za-z0-9]{16,}/,
  /(?<![A-Za-z0-9_])hf_[A-Za-z0-9]{20,}/,
  /(?<![A-Za-z0-9])AIza[A-Za-z0-9_-]{30,}/,
  /(?<![A-Za-z0-9])gh[pousr]_[A-Za-z0-9]{20,}/,
  /(?<![A-Za-z0-9])github_pat_[A-Za-z0-9_]{20,}/,
  /(?<![A-Za-z0-9])xai-[A-Za-z0-9]{20,}/,
  /(?<![A-Za-z0-9])r8_[A-Za-z0-9]{20,}/,
  /(?<![A-Za-z0-9])AKIA[A-Z0-9]{16}(?![A-Za-z0-9])/,
  // a token after the word has a digit in it; 'the bearer responsibilities' has not
  /(?<![A-Za-z0-9])bearer\s+(?=[A-Za-z0-9._~+/=-]*\d)[A-Za-z0-9._~+/=-]{16,}/i,
  // a JSON Web Token: three long base64 parts
  /(?<![A-Za-z0-9])eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}/,
  // a password or a token inside an address
  /:\/\/[^\s/:@]+:[^\s/@]+@/,
  /[?&](?:api_?key|access_token|auth_token|token)=[^&\s]{8,}/i
]

/** Some nodes take the name of an environment variable ('OPENROUTER_API_KEY') instead of the key. Only an input that says
 *  so may hold one: in a plain api_key input, text in capitals can be a password like any other. */
const ENV_INPUT = /(?:^|[^a-z0-9])(?:env|environment|variable)(?:[^a-z0-9]|$)/i
const ENV_NAME = /^[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+$/

/** 'apiKey' reads as 'api Key', so the name rule sees its words. */
const words = (name: string): string => name.replace(/([a-z0-9])([A-Z])/g, '$1 $2')

export const isKeyName = (name: string): boolean => NAME.test(words(name))

export const looksLikeKey = (text: string): boolean => VALUES.some((re) => re.test(text))

const isSecretText = (name: string, v: unknown): boolean =>
  typeof v === 'string' && v.trim() !== '' && !(ENV_INPUT.test(words(name)) && ENV_NAME.test(v.trim()))

/** Whether `value`, given to an input called `name`, is a key or a password. */
export function isKey(name: string, value: unknown): boolean {
  return holdsKey(value) || (isKeyName(name) && isSecretText(name, value))
}

/** A key anywhere in a JSON value (the names of its entries included). */
export function holdsKey(value: unknown): boolean {
  if (typeof value === 'string') return looksLikeKey(value)
  if (Array.isArray(value)) return value.some(holdsKey)
  if (typeof value !== 'object' || value === null) return false
  return Object.entries(value).some(([k, v]) => looksLikeKey(k) || holdsKey(v) || (isKeyName(k) && isSecretText(k, v)))
}

/** Text for the user that may quote a name from the workflow: a name that looks like a key is left out. */
export const safeText = (text: string): string => (looksLikeKey(text) ? '(hidden)' : text)

export interface KeyFinding {
  node: string
  classType: string
  title: string
  input: string
}

/** A text node's own input: where a key sits that reaches an api_key input through a wire. */
const TEXT_INPUT = /^(?:value|text|string|str|input|key|token)(?:_?[a-z0-9]{1,2})?$/i

/** Every input of the job that holds a key. A key input that is fed by a wire is followed to the text it comes from. */
export function findKeys(graph: ApiGraph): KeyFinding[] {
  const out: KeyFinding[] = []
  const seen = new Set<string>()
  const add = (node: string, input: string): void => {
    const id = JSON.stringify([node, input])
    if (seen.has(id)) return
    seen.add(id)
    const n = graph[node]
    const title = n._meta?.title
    out.push({ node, classType: n.class_type, title: safeText(typeof title === 'string' && title ? title : n.class_type), input: safeText(input) })
  }
  const follow = (id: string, visited: Set<string>): void => {
    if (visited.has(id) || !graph[id]) return
    visited.add(id)
    for (const [name, v] of Object.entries(graph[id].inputs)) {
      if (!TEXT_INPUT.test(name)) continue
      if (isLink(v)) follow(v[0], visited)
      else if (isSecretText(name, v)) add(id, name)
    }
  }
  for (const [id, node] of Object.entries(graph)) {
    for (const [name, v] of Object.entries(node.inputs)) {
      if (isLink(v)) {
        if (isKeyName(name)) follow(v[0], new Set())
      } else if (isKey(name, v)) add(id, name)
    }
  }
  return out
}

/** The vision nodes of ComfyUI-RulZnodes can read their key from a file or an environment variable instead. */
const visionFix = (file: string, env: string): string =>
  `Clear the field in ComfyUI and put the key on the first line of ${file} in the ComfyUI-RulZnodes folder ` +
  `(or in the ${env} environment variable), then save the workflow.`

const FIXES: Record<string, string> = {
  RulZOpenRouterVision: visionFix('openrouter_api_key.txt', 'OPENROUTER_API_KEY'),
  RulZClaudeVision: visionFix('anthropic_api_key.txt', 'ANTHROPIC_API_KEY'),
  RulZLLMSuiteVision: visionFix('llm_suite_api_key.txt', 'RULZ_LLM_SUITE_API_KEY')
}

/** One plain sentence (or two) for the page. */
export function keyProblem(f: KeyFinding): string {
  const fix = FIXES[f.classType] ?? 'Clear it in ComfyUI and save the workflow. RulZ Render never stores or sends keys.'
  return `"${f.title}" (node ${f.node}) holds an API key or a password in its field "${f.input}". ${fix}`
}
