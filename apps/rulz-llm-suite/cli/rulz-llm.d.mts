// Types for rulz-llm.mjs, so the TypeScript tests can import it.
export interface Connection {
  host: string
  port: number
  base: string
  apiKey: string
}
export function parseArguments(args: string[]): { command?: string; model?: string; values?: Record<string, unknown>; help?: boolean }
export function readSettings(env?: NodeJS.ProcessEnv): Promise<{ port?: number; apiKey?: string; bind?: string }>
export function connectionSettings(values: Record<string, unknown>, settings: { port?: number; apiKey?: string; bind?: string }, env?: NodeJS.ProcessEnv): Connection
export function buildRequest(connection: Connection, path: string, body?: unknown, mode?: string, signal?: AbortSignal): { url: string; init: Record<string, unknown> }
export function formatModels(models: Array<Record<string, unknown>>): string
export function main(args?: string[]): Promise<number>
