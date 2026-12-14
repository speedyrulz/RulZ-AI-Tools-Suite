import type { StatusInput } from './alerts'

// The agent's state for the Quick Settings tile and the home-screen widget (android/: AgentTileService,
// AgentWidgetProvider). Sent to KeepAlivePlugin along with the ongoing notification's text.

export type AgentStateName = 'working' | 'waiting' | 'paused' | 'idle' | 'offline'

export interface AgentState {
  state: AgentStateName
  /** The open project's name, or ''. */
  project: string
}

/** Waiting for the owner (approval or question) beats paused beats working; a lost connection beats all. */
export function agentState(s: Pick<StatusInput, 'link' | 'project' | 'running' | 'prompt'>): AgentState {
  const project = s.project ?? ''
  if (s.link !== 'connected') return { state: 'offline', project }
  const kind = s.prompt?.kind
  if (kind === 'approval' || kind === 'question') return { state: 'waiting', project }
  if (kind === 'stuck') return { state: 'paused', project }
  return { state: s.running ? 'working' : 'idle', project }
}
