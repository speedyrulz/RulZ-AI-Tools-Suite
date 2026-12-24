import { Component, type ReactNode } from 'react'
import { Button } from './ui'

/** What shows instead of a blank page when a part of the app can't be drawn. The task on the computer goes on. */
export class CrashScreen extends Component<{ children: ReactNode }, { error: string | null }> {
  state: { error: string | null } = { error: null }

  static getDerivedStateFromError(e: unknown): { error: string } {
    return { error: e instanceof Error ? e.message : String(e) }
  }

  render(): ReactNode {
    if (this.state.error === null) return this.props.children
    return (
      <div className="flex h-full flex-col items-center justify-center gap-4 px-6 text-center">
        <h1 className="text-lg font-medium">Something went wrong in this app</h1>
        <p className="text-[15px] text-muted">Your computer is not affected: a task running there goes on. Reload to continue.</p>
        <p className="max-w-full text-[12px] break-words text-faint">{this.state.error.slice(0, 300)}</p>
        <Button variant="primary" onClick={() => location.reload()}>
          Reload
        </Button>
      </div>
    )
  }
}
