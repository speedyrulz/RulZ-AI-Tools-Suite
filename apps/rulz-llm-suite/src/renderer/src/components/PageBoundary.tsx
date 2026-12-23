import { Component, type ReactNode } from 'react'

/** Shows a message in place of a page that could not be loaded or drawn, so the rest of the window stays usable. */
export class PageBoundary extends Component<{ name: string; children: ReactNode }, { error: string | null }> {
  state = { error: null as string | null }

  static getDerivedStateFromError(e: unknown): { error: string } {
    return { error: e instanceof Error ? e.message : String(e) }
  }

  render(): ReactNode {
    if (this.state.error === null) return this.props.children
    return (
      <div role="alert" className="flex h-full flex-col items-center justify-center gap-1 px-6 text-center text-sm">
        <div className="text-danger-text">The {this.props.name} page could not be shown. Restart the app to try again.</div>
        <div className="text-xs break-all text-faint">{this.state.error}</div>
      </div>
    )
  }
}
