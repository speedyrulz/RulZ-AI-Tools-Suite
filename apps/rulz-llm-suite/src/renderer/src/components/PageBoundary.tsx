import { Component, type ReactNode } from 'react'

interface Props {
  name: string
  children: ReactNode
  /** Shown instead of the page message, for a part of a page that has something simpler to show. */
  fallback?: ReactNode
  /** What is drawn. When it changes after an error, the children are tried again. */
  resetKey?: string
}

/** Shows a message in place of a page that could not be loaded or drawn, so the rest of the window stays usable. */
export class PageBoundary extends Component<Props, { error: string | null }> {
  state = { error: null as string | null }

  static getDerivedStateFromError(e: unknown): { error: string } {
    return { error: e instanceof Error ? e.message : String(e) }
  }

  componentDidUpdate(prevProps: Props, prevState: { error: string | null }): void {
    // Only an error that was already shown is cleared: one the new children just caused stays until they change again.
    if (this.state.error !== null && prevState.error !== null && prevProps.resetKey !== this.props.resetKey) this.setState({ error: null })
  }

  render(): ReactNode {
    if (this.state.error === null) return this.props.children
    if (this.props.fallback !== undefined) return this.props.fallback
    return (
      <div role="alert" className="flex h-full flex-col items-center justify-center gap-1 px-6 text-center text-sm">
        <div className="text-danger-text">The {this.props.name} page could not be shown. Open another page and come back, or restart the app to try again.</div>
        <div className="text-xs break-all text-faint">{this.state.error}</div>
      </div>
    )
  }
}
