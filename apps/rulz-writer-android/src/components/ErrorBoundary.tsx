import { Component, type ErrorInfo, type ReactNode } from 'react'
import { useResume } from '../stores/resume'
import { Button } from './ui'

/** Shows a plain message with a Reload button when a screen throws, instead of leaving the app blank. */
export class ErrorBoundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false }

  static getDerivedStateFromError(): { failed: boolean } {
    return { failed: true }
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error(error, info.componentStack)
    // Reload does not send the app to the background, where the place in the scene is written otherwise.
    void useResume.getState().flush()
  }

  render(): ReactNode {
    if (!this.state.failed) return this.props.children
    return (
      <div className="flex h-full min-h-screen flex-col items-center justify-center gap-4 bg-bg px-6 text-center">
        <p className="text-[16px] text-text">Something went wrong on this screen.</p>
        <p className="text-[14px] text-muted">Your text is kept. Reload to carry on.</p>
        <Button variant="primary" onClick={() => location.reload()}>
          Reload
        </Button>
      </div>
    )
  }
}
