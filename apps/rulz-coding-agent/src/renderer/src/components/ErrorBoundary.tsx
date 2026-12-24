import { Component, type ReactNode } from 'react'

interface Props {
  children: ReactNode
  /** Shown instead of the children when drawing them fails. */
  fallback: ReactNode
  /** Another value tries the children again. */
  resetKey?: string
}

/** Without one of these, an error while drawing takes the whole window away. */
export class ErrorBoundary extends Component<Props, { failed: boolean; resetKey?: string }> {
  state = { failed: false, resetKey: this.props.resetKey }

  static getDerivedStateFromError(): { failed: boolean } {
    return { failed: true }
  }

  static getDerivedStateFromProps(props: Props, state: { resetKey?: string }): { failed: boolean; resetKey?: string } | null {
    return props.resetKey === state.resetKey ? null : { failed: false, resetKey: props.resetKey }
  }

  render(): ReactNode {
    return this.state.failed ? this.props.fallback : this.props.children
  }
}
