import type { LinkState } from './remote'

/** Why the phone isn't connected, in plain words. */
export function linkProblem(state: LinkState, name: string): { title: string; text: string; retry: boolean } | null {
  switch (state.kind) {
    case 'connected':
    case 'idle':
      return null
    case 'connecting':
      return state.attempt === 0
        ? { title: `Connecting to ${name}…`, text: '', retry: false }
        : {
            title: `Can't reach ${name}`,
            text: 'Check that Tailscale is on, here and on the computer, that RulZ Render is running there, and that Phone access is on in its Settings. The app keeps trying.',
            retry: true
          }
    case 'denied':
      return state.reason === 'disconnected'
        ? { title: 'This computer disconnected the phone.', text: 'The owner pressed Disconnect for this phone in RulZ Render. Tap Try again to connect once more.', retry: true }
        : state.reason === 'locked'
        ? { title: 'Too many wrong codes', text: 'The computer stopped listening to this phone for 10 minutes. Then scan its QR code again.', retry: true }
        : state.reason === 'wrong-code' ? {
            title: 'The pairing code doesn’t match',
            text: 'It may have been changed on the computer. Open Settings > Phone access in RulZ Render and scan the QR code again.',
            retry: true
          } : { title: 'Connection refused', text: `The computer refused the connection (${state.reason}). Try again.`, retry: true }
    case 'outdated':
      // Trying again helps once one of the two apps has been updated.
      return state.theirs > state.ours
        ? { title: 'This app needs an update', text: 'RulZ Render on the computer is newer than this app. Install the latest version of this app.', retry: true }
        : { title: 'The computer needs an update', text: 'This app is newer than RulZ Render on the computer. Update it there.', retry: true }
  }
}
