// The question asked when the app is closed while a rental costs money, or may do so.

export interface QuitSummary {
  running: { label: string; dollarsPerHour: number; stopsItself: string | null }[]
  /** Sentences about what may be running without the app knowing it. */
  unsure: string[]
}

export interface QuitQuestion {
  message: string
  detail: string
  buttons: string[]
  /** What the button at the same place does. */
  actions: ('stop' | 'quit' | 'cancel')[]
}

/** Null = nothing to ask. */
export function quitQuestion({ running, unsure }: QuitSummary): QuitQuestion | null {
  if (!running.length && !unsure.length) return null
  const maybe = unsure.length ? `${unsure.join('\n')}\nThe app cannot stop this for you. Check your instances on vast.ai.` : ''
  if (!running.length) {
    return { message: 'A vast.ai rental may be running.', detail: maybe, buttons: ['Quit', 'Cancel'], actions: ['quit', 'cancel'] }
  }
  const lines = running.map((r) => `${r.label}: ${r.dollarsPerHour > 0 ? `$${r.dollarsPerHour.toFixed(2)} per hour` : 'price not reported'}. ${r.stopsItself ?? 'It will not stop by itself.'}`)
  return {
    message: running.length === 1 ? 'A vast.ai rental is still running.' : `${running.length} vast.ai rentals are still running.`,
    detail: `${lines.join('\n')}\n\nStopping ends a batch run or setup on it. A stopped rental still bills its disk.${maybe ? `\n\n${maybe}` : ''}`,
    buttons: ['Stop and quit', 'Leave running and quit', 'Cancel'],
    actions: ['stop', 'quit', 'cancel']
  }
}
