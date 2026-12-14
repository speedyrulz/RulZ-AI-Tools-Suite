// Whether a side-by-side compare is running. A module with no imports, so the chat store and lib/aiBusy.ts can check it
// without an import cycle through stores/compare.ts.
let running = false

export const setCompareRunning = (value: boolean): void => {
  running = value
}

export const compareRunning = (): boolean => running

export const COMPARE_BUSY = 'A side-by-side compare is running. Stop it in Chat, Compare first.'
