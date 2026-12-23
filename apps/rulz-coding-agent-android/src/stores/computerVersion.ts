import { computerAtLeast, MESSAGE_ACTIONS_MIN_VERSION, NOTES_MIN_VERSION, QUEUE_MIN_VERSION } from '../lib/version'
import { useLink } from './link'

/** Is the connected computer at least `min`? False while not connected. */
export const useComputerAtLeast = (min: string): boolean => useLink((s) => s.state.kind === 'connected' && computerAtLeast(s.state.version, min))

/** Notes while a task runs and Send now. */
export const useNotesSupported = (): boolean => useComputerAtLeast(NOTES_MIN_VERSION)
/** Delete, Run again and Edit on messages. */
export const useMessageChangesSupported = (): boolean => useComputerAtLeast(MESSAGE_ACTIONS_MIN_VERSION)
/** The task queue. */
export const useQueueSupported = (): boolean => useComputerAtLeast(QUEUE_MIN_VERSION)
