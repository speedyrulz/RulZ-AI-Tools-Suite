// What the rest of Studio's main process sees of the rental. The manager (manager.ts) implements RentalService; the
// server registry, the scheduler, the phone host and the quit question use it and nothing else of this folder.
import type { ServerConfig } from '@shared/types'
import type { RentalApi, RentalState } from '@shared/rental'

/** Server ids of rentals start with this; the rest is the rental's label. */
export const RENTAL_SERVER_PREFIX = 'rental:'
export const isRentalServerId = (id: unknown): boolean => typeof id === 'string' && id.startsWith(RENTAL_SERVER_PREFIX)

/** A model file a job needs: the ComfyUI folder and the name the job graph uses. */
export interface RentalFileRef {
  folder: string
  file: string
}

/**
 * ready: every file is on the rental. wait: an upload or download is under way (or could start again), with the reason
 * for the queue. refuse: the rental can never get a file; the job fails with this sentence.
 */
export type RentalFiles = { state: 'ready' } | { state: 'wait'; reason: string } | { state: 'refuse'; reason: string }

/** What the scheduler tells the manager about the jobs of one rental. */
export interface RentalJobs {
  /** Waiting, sent, running, or rendered and not filed yet. */
  open: number
  /** Finished on the rental since it was rented. */
  done: number
  /** Finished there, but the result is not on this PC with its size checked (a lost answer, a failed download). */
  missing: number
}

export interface RentalDeps {
  jobs(serverId: string): RentalJobs
  /** Path on this PC of a LoRA that a job names, or null when this PC does not have it. */
  localLora(file: string): Promise<string | null>
}

export interface RentalService extends RentalApi {
  /** Reads rental.json and looks after a rental that is still there. Never rejects; contacts nobody without a rental. */
  begin(deps: RentalDeps): Promise<void>
  /** The rental as a server, once its ComfyUI has answered; undefined with no rental, before that and after it stopped. */
  server(): ServerConfig | undefined
  /** Why a server id of a rental cannot take jobs now: `wait` while it can come back by itself, `gone` when it cannot.
   *  `down`: it may still come back, but has been away for so long that its jobs end. They would keep it until its limit. */
  unavailable(serverId: string): { state: 'wait' | 'down' | 'gone'; reason: string } | null
  /** Asks for files; starts the uploads that are needed. Called again at every look of the queue. */
  files(serverId: string, refs: readonly RentalFileRef[]): RentalFiles
  /** Whether a rental can get this model file from the shipped list. Only looks; starts nothing. LoRAs are not in it. */
  canHave(ref: RentalFileRef): boolean
  /** Size of a file that is on the rental, bytes. */
  fileSize(serverId: string, ref: RentalFileRef): number | undefined
  /** The scheduler calls this after any change of its jobs. */
  jobsChanged(): void
  onState(fn: (s: RentalState) => void): () => void
  /** For the quit question: null when nothing runs that bills by the hour. */
  quitInfo(): { label: string; dollarsPerHour: number; stopsAt: number | null; selfStopArmed: boolean; openJobs: number } | null
  /** Ends connections and timers. The rental itself goes on; its own watchdog holds. */
  dispose(): Promise<void>
}
