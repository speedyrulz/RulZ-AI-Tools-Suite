// Phone access for RulZ Studio for Android (apps/rulz-studio-android).
// This file is the contract between the desktop and the phone app. The phone copies it, together with types.ts and
// video.ts, byte for byte into its own src/shared/ (a test on each side checks the copies are identical), so it may
// only import from other src/shared files.
//
// Transport (same shape as RulZ Coding Agent's and RulZ LLM Suite's phone access): a WebSocket on this computer's
// Tailscale address only, path PHONE_PATH, port setting phonePort (default PHONE_DEFAULT_PORT).
//
// Phone → computer:  { t: 'hello', token, device, protocol }   then   { t: 'invoke', id, channel, args }
// Computer → phone:  { t: 'welcome', protocol, version, name }  { t: 'result', id, ok, value | error }
//                    { t: 'event', channel, payload }           { t: 'denied', reason }
//
// Only the channels in PHONE_INVOKE are answered, and only the events in PHONE_EVENTS are sent. Binary data (pictures,
// file chunks, uploads) travels as base64 strings inside the JSON, in pieces of at most PHONE_CHUNK_BYTES, so no
// message comes near the server's 4 MiB message limit. Nothing sent to the phone carries a path on this computer.
import type { BatchRequest, Family, GpuChoice, InputInfo, JobState, LibraryItem, LoraInfo, RecipeCheck, RecipeSummary, ServerStatus } from './types'

export const PHONE_PROTOCOL = 1
export const PHONE_PATH = '/rulz-studio'
/** RulZ Coding Agent uses 7420 and RulZ LLM Suite 7421, so all three can be on at once. */
export const PHONE_DEFAULT_PORT = 7422
/** Pairing link scheme: rulzstudio://pair?host=…&port=…&token=…&name=… */
export const PHONE_LINK_SCHEME = 'rulzstudio'

/** Largest piece of a file sent or received in one message (before base64). */
export const PHONE_CHUNK_BYTES = 2 * 1024 * 1024
/** Largest picture a phone may upload (PNG bytes). */
export const PHONE_UPLOAD_MAX_BYTES = 64 * 1024 * 1024
/** Uploads in progress at once, over all phones (each is kept in a temp file, not in memory). */
export const PHONE_UPLOADS_MAX = 4
/** Longest side of the screen-size preview the computer makes for the phone's detail view (JPEG). */
export const PHONE_PREVIEW_PX = 1600
/** Gallery page size for the phone. */
export const PHONE_PAGE_MAX = 60
/** Finished, failed and cancelled jobs sent to the phone besides the unfinished ones (newest first). */
export const PHONE_RECENT_JOBS = 100
/** jobs events are sent at most this often. */
export const PHONE_JOBS_EVENT_MS = 500

// ---------------------------------------------------------------------------------------------
// Wire messages
// ---------------------------------------------------------------------------------------------

export type PhoneToComputer =
  | { t: 'hello'; token: string; device: string; protocol: number }
  | { t: 'invoke'; id: string; channel: string; args: unknown[] }

export type ComputerToPhone =
  | { t: 'welcome'; protocol: number; version: string; name: string }
  | { t: 'result'; id: string; ok: true; value: unknown }
  | { t: 'result'; id: string; ok: false; error: string }
  | { t: 'event'; channel: PhoneEventChannel; payload: unknown }
  | { t: 'denied'; reason: string }

// ---------------------------------------------------------------------------------------------
// Status and pairing (computer side, shown in Studio's Settings)
// ---------------------------------------------------------------------------------------------

export interface PhoneClient {
  id: string
  device: string
  address: string
  connectedAt: number
}

export interface PhoneStatus {
  enabled: boolean
  state: 'off' | 'starting' | 'on' | 'no-tailscale' | 'error'
  port: number
  /** This computer's Tailscale addresses (IPv4). */
  addresses: string[]
  /** This computer's Tailscale (MagicDNS) name, when known. */
  dnsName?: string
  clients: PhoneClient[]
  error?: string
}

/** What the phone needs to connect: a link (also shown as a QR code) and the parts to type by hand. */
export interface PhonePairing {
  url: string
  qrSvg: string
  host: string
  port: number
  token: string
  name: string
}

// ---------------------------------------------------------------------------------------------
// What the phone sees
// ---------------------------------------------------------------------------------------------

/** A job as the phone sees it: no settings, no graph, no paths. */
export interface PhoneJob {
  id: string
  batchId: string
  index: number
  state: JobState
  recipeId: string
  /** The prompt as typed (without trigger words), cut to 200 characters. */
  prompt: string
  seed?: number
  serverId?: string
  waitReason?: string
  createdAt: number
  startedAt?: number
  finishedAt?: number
  progress?: { value: number; max: number }
  /** Set while a video decodes after its last step (see Job.sampling). */
  decoding?: boolean
  error?: string
  resultIds: string[]
  /** Part of a LoRA test started on the computer. */
  test?: boolean
}

/** A gallery item as the phone sees it: no file paths, no graph, no server address. */
export interface PhoneItem {
  id: string
  kind: LibraryItem['kind']
  width: number
  height: number
  createdAt: number
  jobId: string
  batchId: string
  family: Family
  recipeLabel: string
  /** The settings it was made with, so the phone can fill Create with them ("Use these settings"). */
  settings: LibraryItem['settings']
  sentPrompt: string
  /** The server that made it (an id from phone.servers when that server is still set up) and its name. */
  serverId: string
  serverName: string
  /** The gallery picture an edit or a video started from. */
  sourceItemId?: string
  gpuName?: string
  execS?: number
  rating: number
  tags: string[]
  video?: LibraryItem['video']
  /** Size of the original file in bytes (for phone.chunk), and its type. */
  bytes: number
  mime: string
}

export interface PhoneItemPage {
  items: PhoneItem[]
  total: number
}

/** The gallery filters the phone may use. */
export interface PhoneQuery {
  text?: string
  kind?: 'image' | 'video'
  minRating?: number
  sort?: 'newest' | 'oldest' | 'rating'
  offset?: number
  /** 1..PHONE_PAGE_MAX, default PHONE_PAGE_MAX. */
  limit?: number
}

/** A piece of a file, base64. `total` is the whole file's size; the last piece ends at total. */
export interface PhoneChunk {
  data: string
  offset: number
  total: number
  mime: string
}

/** A ComfyUI server as the phone sees it (names for the card choice; no address). */
export interface PhoneServer {
  id: string
  name: string
  enabled: boolean
}

/** Read-only settings the phone may use (the phone keeps its own last form). */
export interface PhoneSettings {
  defaultGpu: GpuChoice
}

// ---------------------------------------------------------------------------------------------
// Channels
// ---------------------------------------------------------------------------------------------

/**
 * Every channel the phone may call, with its arguments and answer. The `studio` ones are answered by the same
 * handlers as the desktop window (same argument checks); the `phone.*` ones exist only for the phone.
 */
export interface PhoneInvoke {
  'app.version': () => string
  'servers.status': () => ServerStatus[]
  'recipes.list': () => RecipeSummary[]
  'recipes.check': (recipeId: string, variantId: string, models: Record<string, string>) => RecipeCheck[]
  'models.list': (folder: string, serverId?: string) => string[]
  'models.loras': (serverId?: string) => LoraInfo[]
  'queue.submit': (req: BatchRequest) => { batchId: string; jobIds: string[] }
  'queue.cancel': (jobId: string) => void
  'queue.cancelBatch': (batchId: string) => void
  'library.setRating': (id: string, rating: number) => PhoneItem
  /** Copies a gallery picture into the input store (a video start frame); returns its reference. */
  'inputs.fromItem': (itemId: string) => InputInfo

  'phone.settings': () => PhoneSettings
  'phone.servers': () => PhoneServer[]
  /** Unfinished jobs plus the newest PHONE_RECENT_JOBS finished ones, newest first. */
  'phone.jobs': () => PhoneJob[]
  'phone.query': (q: PhoneQuery) => PhoneItemPage
  'phone.item': (id: string) => PhoneItem | null
  /** The 384 px thumbnail (JPEG), base64. Null when the item is gone. */
  'phone.thumb': (id: string) => string | null
  /** A PHONE_PREVIEW_PX JPEG of a picture (made on the computer and kept for a while), base64. For a video, its
   *  thumbnail. Null when the item is gone. */
  'phone.preview': (id: string) => string | null
  /** A piece of the original file, starting at `offset` (0 <= offset < total), at most PHONE_CHUNK_BYTES long. */
  'phone.chunk': (id: string, offset: number) => PhoneChunk
  /** Starts an upload of a PNG of `size` bytes (1..PHONE_UPLOAD_MAX_BYTES). Refused when PHONE_UPLOADS_MAX are in
   *  progress, or this phone already has one. */
  'phone.uploadStart': (size: number) => { uploadId: string }
  /** Appends a piece; `offset` must be exactly the bytes received so far. */
  'phone.uploadChunk': (uploadId: string, offset: number, data: string) => { received: number }
  /** Checks the PNG and stores it as an input picture; returns its reference. */
  'phone.uploadFinish': (uploadId: string) => InputInfo
  'phone.uploadCancel': (uploadId: string) => void
}

export type PhoneInvokeChannel = keyof PhoneInvoke

export const PHONE_INVOKE: ReadonlySet<string> = new Set<PhoneInvokeChannel>([
  'app.version',
  'servers.status',
  'recipes.list',
  'recipes.check',
  'models.list',
  'models.loras',
  'queue.submit',
  'queue.cancel',
  'queue.cancelBatch',
  'library.setRating',
  'inputs.fromItem',
  'phone.settings',
  'phone.servers',
  'phone.jobs',
  'phone.query',
  'phone.item',
  'phone.thumb',
  'phone.preview',
  'phone.chunk',
  'phone.uploadStart',
  'phone.uploadChunk',
  'phone.uploadFinish',
  'phone.uploadCancel'
])

/** Events sent to every connected phone. */
export interface PhoneEvents {
  /** The phone's job list (as phone.jobs), at most every PHONE_JOBS_EVENT_MS while anything changes. */
  jobs: PhoneJob[]
  servers: ServerStatus[]
  /** New gallery items (pictures filed by any job, desktop or phone). */
  libraryAdded: PhoneItem[]
}

export type PhoneEventChannel = keyof PhoneEvents

export const PHONE_EVENTS: ReadonlySet<string> = new Set<PhoneEventChannel>(['jobs', 'servers', 'libraryAdded'])
