// Workflows as forms: a saved ComfyUI workflow, turned into a form, run from Studio. Shared by the main process and the
// window; none of it is open to the phone. The orchestrator owns this file. (The small block a job carries is
// JobSettings.workflow in types.ts, which the Android app copies and which therefore imports nothing.)
import type { GpuChoice, InputRef, NodeInputRef, SeedMode } from './types'

/** JobSettings.recipeId and variantId of a workflow job. No recipe may use this id. */
export const WORKFLOW_RECIPE_ID = 'workflow'
/** LibraryItem.family of a workflow picture. */
export const WORKFLOW_FAMILY = 'workflow'
export const WORKFLOW_ID_RE = /^[0-9a-f]{64}$/
export const WORKFLOW_COUNT_MAX = 64
export const WORKFLOW_LABEL_MAX = 80
/** Longest text one field may hold. */
export const WORKFLOW_TEXT_MAX = 20_000

/** The id of a field: '<subgraph id or empty>|<node id>|<widget name>|WIDGET' (convert/form.ts makes it). It stays the
 *  same when the workflow is saved again, so names, order and values survive "Update the form". */
export type WorkflowFieldId = string
export type WorkflowValue = string | number | boolean

export type WorkflowFieldKind =
  | 'int'
  | 'float'
  | 'boolean'
  | 'text'
  | 'multiline'
  /** One of WorkflowForm.choices[id] (model files, samplers, files in the server's input folder...). */
  | 'choice'
  /** A picture: an InputRef ('input:<sha256>', sent to the server by Studio), or the name of a file that is already in
   *  the server's input folder (what the workflow was saved with, or one of the choices). */
  | 'image'
  /** Shown, never changed: Studio has no safe way to set it. The saved value is used. */
  | 'readonly'

/** What a field is for. Everything but 'other' is shown first; 'other' goes under More settings. */
export type WorkflowFieldRole =
  | 'prompt'
  | 'negative'
  | 'picture'
  | 'seed'
  | 'size'
  | 'model'
  | 'lora'
  | 'loraStrength'
  | 'other'

export interface WorkflowField {
  id: WorkflowFieldId
  /** The widget's name, or the name the user gave the input on a subgraph. */
  label: string
  /** The node's title with the subgraphs it sits in, outermost first: 'Upscale › KSampler'. */
  group: string
  kind: WorkflowFieldKind
  role: WorkflowFieldRole
  /** The value the workflow was saved with. */
  value: WorkflowValue | null
  min?: number
  max?: number
  step?: number
  /** Seeds only (fields ComfyUI changes after each run): how the workflow itself changes it. */
  seedMode?: SeedMode
  /** Every place in the job this value is written to. */
  targets: NodeInputRef[]
}

/** What the window gets of a snapshot: everything but the job itself. */
export interface WorkflowForm {
  /** The snapshot: sha256 of its file. A job names it, so a later edit in ComfyUI never changes a queued job. */
  id: string
  /** File name without .json. */
  name: string
  /** Path in the server's workflows folder, 'folder/My flow.json'. */
  path: string
  fields: WorkflowField[]
  /** Live from the server: the allowed values of 'choice' fields, and the files of the input folder for 'image' fields. */
  choices: Record<WorkflowFieldId, (string | number)[]>
  /** What comes back to the gallery from one run, e.g. [{ kind: 'image', title: 'Save Image' }]. */
  outputs: { kind: 'image' | 'video'; title: string }[]
  /** Plain sentences for the page: outputs that are not filed, values that cannot be set here, converter warnings. */
  notes: string[]
  /** Per enabled server that is online: whether it has every node this workflow uses. */
  servers: { id: string; ok: boolean; missingNodes: string[] }[]
}

/** The user's own arrangement of one workflow's form. */
export interface WorkflowLayout {
  labels: Record<WorkflowFieldId, string>
  hidden: WorkflowFieldId[]
  /** Fields moved to the main part ('main') or under More settings ('more'), against their role. */
  place: Record<WorkflowFieldId, 'main' | 'more'>
  /** Field ids in the user's order; fields not in it follow in the workflow's order. */
  order: WorkflowFieldId[]
}
export const EMPTY_WORKFLOW_LAYOUT: WorkflowLayout = { labels: {}, hidden: [], place: {}, order: [] }

export interface WorkflowListEntry {
  path: string
  name: string
  /** ms epoch, when the server tells. */
  modified?: number
}

export type WorkflowOpenResult =
  | {
      ok: true
      form: WorkflowForm
      layout: WorkflowLayout
      /** The values and seed modes the form was last run with (only fields that still exist). */
      last?: { values: Record<WorkflowFieldId, WorkflowValue>; seedModes: Record<WorkflowFieldId, SeedMode>; count: number }
      /** The workflow was changed in ComfyUI since this form was made: the page offers "Update the form"
       *  (open with `update`). */
      changed: boolean
    }
  /** The workflow cannot be used; one plain sentence per reason, naming the node. Never a value from the workflow. */
  | { ok: false; reason: 'key' | 'no-output' | 'convert'; problems: string[] }

export interface WorkflowRunRequest {
  /** WorkflowForm.id */
  snapshot: string
  /** Every field the page shows, or only those that differ from the saved values: a field left out keeps its saved value. */
  values: Record<WorkflowFieldId, WorkflowValue>
  /** Fields with a seedMode; one left out uses the workflow's own. */
  seedModes: Record<WorkflowFieldId, SeedMode>
  count: number
  gpu: GpuChoice
}

/** window.studio.workflows. Each call throws an Error with one plain sentence. */
export interface WorkflowsApi {
  /** The workflows saved on a server, by name. */
  list(serverId: string): Promise<WorkflowListEntry[]>
  /** The form of a workflow. Without `update`, the form made when it was first opened (when its snapshot is still there)
   *  and `changed`; with it, a new form from the workflow as it is now. */
  open(serverId: string, path: string, update?: boolean): Promise<WorkflowOpenResult>
  /** The form a gallery picture was made with ("Use these settings"). Choices come from `serverId`, or the first online
   *  server. Throws when the snapshot's file is gone. `changed` is false. */
  openSnapshot(snapshot: string, serverId?: string): Promise<Extract<WorkflowOpenResult, { ok: true }>>
  /** Saves the arrangement of the form of this snapshot's workflow. */
  saveLayout(snapshot: string, layout: WorkflowLayout): Promise<WorkflowLayout>
  run(req: WorkflowRunRequest): Promise<{ batchId: string; jobIds: string[] }>
}

export const isInputRefValue = (v: unknown): v is InputRef => typeof v === 'string' && /^input:[0-9a-f]{64}$/.test(v)
