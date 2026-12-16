// Facts about specific node types that cannot be read from the workflow file or from `/object_info`, because they live
// in JavaScript that only runs in the desktop browser (port of comfy-core's KnownNodes.kt).
//
// Every entry was checked against what the frontend really sends. A node type that is not listed still converts; its
// undeclared widgets are sent as saved, which is what the frontend does unless a node pack opts a widget out.
import { isObject, own, type JsonObject } from './json'

/** The legacy primitive: it has no inputs and copies its value into the widgets it is wired to. */
export const PRIMITIVE = 'PrimitiveNode'

/** Nodes that exist only on the canvas. They are never sent; links through them are followed. */
export const FRONTEND_ONLY = new Set(['Note', 'MarkdownNote', 'Reroute', PRIMITIVE])

/** Property that makes a legacy primitive run `%...%` replacement on its text. */
export const PRIMITIVE_REPLACE_PROPERTY = 'Run widget replace on values'

/**
 * Nodes whose value is produced by the desktop UI when the job is queued: a 3D viewport render, a microphone
 * recording, a webcam frame. Nothing outside the desktop can produce the same thing.
 */
export const NEEDS_DESKTOP = new Set(['Load3D', 'Load3DAdvanced', 'Preview3D', 'Preview3DAdvanced', 'RecordAudio', 'WebcamCapture'])

/** Nodes whose `filename_prefix` gets `%date:...%` and `%Node.widget%` filled in by the frontend. Not Studio's list of savers. */
export const SAVE_NODES = new Set([
  'SaveImage', 'SaveImageAdvanced', 'SaveSVGNode', 'SaveVideo', 'SaveAnimatedWEBP', 'SaveWEBM',
  'SaveAudio', 'SaveAudioMP3', 'SaveAudioOpus', 'SaveAudioAdvanced', 'SaveGLB', 'Save3DAdvanced',
  'SaveGaussianSplat', 'SavePointCloud', 'SaveAnimatedPNG', 'CLIPSave', 'VAESave', 'ModelSave',
  'LoraSave', 'SaveLatent'
])

/** Saved widgets that the node pack marks as display-only, so the frontend leaves them out. */
const DISPLAY_ONLY = new Map<string, Set<string>>([
  // image_list is declared and is sent, but its saved text is stale: see serializedValue. It is no field of the form.
  ['LoadImageBatchHEIC', new Set(['queue', 'clear list', 'image_list'])],
  ['ResizeImageV2Advanced', new Set(['output_resolution'])],
  ['RulZPersonSelect', new Set(['preview'])],
  // Frontend 1.61.17, private recordings: these widgets are saved but their pack marks them serialize:false, so the
  // recorded job has no such input (6 + 6 + 1 + 2 nodes across the 42 saved workflows).
  ['VHS_VideoCombine', new Set(['videopreview'])],
  ['ModelPreviewOverrideKJ', new Set(['preview'])],
  ['H3ClownChain', new Set(['clown_chain'])],
  ['DistributedImageListEnd', new Set(['Add value override'])]
])

/** Undeclared widgets the frontend does send. The server ignores them; listing them avoids a warning. */
const SENT_AS_SAVED = new Map<string, Set<string>>([['Image Comparer (rgthree)', new Set(['rgthree_comparer'])]])

/** Values the frontend sends for widgets that are not saved in the workflow at all (buttons). */
const UNSAVED = new Map<string, Array<[string, unknown]>>([
  ['RandomPromptSelector', [['browse for text file', null]]],
  // Frontend 1.61.17, private recordings: the preview widget the frontend adds to LoadVideo is never saved and is sent
  // as an empty text (5 of 5 LoadVideo nodes in the recorded jobs).
  ['LoadVideo', [['video-preview', '']]]
])

export function isDisplayOnly(type: string, widget: string): boolean {
  return DISPLAY_ONLY.get(type)?.has(widget) === true
}

export function isSentAsSaved(type: string, widget: string): boolean {
  return SENT_AS_SAVED.get(type)?.has(widget) === true
}

export function unsavedValues(type: string): Array<[string, unknown]> {
  return UNSAVED.get(type) ?? []
}

/**
 * The value a widget's own serializeValue sends in place of the saved one (the frontend calls it at queue time).
 *
 * Load Image Batch (HEIC) of ComfyUI-RulZnodes (web/heic_batch.js): its hidden image_list widget "is never trusted: it
 * is computed from the node's list at queue time", the list being `properties.rulz_queue` joined by newlines when the
 * boolean output_mode widget is true, and empty text otherwise. Confirmed on 1.61.17: the recorded job holds the 21
 * names of rulz_queue where the saved widget holds an empty text.
 */
export function serializedValue(node: { type: string; properties: JsonObject; namedWidgetValues: JsonObject | null }, widget: string, value: unknown): unknown {
  if (node.type !== 'LoadImageBatchHEIC' || widget !== 'image_list') return value
  if (own(node.namedWidgetValues, 'output_mode') !== true) return ''
  const queue = own(node.properties, 'rulz_queue')
  // Array.prototype.join: a missing or null entry is an empty text.
  return (Array.isArray(queue) ? queue : []).map((item) => (item === null || item === undefined ? '' : String(item))).join('\n')
}

/** Applies the same clean-up the node pack's own JavaScript applies before sending a value. */
export function outgoingExtension(type: string, widget: string, value: unknown): unknown {
  return type === 'Image Comparer (rgthree)' && widget === 'rgthree_comparer' ? withoutImageElements(value) : value
}

/** The comparer keeps a browser image object next to each URL; it is not part of the value. */
function withoutImageElements(value: unknown): unknown {
  if (!isObject(value) || !Object.hasOwn(value, 'images') || !Array.isArray(value.images)) return value
  const images = value.images.map((item) => {
    if (!isObject(item)) return item
    return Object.fromEntries(Object.entries(item).filter(([key]) => key !== 'img'))
  })
  return Object.fromEntries(Object.entries(value).map(([key, v]) => [key, key === 'images' ? images : v]))
}
