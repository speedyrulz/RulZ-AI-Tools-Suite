// The nodes whose files Studio brings back to the gallery: its own list, by class name. A node counts only when the
// server's own definition says it is an output node with a filename_prefix, because that is how Studio finds the files.
import type { ApiGraph, ApiNode } from '@shared/types'
import type { NodeDefinition, NodeDefinitions } from './convert'
import { SAVE_NODES } from './convert/known'

export const PREFIX_INPUT = 'filename_prefix'
const VHS = 'VHS_VideoCombine'

const IMAGE_SAVERS = new Set(['SaveImage', 'SaveImageAdvanced'])
const VIDEO_SAVERS = new Set(['SaveVideo', 'SaveWEBM', VHS])

/** The formats of VHS Video Combine that give one .mp4 or .webm file ('video/h264-mp4', 'video/webm'): the others make
 *  a GIF, a picture sequence, or a .mov or .mkv, which the gallery cannot show. */
export const playableFormat = (format: unknown): boolean => typeof format === 'string' && /^video\/(?:.*-)?(?:mp4|webm)$/.test(format)

/** What the saver gives back, or why nothing of it comes to the gallery. */
export function saverKind(node: ApiNode, def: NodeDefinition | undefined): 'image' | 'video' | undefined {
  if (!def?.isOutputNode || def.input(PREFIX_INPUT)?.type !== 'STRING') return undefined
  if (IMAGE_SAVERS.has(node.class_type)) {
    // Save Image (Advanced) can also write .exr and .avif, which the gallery does not take
    return node.class_type === 'SaveImageAdvanced' && node.inputs.format !== 'png' ? undefined : 'image'
  }
  if (!VIDEO_SAVERS.has(node.class_type)) return undefined
  if (node.class_type === VHS && (node.inputs.save_output !== true || !playableFormat(node.inputs.format))) return undefined
  return 'video'
}

/** Inputs of a counted saver that decide whether Studio finds its file: they are no fields of the form. */
export function isStudioInput(classType: string, input: string): boolean {
  return input === PREFIX_INPUT || (classType === VHS && input === 'save_output')
}

/** Whether `input` is the format choice of a saver, which the form limits to the playable ones. */
export const isVideoFormat = (classType: string, input: string): boolean => classType === VHS && input === 'format'

const titleOf = (n: ApiNode): string => (typeof n._meta?.title === 'string' && n._meta.title ? n._meta.title : n.class_type)

export interface Saver {
  node: string
  kind: 'image' | 'video'
  title: string
}

/** The savers of a job in the order the job lists them, and one sentence for each other node that writes files. */
export function findSavers(graph: ApiGraph, defs: NodeDefinitions): { savers: Saver[]; notes: string[] } {
  const savers: Saver[] = []
  const notes: string[] = []
  for (const [id, node] of Object.entries(graph)) {
    const def = defs.get(node.class_type)
    const kind = saverKind(node, def)
    const title = titleOf(node)
    if (kind) {
      savers.push({ node: id, kind, title })
      continue
    }
    if (!def?.isOutputNode) continue
    if (node.class_type === VHS) {
      notes.push(
        node.inputs.save_output !== true
          ? `"${title}" does not save its video (save_output is off), so nothing of it comes to the gallery.`
          : `"${title}" makes a format the gallery cannot show. Choose an mp4 or webm format in ComfyUI to get it here.`
      )
    } else if (IMAGE_SAVERS.has(node.class_type) && def.input(PREFIX_INPUT)) {
      notes.push(`"${title}" saves a format the gallery cannot show. Choose png in ComfyUI to get its pictures here.`)
    } else if (SAVE_NODES.has(node.class_type) || VIDEO_SAVERS.has(node.class_type) || def.input(PREFIX_INPUT) || /save/i.test(node.class_type)) {
      notes.push(`What "${title}" saves stays in the server's own folder; it does not come to the gallery.`)
    }
  }
  return { savers, notes }
}

/** The file name start of a job's output number n (1-based). */
export const outputPrefix = (jobId: string, n: number): string => `RulZ Studio/${jobId}${n === 1 ? '' : `-o${n}`}`

/** The outputs of a built job, found by the prefixes Studio gave them: this works after a restart too, when only the
 *  job itself was kept. */
export function outputsOf(graph: ApiGraph, jobId: string): { node: string; kind: 'image' | 'video'; prefix: string; vhs: boolean }[] {
  const byPrefix = new Map(Object.entries(graph).map(([id, n]) => [n.inputs[PREFIX_INPUT], id]))
  const out: { node: string; kind: 'image' | 'video'; prefix: string; vhs: boolean }[] = []
  for (let n = 1; ; n++) {
    const prefix = outputPrefix(jobId, n)
    const node = byPrefix.get(prefix)
    if (node === undefined) return out
    const cls = graph[node].class_type
    out.push({ node, kind: IMAGE_SAVERS.has(cls) ? 'image' : 'video', prefix, vhs: cls === VHS })
  }
}
