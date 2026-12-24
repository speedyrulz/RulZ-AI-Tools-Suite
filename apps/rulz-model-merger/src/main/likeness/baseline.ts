// Which groups of a sweep were made without any LoRA. The Trainer takes them as the zero point and they are never ranked, so
// in doubt there are none.
import { readFile } from 'node:fs/promises'
import { join } from 'node:path'
import type { GridJob } from '@shared/grid'
import { baselineCell, groupKey } from '@shared/likeness'
import { buildGridPrompt, inspectTemplate } from '../grid/template'

type Node = { class_type: string; inputs: Record<string, unknown> }

/** A LoRA node, by its class or an input (a loader that also takes a LoRA; ColorAdjust also has the letters "lora" in it). It is off only when it has strengths and each
 *  of them is a plain 0: a linked one, or a node that keeps its strengths another way, cannot be judged. */
function loraAtWork(n: Node): boolean {
  if (![n.class_type, ...Object.keys(n.inputs)].some((k) => /(?<!co)lora|lycoris/i.test(k))) return false
  const strengths = Object.entries(n.inputs).filter(([k]) => /strength/i.test(k))
  return strengths.length === 0 || strengths.some(([, v]) => v !== 0)
}

/** True when the template of the grid was read and has no LoRA of its own at work. */
async function templateWithoutLora(job: GridJob, gridsDir: string): Promise<boolean> {
  try {
    const path = join(gridsDir, job.id, 'template.json')
    const template = JSON.parse((await readFile(path, 'utf8')).replace(/^\uFEFF/, '')) as Record<string, unknown>
    // The prompt of a cell without the recipe's LoRAs has exactly the nodes that ran, so a loader left unused does not count.
    const prompt = buildGridPrompt(template, inspectTemplate(template, path), { ...job.request.recipe, loras: [] }, '', 0)
    return !Object.values(prompt).some((n) => loraAtWork(n as Node))
  } catch {
    return false
  }
}

/** The keys of the groups made without any LoRA, neither one of the recipe nor one of the template. */
export async function baselineGroups(job: GridJob, gridsDir: string): Promise<Set<string>> {
  const groups = job.cells.filter((c) => baselineCell(job.request, c)).map((c) => groupKey(job.request, c))
  return new Set(groups.length > 0 && (await templateWithoutLora(job, gridsDir)) ? groups : [])
}
