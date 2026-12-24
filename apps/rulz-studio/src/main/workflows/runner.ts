// What the queue asks about a workflow job: the graph to send, and what a server must have for it.
import type { ApiGraph, JobSettings } from '@shared/types'
import { WORKFLOW_RECIPE_ID } from '@shared/workflows'
import type { ServerHandle } from '../contracts'
import { buildWorkflow, type BuiltWorkflow } from './build'
import { createServerFacts, workflowNeed, type ModelIndex, type ServerFacts, type WorkflowNeed } from './needs'
import type { SnapshotStore } from './store'

export interface WorkflowRunner {
  /** The job of these settings; the same one every time for the same job id. `pickId`: see buildWorkflow. Throws one plain sentence. */
  build(settings: JobSettings, jobId: string, pickId?: string): BuiltWorkflow
  /** The node classes the server lacks. Throws when the server does not answer. */
  missing(server: ServerHandle, graph: ApiGraph): Promise<string[]>
  /** The memory the job's models take there, and whether Studio can know it. */
  need(server: ServerHandle, graph: ApiGraph, sizeOf: (folder: string, file: string) => Promise<number | undefined>): Promise<WorkflowNeed>
}

/** Settings with the workflow id, or with a workflow in them: only a workflow form makes such a job. */
export const isWorkflowJob = (s: JobSettings): boolean => s.recipeId === WORKFLOW_RECIPE_ID || s.workflow !== undefined

/** A rented card has only the model files of Studio's own recipes, and none of the nodes a workflow may ask for. */
export const WORKFLOW_NOT_RENTED = 'A workflow cannot run on a rented card. Run it on your own card.'

/** How long a need that could not be fully known is believed: a file that was being copied gets its size later. */
const UNSURE_MS = 30_000

export function createWorkflowRunner(store: SnapshotStore, facts: ServerFacts = createServerFacts(), now: () => number = Date.now): WorkflowRunner {
  /** The queue asks for every waiting job at every look: the answer stays while the job and the server's lists do. */
  const needs = new WeakMap<ApiGraph, Map<string, { info: object; index: ModelIndex | undefined; at: number; need: WorkflowNeed }>>()
  return {
    build(settings, jobId, pickId) {
      const w = settings.workflow
      if (!w) throw new Error('This job has lost its workflow. Run it again from the Workflows page.')
      return buildWorkflow(store.read(w.snapshot), w.values, jobId, pickId)
    },
    missing: (server, graph) => facts.missing(server, graph),
    async need(server, graph, sizeOf) {
      const [info, index] = await Promise.all([facts.info(server), facts.models(server)])
      let mine = needs.get(graph)
      if (!mine) needs.set(graph, (mine = new Map()))
      const id = server.config.id
      const hit = mine.get(id)
      if (hit && hit.info === info && hit.index === index && (hit.need.exclusive === undefined || now() - hit.at < UNSURE_MS)) return hit.need
      const need = await workflowNeed(graph, info, index, sizeOf)
      mine.set(id, { info, index, at: now(), need })
      return need
    }
  }
}
