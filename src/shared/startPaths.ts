import type { HomeFilter } from './arrange'
import type { AppView } from './types'

export interface StartStep {
  /** A catalog id. */
  id: string
  /** What the app does in this path, two or three words. */
  role: string
}

export interface StartPath {
  id: string
  title: string
  line: string
  steps: StartStep[]
}

/** The ways to start that the home page suggests while nothing is installed. */
export const START_PATHS: StartPath[] = [
  {
    id: 'lora',
    title: 'Train a LoRA',
    line: 'Collect images, clean them up, caption them, then train.',
    steps: [
      { id: 'rulz-image-crawler', role: 'Collect images' },
      { id: 'image-preparer', role: 'Clean and crop' },
      { id: 'training-captioner', role: 'Write captions' },
      { id: 'rulz-trainer', role: 'Train the LoRA' }
    ]
  },
  {
    id: 'llm',
    title: 'Chat with a local model',
    line: 'Run a model on your own PC, then let it build apps for you.',
    steps: [
      { id: 'llm-suite', role: 'Run and chat' },
      { id: 'coding-agent', role: 'Build apps' }
    ]
  },
  {
    id: 'comfyui',
    title: 'Work with ComfyUI',
    line: 'Start your ComfyUI servers, then merge and compare models.',
    steps: [
      { id: 'comfyui-launcher', role: 'Start servers' },
      { id: 'model-merger', role: 'Merge and compare' }
    ]
  }
]

export interface StartPathRow {
  path: StartPath
  steps: { view: AppView; role: string }[]
}

/** The paths with their apps' views. A step whose app is not in `apps` is left out; a path left with fewer than two steps is dropped. */
export function startPathRows(apps: AppView[]): StartPathRow[] {
  const rows: StartPathRow[] = []
  for (const path of START_PATHS) {
    const steps: StartPathRow['steps'] = []
    for (const step of path.steps) {
      const view = apps.find((v) => v.app.id === step.id)
      if (view) steps.push({ view, role: step.role })
    }
    if (steps.length >= 2) rows.push({ path, steps })
  }
  return rows
}

/** Whether the home page shows the start-here panel: there are apps, none is installed, the filter is 'all' and the search text is blank. */
export function showStartHere(apps: AppView[], filter: HomeFilter, query: string): boolean {
  return apps.length > 0 && apps.every((v) => v.installed === null) && filter === 'all' && query.trim() === ''
}
