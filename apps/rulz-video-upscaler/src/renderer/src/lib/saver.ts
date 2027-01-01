// Saves the project a moment after the last change, one save at a time and always the newest one.
import type { Answer, Project } from '@shared/types'

export class Saver {
  private waiting: Project | null = null
  private timer: ReturnType<typeof setTimeout> | null = null
  private running: Promise<void> | null = null
  private last: Answer = { ok: true, value: null }

  constructor(
    private readonly save: (project: Project) => Promise<Answer>,
    private readonly failed: (message: string) => void,
    private readonly delay = 300
  ) {}

  /** Something was changed that main does not have yet. */
  get dirty(): boolean {
    return this.waiting !== null || this.running !== null
  }

  /** The newest save did not work, so main has something older. */
  get lost(): boolean {
    return !this.last.ok
  }

  change(project: Project): void {
    this.waiting = project
    if (this.timer) clearTimeout(this.timer)
    this.timer = setTimeout(() => void this.flush(), this.delay)
  }

  /** Saves at once what is waiting. Resolves when main has everything, with how the newest save ended. */
  async flush(): Promise<Answer> {
    if (this.timer) clearTimeout(this.timer)
    this.timer = null
    while (this.running || this.waiting) {
      const project = this.waiting
      if (!this.running && project) {
        this.waiting = null
        this.running = this.save(project)
          .catch((): Answer => ({ ok: false, message: 'Your changes could not be saved. Close the app and open it again.' }))
          .then((answer) => {
            this.last = answer
            if (!answer.ok) this.failed(answer.message)
          })
          .finally(() => (this.running = null))
      }
      await this.running
    }
    return this.last
  }

  /** Forgets what is waiting: the project it belongs to is closed. */
  drop(): void {
    if (this.timer) clearTimeout(this.timer)
    this.timer = null
    this.waiting = null
  }
}
