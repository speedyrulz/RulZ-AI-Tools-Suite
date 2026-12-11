// The last Planning and Writing model pair a guided story used (0.61.0, guided-writing-design.md 11.4 "Models").
// A new guided story starts from it. It is an app setting (settings.guidedModels), so it is the same for the window and
// the phone. '' in the setting = none.

export interface LastModelsSettings {
  get(): { planModelId: string; writingModelId: string }
  set(next: { planModelId: string; writingModelId: string }): Promise<void>
}

export interface ModelPair {
  planModelId: string | null
  writingModelId: string | null
}

export class LastGuidedModels {
  constructor(
    private readonly settings: LastModelsSettings,
    /** Whether a model id is still in the model library; ids that are not are dropped. */
    private readonly known: (modelId: string) => boolean
  ) {}

  /** The latest pair noted or remembered in this run, kept in memory so it is visible before the disk write finishes. */
  private latest: { planModelId: string; writingModelId: string } | null = null

  /** The remembered pair (the latest in-memory one, else the setting), without ids that are no longer in the model library. */
  pair(): ModelPair {
    const s = this.latest ?? this.settings.get()
    const ok = (id: string): string | null => (typeof id === 'string' && id !== '' && this.known(id) ? id : null)
    return { planModelId: ok(s.planModelId), writingModelId: ok(s.writingModelId) }
  }

  /** The Writing model last remembered, or null (for a change that must not rewrite the setting when nothing changes). */
  writingModelId(): string {
    return this.settings.get().writingModelId
  }

  private queue: Promise<unknown> = Promise.resolve()

  /**
   * Remembers the pair a job used: both halves come from that story (null = none chosen, stored as ''), so there is
   * nothing to merge with another story's half. A Planning model equal to the Writing model is remembered as none.
   * Calls take turns, so overlapping updates cannot lose one.
   */
  remember(next: { planModelId: string | null; writingModelId: string | null }): Promise<void> {
    // Normalised and kept in memory at once, before the queue turn.
    const writingModelId = next.writingModelId ?? ''
    let planModelId = next.planModelId ?? ''
    if (planModelId !== '' && planModelId === writingModelId) planModelId = ''
    this.latest = { planModelId, writingModelId }
    const run = this.queue.catch(() => undefined).then(async () => {
      const old = this.settings.get()
      if (planModelId === old.planModelId && writingModelId === old.writingModelId) return
      await this.settings.set({ planModelId, writingModelId })
    })
    this.queue = run
    return run
  }
  /**
   * A guided job runs with this pair (read from the story and project the job runs with): remember it as the last pair
   * used. Entered into the queue at once, with the values in hand and no await before, so the order follows the jobs'
   * order. Fire and forget: it never fails or delays the job.
   */
  note(pair: { planModelId: string | null; writingModelId: string | null }): void {
    try {
      void this.remember(pair).catch((e) => console.warn('Guided: the last model pair was not saved:', e instanceof Error ? e.message : e))
    } catch {
      // Remembering is a side job.
    }
  }
  /** The remembered Writing model for a project that has none (null when the project has one: it is never replaced). */
  writingToFill(snapshot: ModelPair, projectModelId: string | null): string | null {
    return projectModelId === null ? snapshot.writingModelId : null
  }

  /**
   * The remembered Planning model for a new story, decided AFTER the project's Writing model is read fresh: only when
   * the request did not give the key (`given` undefined; null or any value is the caller's own choice), the project has
   * a Writing model to go with it, and the remembered one differs from that model and is still in the library.
   */
  planToFill(snapshot: ModelPair, given: unknown, writingModelId: string | null): string | null {
    if (given !== undefined || writingModelId === null) return null
    const plan = snapshot.planModelId
    return plan !== null && plan !== writingModelId ? plan : null
  }
}