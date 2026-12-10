/**
 * The state machine behind useDraft (components/writing/common.tsx), free of React so its order of events can be tested.
 * `commit(text, began)` returns 'conflict' when the field changed on another screen; the project is reloaded BEFORE it
 * answers, so the new outside value arrives (`setValue`) while the commit is still running. The author's text must
 * survive that: while a commit runs, outside values do not replace the draft.
 */
export type DraftCommitFn = (v: string, began: string) => unknown

export class DraftCore {
  draft: string
  began: string
  value: string
  dirty = false
  conflict = false
  committing = false
  /** The last commit failed (not a conflict): the text is kept and still unsent. */
  failed = false
  /** A flush asked for while a commit ran: send the newer text as soon as it resolves. */
  private queued = false
  constructor(
    value: string,
    public commit: DraftCommitFn,
    private onChange: () => void
  ) {
    this.draft = value
    this.began = value
    this.value = value
  }

  /** The value of the field on the project changed (or was reloaded). */
  setValue(v: string): void {
    this.value = v
    if (!this.dirty && !this.committing && !this.conflict) {
      this.draft = v
      this.onChange()
    }
  }

  type(v: string): void {
    if (!this.dirty && !this.committing && !this.conflict) this.began = this.value
    this.draft = v
    this.dirty = true
    this.onChange()
  }

  /** Sends the draft. Resolves when the commit has finished. */
  async flush(): Promise<void> {
    if (!this.dirty || this.conflict) return
    if (this.committing) {
      this.queued = true
      return
    }
    const sent = this.draft
    this.dirty = false
    this.failed = false
    this.committing = true
    let result: unknown
    try {
      result = await this.commit(sent, this.began)
    } catch {
      result = 'error'
    }
    this.committing = false
    if (result === 'conflict') {
      // Keep exactly what the author had (and anything typed meanwhile); the outside value is shown through Use mine / Discard mine.
      this.draft = this.dirty ? this.draft : sent
      this.dirty = true
      this.conflict = true
    } else if (result === 'error') {
      // Nothing was written: keep the author's text, still unsent, so a later flush or the next edit tries again.
      this.draft = this.dirty ? this.draft : sent
      this.dirty = true
      this.failed = true
      this.queued = false
    } else if (!this.dirty) {
      this.draft = this.value
    }
    this.onChange()
    if (this.queued) {
      this.queued = false
      // The first commit went through, so the next one is based on what the project shows now.
      if (this.dirty && !this.conflict && !this.failed) {
        this.began = this.value
        await this.flush()
      }
    }
  }

  keepMine(): void {
    this.conflict = false
    this.began = this.value
    this.dirty = true
    this.onChange()
    void this.flush()
  }

  discardMine(): void {
    this.conflict = false
    this.dirty = false
    this.draft = this.value
    this.onChange()
  }
}
