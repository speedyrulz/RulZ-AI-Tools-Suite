// Typed errors the services throw when the job queue has to tell two kinds of refusal apart without reading texts.
// The texts stay the same as before; only the class is new.

/** A start was refused because something else is running or starting. The queue waits and tries again; it is never a
 *  failure of the job. */
export class BusyError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'BusyError'
  }
}

/** A start was refused because of where the job would go (no reachable server, a shared queue that was not accepted).
 *  The queue keeps the job waiting and pauses; it is not a failure of the job. */
export class TargetError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'TargetError'
  }
}

/** The job was sent, but whether the server took it is not known. The queue ends the job instead of keeping it waiting:
 *  a second start could run it twice. */
export class MaybeStartedError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'MaybeStartedError'
  }
}
