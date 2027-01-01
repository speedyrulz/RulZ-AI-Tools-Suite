// What ends the command line early, each with the exit code of docs/commands.md.
import type { Why } from '@shared/commands'

export const EXIT = { fine: 0, no: 1, wrong: 2, unreachable: 3, interrupted: 130 } as const

/** A sentence for the person, and the exit code that goes with it. */
export class CliError extends Error {
  constructor(
    message: string,
    readonly code: number
  ) {
    super(message)
  }
}

/** The app said no, or a render failed. */
export class Refused extends CliError {
  constructor(
    message: string,
    /** Given when it is not about this one file alone. */
    readonly why?: Why
  ) {
    super(message, EXIT.no)
  }
}

/** The command was written wrong. */
export class WrittenWrong extends CliError {
  constructor(message: string) {
    super(message, EXIT.wrong)
  }
}

export class Unreachable extends CliError {
  constructor(message: string) {
    super(message, EXIT.unreachable)
  }
}

/** No app runs, and none was to be started. */
export class NotRunning extends Unreachable {
  constructor() {
    super('The app is not running.')
  }
}

/** The app went away before it answered. */
export class Lost extends Unreachable {
  constructor() {
    super('The app was closed before it answered.')
  }
}

/** Ctrl+C. 130 is what other programs answer then. */
export class Interrupted extends CliError {
  constructor() {
    super('Stopped waiting.', EXIT.interrupted)
  }
}
