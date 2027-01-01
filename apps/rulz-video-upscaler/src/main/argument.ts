// A project that was double-clicked in Explorer comes as an argument of the program. Whatever else stands there is ignored.
import { MINIMIZED } from './backgroundMode'
import { isFullPath } from './files'
import { isProject } from './projectFile'

/** The one project in a command line, or null. `own`: how many arguments start the app itself, 1 when it is installed. */
export function projectArgument(argv: readonly string[], own: number, platform?: string): string | null {
  // Chromium puts options of its own between them.
  const given = argv.filter((a) => !a.startsWith('-')).slice(own)
  const [path] = given
  return given.length === 1 && isFullPath(path, platform) && isProject(path) ? path : null
}

/** For app.relaunch, which would otherwise take the old command line and open its project once more. */
export const startArguments = (argv: readonly string[], own: number, project: string | null, minimized = false): string[] => [...argv.slice(1, own), ...(minimized ? [MINIMIZED] : []), ...(project ? [project] : [])]
