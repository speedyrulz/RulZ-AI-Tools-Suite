// Places on disk that kept the name "RulZ Studio" when the app became "RulZ Render" (0.15.0), so that settings, jobs and
// pictures of an existing install are found again. No electron import: tests can load this file.
import { join } from 'node:path'

/** The old name of the app. The data folder in AppData (and ComfyUI's output subfolder) still carries it. */
export const OLD_FOLDER_NAME = 'RulZ Studio'
/** The current name of the app, used for a library folder made on a new install. */
export const NEW_FOLDER_NAME = 'RulZ Render'

/**
 * The folder for settings, jobs and the rest of the app's data: %APPDATA%\RulZ Studio, as before the rename (Electron would
 * derive %APPDATA%\RulZ Render from the new productName and start with empty settings). Undefined when the process was started
 * with --user-data-dir (tests do this): that choice keeps winning.
 */
export function dataFolder(appData: string, hasUserDataSwitch: boolean): string | undefined {
  return hasUserDataSwitch ? undefined : join(appData, OLD_FOLDER_NAME)
}

/**
 * The library folder a settings file without a library path starts with: <Pictures>\RulZ Studio when it exists (a library
 * made before the rename), else <Pictures>\RulZ Render. Existing users have their path in settings.json already; this
 * covers a damaged or deleted settings file.
 */
export function defaultLibraryFolder(pictures: string, exists: (path: string) => boolean): string {
  const old = join(pictures, OLD_FOLDER_NAME)
  return exists(old) ? old : join(pictures, NEW_FOLDER_NAME)
}
