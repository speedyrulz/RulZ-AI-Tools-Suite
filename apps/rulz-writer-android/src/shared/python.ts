// Python tool (0.78.0): the built-in run_python tool runs Python in a sandbox (Pyodide, Python compiled to WebAssembly,
// in a separate locked-down process): no files of this PC, no programs, no network. Off until switched on in Settings.

export interface PythonToolSettings {
  /** Offer the run_python tool to chats. */
  enabled: boolean
  /** The longest one run may take, in seconds (the model may ask for less). */
  timeoutSeconds: number
}

export const PYTHON_TIMEOUT_MIN = 5
export const PYTHON_TIMEOUT_MAX = 300
export const DEFAULT_PYTHON_SETTINGS: PythonToolSettings = { enabled: false, timeoutSeconds: 30 }

export const RUN_PYTHON_TOOL = 'rulz__run_python'
