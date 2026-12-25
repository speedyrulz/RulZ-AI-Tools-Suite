// Tool definitions sent to the model, argument parsing that forgives common mistakes, and plain
// step titles for the Steps panel.
import { hasPageActions, MAX_PAGE_ACTIONS, MAX_TYPE_TEXT, MAX_WAIT_STEP_SECONDS, PAGE_ACTION_KINDS, PAGE_KEYS } from './pageCheck'

const summaryParam = {
  type: 'string',
  description:
    'A few plain words for someone who does not code, with no technical terms, saying what this step does for them, e.g. "Creating the main window" or "Installing the pieces your app needs".'
}

const tool = (name: string, description: string, properties: Record<string, unknown>, required: string[]) => ({
  type: 'function' as const,
  function: { name, description, parameters: { type: 'object', properties, required } }
})

// Text holding a JSON list, like every other parameter (the app accepts a real list too).
const actionsParam = (thing: 'page' | 'app') => ({
  type: 'string',
  description:
    `Optional steps to try the ${thing} out: a JSON list of at most ${MAX_PAGE_ACTIONS} steps, run in order, stopping at the first that fails, e.g. ` +
    '[{"do": "type", "target": "New item", "text": "milk"}, {"do": "click", "target": "Add"}, {"do": "reload"}]. ' +
    `"do" is one of ${PAGE_ACTION_KINDS.join(', ')}. "target" is the button, link, field or list: its label as shown under "Buttons and fields" ` +
    '(like "Add to cart"), or a CSS selector; when several have the same label, add "#2" (the number from the list the report gives) or near "text next to it", ' +
    `like 'Delete near "milk"'. "text": for type, the text (up to ${MAX_TYPE_TEXT} characters; it replaces what the field holds); for select, the option's ` +
    `visible text or value; for press, one of ${PAGE_KEYS.join(', ')}. "seconds": for wait, 0 to ${MAX_WAIT_STEP_SECONDS}.`
})

export const TOOL_DEFS = [
  tool(
    'list_files',
    'List the files and folders in the project (or a folder inside it) with sizes. Folders end with "/". Installed and generated folders such as node_modules are shown but not opened.',
    {
      path: { type: 'string', description: 'Folder inside the project, e.g. "src". Leave out for the whole project.' },
      depth: { type: 'integer', description: 'How many folder levels to show, 1 to 4 (default 2).' }
    },
    []
  ),
  tool(
    'find_files',
    'Find files or folders in the project by name. The pattern is a wildcard like "*.js" or plain text found anywhere in the name; one with a "/" (like "src/*.js") is compared with the whole path. Case-insensitive.',
    {
      pattern: { type: 'string', description: 'Name pattern, e.g. "*.py", "main", "*.test.js".' },
      path: { type: 'string', description: 'Folder to search in. Leave out for the whole project.' }
    },
    ['pattern']
  ),
  tool(
    'search_text',
    'Search for text inside the project files (case-insensitive, plain text, not a regex). Returns file, line number and the line.',
    {
      query: { type: 'string', description: 'The text to find.' },
      path: { type: 'string', description: 'File or folder to search in. Leave out for the whole project.' },
      glob: { type: 'string', description: 'Only search files matching this, e.g. "*.js" or "src/**/*.ts".' }
    },
    ['query']
  ),
  tool(
    'read_file',
    'Read a text file in the project. Lines are shown with "N| " numbers in front, which are not part of the file. Reads up to 2000 lines at a time.',
    {
      path: { type: 'string', description: 'File path inside the project, e.g. "src/main.js".' },
      start_line: { type: 'integer', description: 'First line to read (default 1).' },
      end_line: { type: 'integer', description: 'Last line to read.' }
    },
    ['path']
  ),
  tool(
    'write_file',
    'Create a file or replace a whole file with new content. Folders are created as needed. For small changes to an existing file, use edit_file instead.',
    {
      path: { type: 'string', description: 'File path inside the project, e.g. "index.html" or "src/app.py".' },
      content: { type: 'string', description: 'The complete text of the file.' },
      summary: summaryParam
    },
    ['path', 'content', 'summary']
  ),
  tool(
    'edit_file',
    'Change part of an existing file: replaces old_text with new_text. old_text must match the file exactly (spaces included, line numbers excluded) and appear only once; include a few surrounding lines to make it unique.',
    {
      path: { type: 'string', description: 'File path inside the project.' },
      old_text: { type: 'string', description: 'The exact text to replace, copied from read_file without the "N| " prefixes.' },
      new_text: { type: 'string', description: 'The text to put in its place.' },
      summary: summaryParam
    },
    ['path', 'old_text', 'new_text', 'summary']
  ),
  tool(
    'delete_path',
    'Move a file or folder in the project to the Recycle Bin. The owner is always asked first.',
    {
      path: { type: 'string', description: 'File or folder path inside the project.' },
      summary: summaryParam
    },
    ['path', 'summary']
  ),
  tool(
    'run_command',
    'Run a PowerShell command in the project folder and wait for it to finish, e.g. "npm install", "npm test", "python -m venv .venv". ' +
      'Returns the exit code and output. Do not use it for apps or servers that keep running (use start_background_command). ' +
      'Commands cannot ask questions, so use non-interactive options (for example "-y").',
    {
      command: { type: 'string', description: 'The PowerShell command. Chain steps with ";".' },
      timeout_seconds: { type: 'integer', description: 'Time limit in seconds (default 600).' },
      summary: summaryParam
    },
    ['command', 'summary']
  ),
  tool(
    'start_background_command',
    'Start a command that keeps running (a desktop app, a web server, a watcher) without waiting for it. Returns an id such as "bg1". ' +
      'Then use check_background_command to read its output and see whether it started without errors, and stop_background_command when done.',
    {
      command: { type: 'string', description: 'The PowerShell command, e.g. "npm start".' },
      summary: summaryParam
    },
    ['command', 'summary']
  ),
  tool(
    'check_background_command',
    'Wait a few seconds, then show the new output of a background command and whether it is still running.',
    {
      id: { type: 'string', description: 'The id from start_background_command, e.g. "bg1".' },
      wait_seconds: { type: 'integer', description: 'Seconds to wait first, 0 to 60 (default 5).' }
    },
    ['id']
  ),
  tool(
    'stop_background_command',
    'Stop a background command (and everything it started).',
    { id: { type: 'string', description: 'The id, e.g. "bg1".' } },
    ['id']
  ),
  tool(
    'check_page',
    'Open a web page of the app in a hidden browser window, like the owner would see it, and report errors from its scripts, files that failed to load, ' +
      'and the text, buttons and fields it shows. Use it to check websites and web apps after every change: a local address for a running server ' +
      '(start it first with start_background_command), or an HTML file in the project. Only pages on this computer can be opened. ' +
      'To try the page out, add "actions": steps run in order in the same window (click, type, select, press a key, wait, reload), and the report says ' +
      'what each step did, any errors after it, and what changed on the page. Put all the steps for one check in ONE call: every call starts from a fresh page ' +
      'with its saved data cleared. Name buttons and fields by their labels from the report\'s "Buttons and fields" line (open the page once without actions to see them). ' +
      'Use "reload" to check that saved data is still there. Pop-ups (alert, confirm) are answered OK. While it tries the page out, the page\'s own requests that send data to the internet ' +
      '(fetch, forms, beacons, WebSockets, WebRTC) are blocked; pictures, styles and scripts from the web still load.',
    {
      page: { type: 'string', description: 'A local address like "http://localhost:5173", or an HTML file in the project like "index.html".' },
      wait_seconds: { type: 'integer', description: 'Seconds to let the page run after it loads, 0 to 30 (default 2).' },
      actions: actionsParam('page'),
      summary: summaryParam
    },
    ['page']
  ),
  tool(
    'set_plan',
    'Write or update your checklist for this task: the few steps you will take, in order, in plain words the owner can read (they see it next to the conversation). ' +
      'Send the whole list every time. Use it for tasks that need more than three or four steps: write it before you start, ' +
      'and send it again whenever you finish a step or the plan changes. Small tasks need no checklist.',
    {
      // Text, like every other parameter: small models get lists of objects wrong more often.
      steps: {
        type: 'string',
        description:
          'The whole checklist: three to eight steps in order, one per line, each a few plain words. Start every line with [x] for a finished step, ' +
          '[>] for the step you are on now, or [ ] for one you have not started. Example:\n[x] Build the main window\n[>] Add the buttons\n[ ] Check that it works'
      }
    },
    ['steps']
  ),
  tool(
    'ask_user',
    'Ask the owner a question and wait for the answer. Only for real choices that change what you build (for example two very different designs); otherwise pick a sensible default yourself.',
    { question: { type: 'string', description: 'The question, in plain words.' } },
    ['question']
  )
]

/**
 * Tries out the owner's desktop (Electron) app. Offered only while the project is one that can be started, in tasks
 * where somebody can answer: the owner is asked every time.
 */
export const CHECK_APP_TOOL = 'check_app'
export const CHECK_APP_DEF = tool(
  CHECK_APP_TOOL,
  "Try out this project's desktop app (Electron only): it opens the app's real window, runs your steps in it (click, type, select, press a key, wait, reload), closes the app, and reports " +
    'errors, what each step did, what changed, and the text, buttons and fields it shows. The app is built first when it needs that. Use it after changes to the app instead of ' +
    'start_background_command, and not for web pages (use check_page) or other programs. The app starts each time with an empty data folder, so saved data is gone in the next call: ' +
    'use "reload" to check that it is kept. The owner is asked every time, so put all the steps of one check in ONE call. Stop the app first if you started it yourself.',
  {
    actions: actionsParam('app'),
    window: { type: 'string', description: 'Optional: the window to use, by its number in the report ("2") or a part of its title. Default: the newest one that can be seen.' },
    wait_seconds: { type: 'integer', description: 'Seconds to let the app run after its window has loaded, 0 to 30 (default 2).' },
    summary: summaryParam
  },
  []
)

/**
 * The tools with the `screenshot` argument of check_page and check_app added. Offered only when the task's model can see pictures:
 * for any other model the argument is not in the schema or in the description at all.
 */
export function withScreenshotOption<T extends { function: { name: string; description: string; parameters: { properties: Record<string, unknown> } } }>(defs: T[]): T[] {
  return defs.map((d) =>
    d.function.name !== 'check_page' && d.function.name !== CHECK_APP_TOOL
      ? d
      : {
          ...d,
          function: {
            ...d.function,
            description:
              d.function.description +
              ' With "screenshot": true it also brings back a picture ' +
              `of the ${d.function.name === CHECK_APP_TOOL ? 'window' : 'page'} as it looks after the steps, so you can judge its layout, spacing and colours; ` +
              'ask for one after a visible change, not on every call.',
            parameters: {
              ...d.function.parameters,
              properties: {
                ...d.function.parameters.properties,
                screenshot: { type: 'boolean', description: `true to get a screenshot of the ${d.function.name === CHECK_APP_TOOL ? 'window' : 'page'} (taken after the steps). Default: no screenshot.` }
              }
            }
          }
        }
  )
}

/** Reads a PDF in the project, or one the owner attached. Offered when PDF reading is set up, never in practice tasks. */
export const PDF_TOOL = 'read_pdf'
export const PDF_TOOL_DEF = tool(
  PDF_TOOL,
  'Read the text of a PDF (text only, no OCR). Pages come as "--- Page N ---"; long PDFs are read in parts, and the result says what to ask for next. ' +
    'Use query to find which pages mention something.',
  {
    path: { type: 'string', description: 'PDF path inside the project, e.g. "docs/manual.pdf", or "attachment:<id>" for a PDF the owner attached (the ids are listed in your instructions and in the message).' },
    pages: { type: 'string', description: 'Pages to read or search: "3", "2-5" or "1,4-6". Default: from page 1.' },
    query: { type: 'string', description: 'Plain text to search for (not case-sensitive). Returns page numbers with short snippets instead of pages.' },
    offset: { type: 'integer', description: 'For a very long page: the character of the first page to continue from, as the previous result says.' }
  },
  ['path']
)

/**
 * Loads one of RulZ LLM Suite's RE skills (a written method). Offered only in RE tasks that have skills; it only
 * returns text, so it never asks for approval.
 */
export const SKILL_TOOL = 'load_skill'
export const SKILL_TOOL_DEF = tool(
  SKILL_TOOL,
  'Load a skill: a written method for a kind of reverse-engineering work, with ready-made prompt templates. Returns the skill\'s text. The skills there are, and when to use them, are listed in your instructions.',
  { name: { type: 'string', description: 'The skill\'s name exactly as it is written in the list in your instructions.' } },
  ['name']
)

/**
 * Saves a check the app runs again by itself after later tasks ("Keep what works working"). Offered only in normal
 * coding tasks (not in Check my app, Share my app, how-to-run, reverse-engineering, practice or batch tasks).
 */
export const SAVE_CHECK_TOOL = 'save_check'
export const SAVE_CHECK_DEF = tool(
  SAVE_CHECK_TOOL,
  'Save a short check of a feature that works now, so the app runs it again by itself after every later task that changes files and tells the owner ' +
    'when it breaks. Use it once you have seen the feature work with check_page and its actions. The check is run once right away and saved only if it passes; ' +
    'otherwise the report says why, so you can fix the check (or the app). Rules: one feature per check; write checks that still pass when run again, because ' +
    'the app\'s saved data on its server is NOT reset between runs (expect "milk" to appear, not "the list has exactly 1 item"); the page\'s own storage in the browser ' +
    'starts empty each time. For a local address, keep the app running while you save the check; later the app starts it itself with the Run my app command. ' +
    'When the owner asks for a change that makes a saved check wrong, save a new check with "replaces" set to the old check\'s id: that retires the old one.',
  {
    name: { type: 'string', description: 'A few plain words for the feature, for the owner, e.g. "Adding an item to the list".' },
    page: { type: 'string', description: 'A local address of the running app, like "http://localhost:5173/cart", or an HTML file in the project, like "index.html".' },
    actions: {
      type: 'string',
      description: 'The steps, exactly like check_page\'s "actions": a JSON list of 1 to 20 steps, e.g. [{"do": "type", "target": "New item", "text": "milk"}, {"do": "click", "target": "Add"}].'
    },
    expect_text: { type: 'string', description: 'A JSON list of 1 to 10 texts that must be on the page after the steps, e.g. ["milk"]. Having no errors in the page is always expected too.' },
    expect_absent: { type: 'string', description: 'Optional: a JSON list of texts that must NOT be on the page after the steps, e.g. ["Something went wrong"].' },
    replaces: { type: 'string', description: 'Optional: the id of a saved check this one replaces (because the owner asked for a change); the old one is retired.' },
    summary: summaryParam
  },
  ['name', 'page', 'actions', 'expect_text', 'summary']
)

export const TOOL_NAMES = new Set([...TOOL_DEFS.map((t) => t.function.name), PDF_TOOL, SKILL_TOOL, SAVE_CHECK_TOOL, CHECK_APP_TOOL])

/**
 * Offered only when tool servers are set up in RulZ LLM Suite: the model finds and loads their
 * tools itself, so only the descriptions it needs take up context.
 */
export const EXTRA_TOOL_DEFS = [
  tool(
    'find_tools',
    'Search the extra tools from the tool servers set up in RulZ LLM Suite (for example REA for reverse engineering) by keywords. ' +
      'Returns matching tool names with one-line descriptions. Load the ones you need with load_tools before calling them.',
    {
      query: { type: 'string', description: 'Keywords for what you need, e.g. "decompile function" or "inspect electron app".' },
      limit: { type: 'integer', description: 'Most results to return (default 10).' }
    },
    ['query']
  ),
  tool(
    'load_tools',
    'Load extra tools found with find_tools so you can call them from your next step. Load only what the current step needs: ' +
      'each loaded tool takes up space, and the oldest ones are unloaded when there is too little room.',
    { names: { type: 'array', items: { type: 'string' }, description: 'Tool names from find_tools, e.g. ["rea__open_binary"].' } },
    ['names']
  )
]

export const EXTRA_TOOL_NAMES = new Set(EXTRA_TOOL_DEFS.map((t) => t.function.name))

const INTEGER_ARGS = new Set(['depth', 'start_line', 'end_line', 'timeout_seconds', 'wait_seconds', 'offset'])

/**
 * Parses tool-call arguments. Accepts strict JSON, then Python-style dicts; coerces numbers given
 * as text and joins lists given where a single path or text is expected.
 */
export function parseToolArgs(raw: string): { args: Record<string, unknown> } | { error: string } {
  const text = (raw ?? '').trim()
  let parsed: unknown = {}
  if (text) {
    try {
      parsed = JSON.parse(text)
    } catch {
      try {
        parsed = JSON.parse(pythonToJson(text))
      } catch {
        return { error: `The arguments were not valid JSON: ${text.slice(0, 200)}` }
      }
    }
  }
  if (typeof parsed === 'string') {
    try {
      parsed = JSON.parse(parsed)
    } catch {
      return { error: 'The arguments must be a JSON object, like {"path": "index.html"}.' }
    }
  }
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    return { error: 'The arguments must be a JSON object, like {"path": "index.html"}.' }
  }
  const args: Record<string, unknown> = {}
  for (const [k, v] of Object.entries(parsed as Record<string, unknown>)) {
    if (INTEGER_ARGS.has(k) && typeof v === 'string' && v.trim() !== '' && Number.isFinite(Number(v))) args[k] = Number(v)
    else if (Array.isArray(v) && ['path', 'command', 'pattern', 'query', 'question'].includes(k)) {
      args[k] = k === 'command' ? v.map(String).join('; ') : String(v[0] ?? '')
    } else args[k] = v
  }
  return { args }
}

/** Converts a Python-style literal ({'a': True}) to JSON, leaving quoted text alone. */
function pythonToJson(text: string): string {
  let out = ''
  let i = 0
  while (i < text.length) {
    const ch = text[i]
    if (ch === "'" || ch === '"') {
      let j = i + 1
      let body = ''
      while (j < text.length && text[j] !== ch) {
        if (text[j] === '\\' && j + 1 < text.length) {
          body += text[j] + text[j + 1]
          j += 2
        } else body += text[j++]
      }
      const unescaped = ch === "'" ? body.replace(/\\'/g, "'").replace(/"/g, '\\"') : body
      out += `"${unescaped}"`
      i = j + 1
      continue
    }
    const word = text.slice(i).match(/^(True|False|None)\b/)
    if (word) {
      out += word[1] === 'True' ? 'true' : word[1] === 'False' ? 'false' : 'null'
      i += word[1].length
      continue
    }
    out += ch
    i++
  }
  return out
}

const base = (p: unknown): string => (typeof p === 'string' && p ? (p.split(/[\\/]/).filter(Boolean).pop() ?? p) : 'the project')

/** Plain description of a command when the model gave no summary. */
export function describeCommand(command: string): string {
  const c = command.toLowerCase()
  if (/\b(npm|pnpm|yarn)\s+(i|install|ci|add)\b|\bpip3?\s+install\b|-m\s+pip\s+install/.test(c)) return 'Installing the pieces your app needs'
  if (/\b-m\s+venv\b/.test(c)) return 'Setting up a private Python folder for this app'
  if (/\b(npm|pnpm|yarn)\s+(run\s+)?test\b|\bpytest\b|\bvitest\b|\bjest\b/.test(c)) return 'Running the tests'
  if (/\b(npm|pnpm|yarn)\s+(run\s+)?build\b/.test(c)) return 'Building the app'
  if (/\b(npm|pnpm|yarn)\s+(start|run\s+(dev|start))\b|\belectron\s/.test(c)) return 'Starting your app'
  const py = c.match(/\bpython3?(?:\.exe)?\s+([\w./\\-]+\.py)/)
  if (py) return `Running ${base(py[1])}`
  const node = c.match(/\bnode\s+([\w./\\-]+\.m?js)/)
  if (node) return `Running ${base(node[1])}`
  if (/\bgit\s/.test(c)) return 'Working with version history'
  if (/^\s*(mkdir|new-item)\b/.test(c)) return 'Creating a folder'
  if (/\b--version\b|\bget-command\b|\bwhere(\.exe)?\s/.test(c)) return 'Checking what is installed'
  return 'Running a command'
}

/** Plain-language title for a step. */
export function describeStep(name: string, args: Record<string, unknown>): string {
  const summary = typeof args.summary === 'string' ? args.summary.trim().replace(/\.$/, '') : ''
  if (summary && summary.length <= 120) return summary
  switch (name) {
    case 'list_files':
      return args.path ? `Looking inside ${base(args.path)}` : 'Looking at the project files'
    case 'find_files':
      return `Looking for ${String(args.pattern ?? 'files')}`
    case 'search_text':
      return `Searching for "${String(args.query ?? '').slice(0, 40)}"`
    case 'read_file':
      return `Reading ${base(args.path)}`
    case 'read_pdf': {
      const what = typeof args.path === 'string' && args.path.startsWith('attachment:') ? 'an attached PDF' : base(args.path)
      return typeof args.query === 'string' && args.query.trim() ? `Searching ${what} for "${args.query.trim().slice(0, 40)}"` : `Reading ${what}`
    }
    case 'load_skill':
      return typeof args.name === 'string' && args.name.trim() ? `Loading the skill "${args.name.trim().slice(0, 64)}"` : 'Loading a skill'
    case 'write_file':
      return `Writing ${base(args.path)}`
    case 'edit_file':
      return `Changing ${base(args.path)}`
    case 'delete_path':
      return `Deleting ${base(args.path)}`
    case 'run_command':
      return describeCommand(String(args.command ?? ''))
    case 'start_background_command':
      return describeCommand(String(args.command ?? '')).replace(/^Running a command$/, 'Starting a program')
    case 'check_background_command':
      return 'Checking how it is going'
    case 'stop_background_command':
      return 'Stopping the program'
    case 'check_page':
      // The same rule as the approval: valid steps make it a try-out ("[]" or blank text is a look).
      return hasPageActions(args) ? 'Trying out the page' : 'Looking at the page'
    case 'check_app':
      return hasPageActions(args) ? 'Trying out your app' : 'Looking at your app'
    case 'save_check':
      return typeof args.name === 'string' && args.name.trim() ? `Saving a check: ${args.name.trim().slice(0, 60)}` : 'Saving a check for later'
    case 'ask_user':
      return 'Asking you a question'
    case 'set_plan':
      return 'Updating my checklist'
    case 'find_tools':
      return `Looking for tools: "${String(args.query ?? '').slice(0, 40)}"`
    case 'load_tools':
      return 'Getting tools ready'
    default: {
      // A tool from a tool server, e.g. "rea__procedure_pseudo_code" → "Using REA: procedure pseudo code".
      const m = /^(.+?)__(.+)$/.exec(name)
      return m ? `Using ${serverLabel(m[1])}: ${m[2].replace(/_/g, ' ')}` : name
    }
  }
}

/** Short server names read better in capitals ("rea" → "REA"). */
export const serverLabel = (server: string): string => (server.length <= 4 ? server.toUpperCase() : server)
