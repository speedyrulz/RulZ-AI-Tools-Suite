# Keyboard Shortcuts

A shorter version of this list is shown under **Settings → Keyboard shortcuts**.

## Anywhere

| Shortcut | Action |
| --- | --- |
| **Ctrl+L** | Open (or close) the model picker |
| **Ctrl+N** | New chat (switches to the Chat page) |
| **Ctrl+E** | Eject all models |
| **Ctrl+B** | Show or hide the chat settings panel (on the Writing page: the side panel) |
| **Esc** | Stop what is being written; see [What Esc stops](#what-esc-stops) |
| **F12** or **Ctrl+Shift+I** | Open or close the developer tools (for debugging the app itself) |

## Pages

| Shortcut | Action |
| --- | --- |
| **Ctrl+1** | Chat |
| **Ctrl+2** | My Models |
| **Ctrl+3** | MCP Tools |
| **Ctrl+4** | Developer (local API server) |
| **Ctrl+5** | Settings |
| **Ctrl+6** | Reverse Engineering |
| **Ctrl+7** | Writing |
| **Ctrl+8** | Adventure |
| **Ctrl+9** | vast.ai |
| **Ctrl+0** | OpenRouter |

## Chat

| Shortcut | Action |
| --- | --- |
| **Enter** | Send the message; while a reply is being written, stop it and send your note now |
| **Ctrl+Enter** | While a reply is being written, send your note after the reply finishes |
| **Shift+Enter** | New line in the message box |
| **Ctrl+F** | Find in the open chat; **Enter** and **Shift+Enter** go to the next and previous match, **Esc** closes the bar (0.99.0+) |
| **↑ / ↓**, **Enter** or **Tab** | In the list of saved prompts that `/` opens: move through the prompts; Enter or Tab uses the selected one (0.72.0+) |
| **Ctrl+Shift+Space** | Start or stop dictation in the chat box or Writing's scene editor (0.81.0+) |
| **Ctrl+Enter** | In a [Compare](LLM-Suite-Chat#compare-two-models-side-by-side) session: send the prompt to both candidates (0.67.0+) |
| **1**, **2**, **3**, **S** | In a Compare session, once both replies are done: vote for A (1), B (2), a tie (3) or skip (S). Not while typing in a field |

## Models and lists

| Shortcut | Action |
| --- | --- |
| **↑ / ↓**, **Enter** | In the model picker's search box: move through the models; Enter loads the selected one |
| **↑ / ↓**, **Enter** | On My Models: move between model rows; Enter (or Space) opens the model's details (0.70.0+) |
| **← / →**, **Home**, **End** | In a row of tabs or options (Writing and Adventure side panels, Adventure option buttons): move to the previous, next, first or last one (0.70.0+) |

## Writing, Adventure and MCP Tools

| Shortcut | Action |
| --- | --- |
| **Ctrl+F** | Search in the scene editor on the Writing page |
| **Ctrl+Enter** | In the question box of a Writing [character interview](LLM-Suite-Writing-Mode#character-interview): send the question |
| **1**, **2**, **3**, **S** | In the blind [Writing benchmark](LLM-Suite-Writing-Mode#writing-benchmark): vote for output A (1), output B (2), a tie (3) or skip the pair (S). Not while typing in a field |
| **N** | In the Writing benchmark, after a vote: show the next pair, when there is one |
| **1** … **4** | On the Adventure page: take that choice (Shift writes it again as a new path); not while typing in a field. A line under the choices says so (0.70.0+) |
| **Ctrl+Enter** | In the New adventure dialog: start the adventure (0.70.0+) |
| **Ctrl+S** | Save, while editing `mcp.json` on the MCP Tools page |

## What Esc stops

- **Chat:** the reply in the chat on screen. It also cancels a running tool call and skips pending ones.
- **Writing (0.70.0+):** the running Writing action, also from the scene editor.
- **Adventure (0.70.0+):** the passage being written.
- **First in line:** an open dialog or menu, or a field you are editing, takes Esc first, and so does the chat's find bar (0.99.0+). In the tool approval question, Esc denies that call.
