# MCP Tools

[MCP](https://modelcontextprotocol.io) (Model Context Protocol) lets a model use tools: read files, search the web, query a database or reverse-engineer a binary, depending on the server. The **MCP Tools** page (Ctrl+3) connects RulZ to MCP servers and decides how their tools reach the model.

![The MCP Tools page with the built-in rulz tools and the mcp.json editor](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/llm-suite/screenshots/05-mcp-tools.png)

> **Security.** An MCP server is a program that runs with your user account's permissions (or a remote service you give access to). Only add servers you trust.
>
> Tool results are text the model reads, so treat what comes back as untrusted, especially from servers that fetch web pages or open files you did not write.

## Adding servers

Add MCP servers in `mcp.json` (the same format LM Studio and Cursor use), right on the MCP Tools page. Servers started with `npx`, `uvx` and similar need Node.js or uv installed.

<details>
<summary>More details</summary>

Servers are configured in `mcp.json`, in the same `mcpServers` format LM Studio and Cursor use. Edit it in the panel on the right of the MCP Tools page and press **Save & reconnect** (or Ctrl+S).

The file lives in your [data folder](LLM-Suite-Settings-and-Data#where-your-data-is-stored), so you can also edit it with any editor.

**Add example** inserts a ready-made entry: **Filesystem**, **Memory**, **Fetch web pages** (needs uv) or **Remote server (HTTP)**. A server is either a local program (`command`) or a remote one (`url`):

```json
{
  "mcpServers": {
    "filesystem": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "C:\\path\\to\\folder"]
    },
    "remote": {
      "url": "https://example.com/mcp",
      "headers": { "Authorization": "Bearer YOUR_TOKEN" }
    }
  }
}
```

| Field | Meaning |
| --- | --- |
| `command`, `args` | The program to start and its arguments (stdio servers). |
| `env` | Extra environment variables for that program, such as API keys or paths. |
| `cwd` | Working folder for the program. |
| `url`, `headers` | A remote server using streamable HTTP, and any headers it needs. |
| `disabled` | Set to `true` to keep an entry without connecting. |

RulZ adds the usual launcher locations (`C:\Program Files\nodejs`, `%APPDATA%\npm`, `~\.local\bin`, `~\.cargo\bin`) to the PATH it gives the servers, since an app started from Explorer doesn't always see them.

Each server card shows its state (connecting, connected, error or disabled), the tools it offers and a **Log** with the server's own error output.

| Button | What it does |
| --- | --- |
| **Reconnect** (on the card) | Connects that server again. Use it after fixing a problem. |
| **Reconnect all** (top of the page) | Reads `mcp.json` from disk again. Use it after editing the file in another editor. |
| **Revert** | Throws away unsaved changes in the panel. |

</details>

## Built-in file tools

A built-in **rulz** server with read-only tools to list folders, find files, search the text inside files and read PDFs.

<details>
<summary>More details</summary>

Besides your own servers, the page always shows a built-in server called **rulz** with four read-only file tools:

| Tool | What it does |
| --- | --- |
| `list_directory` | Lists a folder's files and subfolders with sizes, up to three levels deep. |
| `find_files` | Finds files or folders by name under a folder, using a wildcard such as `*.exe` or plain text. |
| `grep` | Searches the text inside files under a folder (or in one file), like grep: plain text or a regular expression, an optional file filter such as `*.js`, and context lines (0.50.0+). See [Searching inside files](#searching-inside-files-0500). |
| `read_pdf` | Reads the text of a PDF, or searches it. See [Reading PDFs](#reading-pdfs). |

The card also lists tools that are not offered everywhere:

- `write_file` and `read_file` are only offered in [clone sessions](LLM-Suite-Reverse-Engineering#cloning-a-program), where they work inside the session's output folder; ordinary chats never get them.
- `load_skill` is only offered in Reverse Engineering sessions with [skills](LLM-Suite-Reverse-Engineering#skills) on.
- `rank_functions` is only offered in Reverse Engineering sessions with [function triage](LLM-Suite-Reverse-Engineering#function-triage) on (0.111.0+).
- `web_search`, `fetch_url` and `run_python` are off until you switch them on. See [Web search and fetch](#web-search-and-fetch-0770) and [Python](#python-0780).

The name `rulz` is reserved, so a server of that name in `mcp.json` shows an error.

`list_directory` and `find_files` let the model find exact paths before it uses other tools. For example, given only `C:\Program Files\Some App`, it can look inside and pass the program's `.exe` to [REA](https://github.com/morluto/rea) instead of guessing the name. They show names and sizes only: they can't read or change files.

**What applies to all four**

- They work anywhere your Windows account can read, and take absolute paths (`%VARIABLES%` such as `%ProgramData%` are expanded).
- They ask for approval like any other tool.
- Network paths (`\\server\share`) are refused, so a tool call can't make Windows send your sign-in to another computer.
- In on-demand mode they stay loaded, since they are small. Switch them off on their card if you don't want them.

</details>

### Searching inside files (0.50.0+)

`grep` finds text inside files under a folder and returns the matching lines.

<details>
<summary>More details</summary>

- **Result:** matching lines as `file:line: text`, with paths relative to the folder searched.
- **Upper and lower case** make no difference unless the model asks.
- **Very long lines**, such as a minified JavaScript bundle: every match is listed with its column (`file:line:column: text`), cut to about 300 characters around it.
- **Skipped:** binary files (the model is told to use REA's string search for those), files over 20 MB, `.git` folders and links. UTF-16 text files are read.
- **When it stops:** at 100 matching lines by default (500 at most), after 15 seconds, or after reading 500 MB. It says why.
- It runs in its own thread with a 20-second limit, so a slow regular expression can't freeze the app.

A path that goes through a link or a short 8.3 name is refused, and the answer names the real path to search instead, so approval always sees where the search really goes.

**In Reverse Engineering sessions with auto-approve on**

- `grep` runs without asking only inside the target's folder and a clone session's output folder.
- If the target sits straight in a drive root, your user folder, or its Desktop, Downloads, Documents or OneDrive folders, only the target file itself counts.
- Anywhere else it asks, and an unattended batch run refuses it.
- Practice sessions never get it, so their recorded data stays comparable.

</details>

### Reading PDFs

`read_pdf` reads chosen pages of a PDF, or searches it for text.

<details>
<summary>More details</summary>

`read_pdf` (since 0.32.0) takes the PDF's path and, optionally:

| Option | What it does |
| --- | --- |
| `pages` | Pages to read, such as `3`, `2-5` or `1,4-6`. Without it, reading starts at page 1. |
| `query` | Searches for plain text and returns the pages it is on, with short snippets. |
| `offset` | Continues inside a very long page. |

- A result holds about 20,000 characters and ends with what to ask for next.
- Only real text is read: a scanned page is reported as having no readable text (no OCR), and password-protected PDFs can't be read.
- Files can be up to 200 MB and 100,000 pages (since 0.32.1), and a read is stopped after 60 seconds.

**Approval.** Since it reads what is in a file, `read_pdf` always follows your approval settings. Reverse Engineering sessions don't run it unasked like their other read-only tools, and practice sessions don't get it at all.

**On a rental.** With a model on a [vast.ai rental](LLM-Suite-vast-ai), the PDF is read on this PC and its text is sent to the rented machine as part of the chat.

</details>

### Web search and fetch (0.77.0)

Two built-in tools let a model look things up on the internet. They are **off** until you switch on **Let models search the web and read pages** in **Settings ▸ Web tools** (and tools must be on in the chat).

- `web_search` searches with **DuckDuckGo** (no key), the **Brave Search API** (your key, saved encrypted on this PC) or **your own SearXNG** (its JSON output must be switched on). **Test search** in Settings runs one search.
- `fetch_url` reads a page as plain text, in parts for long pages. A larger page than 3 MB is read up to there, and the last part says it was cut off (0.115.0).
- `fetch_url` refuses addresses on this PC or the local network, also when a name resolves to one or a page redirects there, unless you switch on **Let fetch_url open addresses on this PC or the local network**.
- `fetch_url` reads one page for at most 60 seconds; a page that is still sending then is cut off there (0.95.11).

Each call asks first unless you marked the tool **always allow**. RE auto-approve never covers them, and practice runs never get them.

### Python (0.78.0)

The built-in `run_python` tool lets a model run Python 3 for exact arithmetic, dates, data wrangling or checking an idea. It is **off** until you switch on **Let models run Python** in **Settings ▸ Python tool**.

The code runs in **Pyodide** (Python compiled to WebAssembly, standard library only) inside a separate process with Node's permission model:

- It sees **no files of your PC**. Files it writes exist only during that call.
- It **cannot start programs** and has **no network**.
- Each call starts fresh and is stopped at the **time limit** you set (30 seconds by default, 5 to 300).
- Since 0.108.1 the app keeps the next such process ready for 5 minutes after a call (about 170 MB of memory), so the next call does not wait for Python to load. A process is never used for two calls.

The model gets what the code printed, the value of its last line, and any error. Each call asks first unless you marked the tool **always allow**; RE auto-approve never covers it, and practice runs never get it.

### Calculator

If Python 3.8 or later is installed, the page also shows a **calc** server: the calculator the [Reverse Engineering](LLM-Suite-Reverse-Engineering) mode uses for exact arithmetic. A server named `calc` in your `mcp.json` takes its place.

One calculation stops after 60 seconds, 200,000 loop steps or 5,000,000 list-comprehension rounds (the time and list limits are from 0.95.11), so a runaway one can't block the calculator.

*(0.107.0)* It also has `sorted`, `pow`, `any`, `all` and generators such as `sum(ord(c) for c in s)`:

- Use `pow(a, b)` for powers; `**` is refused. `pow(a, b, m)` takes numbers of up to 4096 bits, enough for RSA.
- A step that would take minutes on its own gives an error instead, such as sorting very long texts.
- Numbers of more than 4300 digits are only written with `hex()` or `bin()`.
- The calculator uses at most 1 GB of memory.
- Results wider than 64 bits are shown with all their hex digits. Before, only the last 16 were.

## Approving tool calls

Every tool call asks first. You can deny it, allow it once, or always allow that tool.

The switch **Ask before running a tool** turns approval off entirely, which is only a good idea for servers and tools you fully trust.

<details>
<summary>More details</summary>

By default, **every tool call asks first**. The dialog shows the arguments and offers:

- **Deny** — the model is told you declined.
- **Allow once**.
- **Always allow this tool** — skips the question for that tool from now on.

**Good to know**

- Tools you always allow are listed on the MCP Tools page under **Always allowed**; click one to require approval again.
- Stopping a reply (Esc or the stop button) during the tool phase cancels the call that is running and skips the rest.
- The approval question shows on every page, so a chat working in the background can still ask; pressing Esc in it denies just that call.

Calls and results appear in the chat as expandable blocks with the arguments and the full result.

</details>

## Choosing which tools the model sees

Each tool has an on/off switch, and each server has **Enable all** and **Disable all** buttons (plus a filter box when it offers more than eight tools).

Every enabled tool's description is normally sent to the model with **every message**, so many tools can use a lot of context. The page shows the estimated cost per server and in total.

### Tool loading modes

With many tools, **On demand** sends the model only a short catalog and lets it load the tools it needs, to save context.

<details>
<summary>More details</summary>

**Tool loading** (on the MCP Tools page) has three settings:

- **All enabled tools** — every enabled tool is described to the model in every message.
- **On demand** — the model gets only a short catalog of tool names plus three built-in tools: `rulz_search_tools`, `rulz_load_tools` and `rulz_unload_tools`. It searches for what it needs and **loads those tools**; only loaded tools' full descriptions are sent.
- **Auto** (default) — uses *all* while the enabled tools fit the **tool budget** (default 6,000 tokens), and *on demand* beyond it.

In on-demand mode the loaded tools are kept **per chat** and shown in the chat sidebar, where you can unload them. Calling a tool also keeps it loaded.

**What happens when the model loads a tool (0.84.0).** For models run by llama-server, the description of a tool the model loads is put in the **result of the load call**, at the end of the chat, and the start of the chat does not change.

- **Why:** llama-server can only reuse what it has already read while the text before it stays the same. A new tool in the list at the start used to make it read the whole chat again, which took 10 to 34 seconds on long Qwen4 chats (measured on an RTX 5060 Ti with an RTX 4060 Ti; now 4 seconds or less).
- **What the model is told:** tools it loads later are described in the load result and can be called by name from then on. If it asks for a tool that is already loaded, it is told so and nothing is added.

**The tool budget and long chats**

- The **tool budget** now covers only the tools listed at the start of the chat. Tools described in the chat do not count toward it, and loading a tool never unloads another one. The Tools panel shows how many loaded tools are described in the chat and left out of that count.
- If the chat gets so long that the part describing a tool is cut out to make room, the tool goes back to the list at the start, so the model can still call it. The model reads the chat again when this happens.
- If that list then exceeds the tool budget, the least recently used tools are left out until the model loads or calls them again.
- If a tool the model calls was never loaded, it joins the list at the start, as before, and the least recently used tools in that list are unloaded when it is over the budget.
- If the llama-server in use cannot print a tool list that differs from the one it accepts calls for, the app puts every loaded tool in the list at the start, as in 0.83.0 and earlier.
- **OpenRouter** models work as before: a loaded tool is added to the list in the next request, and the least recently used tools are unloaded when loading more would exceed the budget; the model is told which.

**Very large servers.** This is what makes them practical on a small context window. For example, the [REA](https://github.com/morluto/rea) reverse-engineering server offers 207 tools. Sending all their descriptions takes over 200,000 tokens, but in on-demand mode a model on a 16K context can load just the four it needs for a task.

If the enabled tools alone would take more than **60% of the model's context**, the chat stops with a message telling you to switch to on-demand loading, disable some tools, or load the model with a larger context.

</details>

### Shortening old tool results

Tool results can be large. With **Shorten older tool results** (on by default), once you send a new message, results from **earlier turns** are sent to the model as just their beginning and end. A note says how much was left out and that it can run the tool again. The chat itself still shows every result in full.

**Keep recent results in full** (default 3) sets how many of the latest results in the turn still in progress always stay complete, so a multi-step task isn't cut short. Results under 800 characters are never shortened.

<details>
<summary>How shortening works during a turn (0.82.0)</summary>

In the turn still in progress, old results are shortened **in batches**: they stay complete until shortening them would free about a fifth of the space the chat has in the model's context (a smaller share once the chat fills most of it), and then they are shortened together.

- **Why:** changing text the model has already read makes it process the chat again from there, which on some models, such as Qwen4, is almost the whole chat.
- Shortening one more result at every step, as earlier versions did, caused that wait at nearly every step.
- The chat's token count is therefore higher between batches than before.

</details>

## Limits

- A single tool result is capped at 24,000 characters.
- A tool call times out after two minutes (calls to the private REA of a practice task after five).
- The model can make at most 12 rounds of tool calls in one reply before RulZ stops and tells you ([Reverse Engineering](LLM-Suite-Reverse-Engineering) sessions allow 80, clone sessions 400).

## Turning tools off

The **Use MCP tools in chats** switch on the MCP Tools page stops all tools from being offered, without removing your servers. **Let the model use tools** in the chat settings panel is the same switch, so it applies to every chat. [Reverse Engineering](LLM-Suite-Reverse-Engineering) sessions use tools even while it is off.
