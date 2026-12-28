# rulz-llm

Drives a running RulZ LLM Suite from a terminal, a script or a scheduled task, through its API server.

**You need**

- Node.js 20 or newer on PATH.
- RulZ LLM Suite running, with the API server started on its Developer page.

Run `rulz-llm.cmd` from this folder, or add the installed `resources\cli` folder to PATH.

## Commands

```
rulz-llm list [--json]
rulz-llm status [--json]
rulz-llm load MODEL [--mode chat|coding|re] [--ctx N] [--gpu-layers N] [--timeout SECONDS] [--json]
rulz-llm unload MODEL | --all [--json]
rulz-llm chat MODEL [--system TEXT] [--mode coding|re] [--max-tokens N] [--temperature X] [--show-thinking]
```

- **list** also shows cloud (OpenRouter) models as loaded, because they are available on demand.
- **load** sends a one-token request to start the model and waits for it, up to `--timeout` (600 seconds by default).
- **load --ctx / --gpu-layers** save the chat/default settings. They cannot be combined with `--mode coding` or `--mode re`, and mode-specific settings may override those defaults. `--gpu-layers` is refused for a Basalt model.
- **unload --all** targets loaded local models, not cloud and rental models.
- **chat** reads a whole piped prompt, or runs an interactive conversation with `/clear` and `/exit`. Thinking is left out unless you add `--show-thinking`; it then goes to stderr.

## Address and API key

Global options are `--host`, `--port`, `--api-key` and `--help`. Settings are read from `%APPDATA%\RulZ LLM Suite\settings.json`; flags override them.

- **Host:** `127.0.0.1` by default, whichever **Reachable from** setting the server uses.
- **Port:** the saved one, else 1234.
- **Key:** `--api-key` wins, then `RULZ_LLM_API_KEY`, then the saved key.
- The saved key is used only for loopback hosts; other hosts require an explicit key.
- **Prefer `RULZ_LLM_API_KEY` to `--api-key`**, which can be visible in the process list.

## Output and exit codes

`--json` writes results to stdout and errors to stderr. It is not available for `chat`.

| Exit code | Meaning |
| --- | --- |
| 0 | Success |
| 1 | Usage or settings error |
| 2 | Connection failure: the API server is off, or the computer could not be reached |
| 3 | API or streaming error |

## Piped text in Windows PowerShell 5.1

PowerShell 5.1 encodes piped text using `$OutputEncoding`. For UTF-8 prompts, use one of these:

- Set `[Console]::OutputEncoding` and `$OutputEncoding` to UTF-8.
- `Get-Content -Encoding UTF8 file | ...` with UTF-8 pipe encoding.
- cmd redirection (`< file`).
