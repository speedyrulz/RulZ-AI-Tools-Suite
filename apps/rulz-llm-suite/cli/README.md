# rulz-llm

Requires Node.js 20 or newer on PATH and a running RulZ LLM Suite with its Developer tab API server enabled. Run `rulz-llm.cmd` from this folder, or add the installed `resources\cli` folder to PATH.

```
rulz-llm list [--json]
rulz-llm status [--json]
rulz-llm load MODEL [--mode chat|coding|re] [--ctx N] [--gpu-layers N] [--timeout SECONDS] [--json]
rulz-llm unload MODEL | --all [--json]
rulz-llm chat MODEL [--system TEXT] [--mode coding|re] [--max-tokens N] [--temperature X] [--show-thinking]
```

Global options are `--host`, `--port`, `--api-key`, and `--help`. Settings are read from `%APPDATA%\RulZ LLM Suite\settings.json`; flags override them, and `RULZ_LLM_API_KEY` overrides the saved key (the flag wins). The saved key is used only for loopback hosts; other hosts require an explicit key. Prefer `RULZ_LLM_API_KEY` to `--api-key`, which can be visible in the process list. Both bind settings use loopback by default. The default port is 1234. Chat reads a whole piped prompt, or runs an interactive conversation with `/clear` and `/exit`. Thinking output is omitted unless requested, then goes to stderr.

Loading may generate one token to start the model and wait for it. `--ctx` and `--gpu-layers` save chat/default settings; they cannot be combined with `--mode coding` or `--mode re`. Mode-specific settings may override those defaults. `unload --all` targets loaded local models, excluding cloud and rental models. Cloud models are listed as loaded because they are available on demand. `--json` writes results to stdout and errors to stderr. Exit codes: 0 success, 1 usage/settings error, 2 connection failure, 3 API or streaming error.

Windows PowerShell 5.1 encodes piped text using `$OutputEncoding`. Set `[Console]::OutputEncoding` and `$OutputEncoding` to UTF-8 for UTF-8 prompts, or use `Get-Content -Encoding UTF8 file | ...` with UTF-8 pipe encoding, or cmd redirection (`< file`).
