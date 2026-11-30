# REAP skills (bundled copy)

These skills are copied unchanged from REAP, REA Investigation Prompts, by Joas Antonio dos Santos:
https://github.com/JoasASantos/REA-Prompts at commit 9756618f25af1920c8965f8969820eed22247936 (MIT licence, see LICENSE in this folder).

LLM Suite offers them to models in Reverse Engineering sessions: the system prompt lists each skill's name and description, and the
model loads a skill's text with the `rulz__load_skill` tool when it needs it.

Left out on purpose:

- `reap-00-install-and-verify`: installs REA with npx; LLM Suite sets up REA itself.
- `reap-01-getting-started`: a tutorial that downloads an example zip from the internet.
- `reap-prompt-writing-tips` and `reap-prompts`: advice and an index written for people; the skill list replaces the index.
