# Notes and Instructions

There are two places to tell the agent things you want it to remember.

## Notes (one project)

**Notes** in the top bar opens **Things to always remember** for the open project, for example "use blue, not purple" or "the app must work offline". Notes go with every request, so they survive long conversations and summaries. If you changed the text, closing the box without **Save** asks before it drops your changes.

Since 0.37.3 you can also hover one of your own messages and press **Remember this**: Notes opens with that text added at the end, for you to trim and save.

## Instructions for every project

**Settings → Instructions for every project** adds your own instructions to the agent's system prompt in all projects, for example "Always use big, easy-to-read text" or "Prefer Python apps over websites".

**Show my built-in instructions** displays the fixed part they're added to. That part holds the tool and safety rules, so it can't be replaced.

Both are limited to 4000 characters, because they're sent with every request.

## Order in the system prompt

1. built-in instructions (the safety rules come first)
2. how to use the extra tools from RulZ LLM Suite, when tool servers are set up (see [Extra Tools (MCP)](Coding-Agent-Extra-Tools-MCP))
3. how to save [checks](Coding-Agent-Run-and-Share#saved-checks), when the task can save them
4. the list of reverse-engineering [skills](Coding-Agent-Extra-Tools-MCP#skills), when the task has some
5. your Settings instructions
6. the project's Notes
7. a list of the PDFs attached to the conversation and how to read them, when there are any (see [PDFs](Coding-Agent-Projects-and-Tasks#pdfs))
8. how to use [pictures](Coding-Agent-Projects-and-Tasks#pictures), when the model can see them
9. a summary of earlier work, when the conversation has been summarised
10. the model's extra instructions from RulZ LLM Suite, when you set some for its Coding or Reverse engineering mode there (see [Settings per mode](Coding-Agent-Model-Settings#settings-per-mode)). The safety rules still come first.
