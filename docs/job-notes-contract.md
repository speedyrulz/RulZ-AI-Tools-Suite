# Job notes: shared contract

When a long job ends, a RulZ app leaves one small file, a **job note**, for the launcher. The launcher shows it as a
Windows notification and in its news list, then deletes the file. The apps share no code at run time; each writer is a
copy of the same module, and the launcher is the only reader.

Writers: RulZ AI Trainer, RulZ Music Trainer, RulZ LLM Trainer, Training Captioner (`rulz_events.py`, four identical
copies), RulZ Render, Model Merger and Video Upscaler (`src/main/rulzEvents.ts` in `apps/rulz-studio/`,
`apps/rulz-model-merger/` and `apps/rulz-video-upscaler/`, three identical copies). Reader:
`src/main/jobNews.ts` and `src/shared/jobNews.ts` of the launcher. `tests/jobNotes.test.ts` checks that the copies are
identical, and reads `tests/fixtures/job-notes.json` with the launcher's parser.

## Where

| Case | Folder |
| --- | --- |
| `RULZ_EVENTS_DIR` is set and not blank | That folder |
| `RULZ_EVENTS_DIR` is set and blank | None: nothing is written (tests, demos) |
| Windows | `%APPDATA%\RulZ AI Tools Suite\events` |
| Anything else | None |

- **Only the launcher creates the folder.** A writer writes only when it exists, so nothing piles up on a PC without a
  launcher that reads notes.
- Development and demo runs of the launcher use a folder of their own, never the one above.
- A vast.ai instance never writes notes. The app on the PC that follows the instance does.

## File name

`<at>-<app>-<random>.json`: `at` in milliseconds since 1970 (13 digits), the app's catalog id, 8 random hex digits.
It is written as the same name plus `.tmp` and then renamed, so the reader never sees half a file.

## Format

UTF-8 JSON without a BOM, at most 4096 bytes:

```json
{
  "version": 1,
  "app": "rulz-trainer",
  "key": "5f0c9b0e6d0f4c1c9a53c2f0b7f7a1de",
  "result": "done",
  "title": "my-character-v3",
  "where": "pc",
  "at": 1765780000000,
  "seconds": 5400,
  "done": 12,
  "failed": 1
}
```

| Field | Required | Meaning |
| --- | --- | --- |
| `version` | yes | 1. A later version keeps the meaning of these fields |
| `app` | yes | The catalog id; the same as in the file name |
| `key` | yes | An opaque hash (32 hex digits) of what makes this job this job, such as its folder and start time. The same end always gives the same key |
| `result` | yes | `done` or `failed` |
| `title` | yes | The job's name, one line, at most 120 characters; may be empty |
| `where` | yes | `pc` or `vast` |
| `at` | yes | When the job ended, not when the note was written |
| `seconds` | no | How long it ran |
| `done`, `failed` | no | How many items (images, renders) ended each way |

**Never in a note:** error text, a path, a URL, a command, a prompt, a caption, a key or a token. `failed` says that
something went wrong; the app says what.

## When to write

- Once per job end. A job the user stopped or cancelled writes nothing, and neither does one known to have run for less
  than 60 seconds.
- Writing never raises, never blocks the job for long, and is never retried.
- Before writing, a writer deletes its own files (by the app id in the name) whose `at` is more than 7 days old. With
  500 files in the folder it writes nothing. It never touches another app's files.

## Reading

- Only regular files with exactly that name pattern, at most 4096 bytes, whose `app` is the one in the name and a known
  app. Unknown fields are ignored.
- A higher `version` is read by the same rules. An unknown `result` shows as "ended".
- `at` in the future counts as now. A note older than 7 days is dropped. One older than 10 minutes goes to the list
  without a notification.
- The news is saved before the file is deleted. A second note with the same `app` and `key` is dropped, also after the
  list was cleared; without a valid key the file name is compared.
- A file that cannot be read as a note is left for a day (it may be from a newer app), then deleted.
