# Ignored and favorite vast.ai machines: shared contract

One list of vast.ai machines the user never wants offered again (**ignored**) and machines the user likes because
they are fast for the money (**favorites**), shared by every RulZ app that searches vast.ai offers: RulZ AI Trainer,
RulZ Music Trainer, Training Captioner, Model Merger, LLM Suite, RulZ Render and the launcher (its Rentals page, which only
ignores and un-ignores). Ignoring or starring a machine in one app applies
in all of them. The apps share no code, so each has its own small module that follows this file exactly.

## What is marked

A **machine**: vast.ai's `machine_id` (a positive integer). Offer ids change every listing; the machine id stays the
same for the physical computer, whichever of its GPUs are offered. The host's other machines are not affected.

- Machine id `0`, missing, negative or not an integer is never stored and never matches.
- Compare as integers. JSON object keys are strings: `"12345"` in the file is machine `12345`.
- A machine is **either** ignored **or** a favorite, never both. Adding it to one list removes it from the other in
  the same write. If a damaged or hand-edited file has a machine in both, readers treat it as ignored.

## Where the list lives

| Platform | Path |
| --- | --- |
| Windows | `%APPDATA%\RulZ AI Tools Suite\vast-machines.json` |
| Elsewhere | `$XDG_CONFIG_HOME/rulz-ai-tools-suite/vast-machines.json` (default `~/.config/...`) |

The environment variable `RULZ_VAST_MACHINES_FILE`, when set and not empty, overrides the path (tests use it).
The folder is created on first write. All seven apps run on Windows; Model Merger's rental code runs in WSL and gets
the lists from the Windows side (below), never by reading the file itself.

## Format

UTF-8 JSON, no BOM, 2-space indent:

```json
{
  "version": 1,
  "ignored": {
    "12345": {
      "added": "2026-12-03T14:05:00Z",
      "note": "slow download",
      "app": "rulz-trainer",
      "gpu": "RTX 4090",
      "host_id": 678
    }
  },
  "favorites": {
    "23456": {
      "added": "2026-12-03T15:10:00Z",
      "note": "fast download, 2.1 it/s",
      "app": "llm-suite",
      "gpu": "2x RTX 5090",
      "host_id": 910,
      "dph": 0.82
    }
  }
}
```

- `added` (ISO 8601 UTC) is required when written. Optional: `note` (string, at most 200 characters, may be
  empty), `app` (the catalog id of the app that added it: `rulz-trainer`, `music-trainer`, `training-captioner`,
  `model-merger`, `llm-suite`, `rulz-studio`, `launcher`), `gpu` (e.g. `"2x RTX 4090"`), `host_id`, and for favorites `dph` (the offer's total
  $/hour when it was starred, a number; filled in automatically from the offer or instance, not typed by the user).
- Either top-level map may be missing: that list is empty.
- A key is a machine id when it is only ASCII digits and its integer value is positive (`"012"` is machine 12).
  Readers skip entries whose key is not, and entries whose value is not a JSON object; such entries never match,
  and writers keep them untouched, except that marking or unmarking a machine replaces or removes every key that
  means that id (a damaged entry for that machine included).
- Readers ignore fields they do not know.
- The file must be valid UTF-8: decode strictly (Node: `new TextDecoder('utf-8', { fatal: true })`); invalid bytes
  make the file damaged.
- Writers keep every entry and every field they did not change, including unknown ones, and keep unknown top-level
  keys.
- Entries never expire; they stay until the user removes them.

## Reading

- File missing: both lists empty.
- File present but unreadable, not JSON, not an object, or `version` greater than 1: both lists empty **for
  filtering and sorting**, plus an error the app shows once ("The vast.ai machine list could not be read:
  <reason>"). Never crash a search over it.
- Read fresh at every search (the file is small); do not cache across searches, so a change made in another app
  applies at the next search.

## Writing (ignore, un-ignore, favorite, un-favorite)

1. Take the lock: create `vast-machines.json.lock` next to the file exclusively (O_CREAT|O_EXCL / `wx`) and write a
   random token into it (pid plus random hex). If writing the token fails, delete the lock and fail.
   - If the lock exists, retry every 100 ms for up to 3 s.
   - A lock file older than 30 s is stale: take it over by **renaming** it to
     `vast-machines.json.lock.stale-<pid>-<random>` (only one app's rename can succeed), then check the renamed file,
     because another app may have taken the stale lock over and made its own fresh lock between our look and our rename:
   - Its mtime is still older than 30 s: it really was the stale lock. Delete the renamed file and retry the
     exclusive create.
   - It is fresh: we moved another app's live lock. Put it back with an exclusive hard link from the renamed name to
     `vast-machines.json.lock` (this fails if a new lock exists already), delete the renamed name either way, wait
     100 ms and retry. Never write on this path.
   - The renamed file cannot be checked, or the file system has no hard links: delete the renamed file as before.

   Never delete a stale lock by its own name.

   Every retry, the stale path included, waits 100 ms and counts against the 3 s limit: a lock that can neither be
   created nor taken over within 3 s fails with a clear error and changes nothing.

   **Known limit:** plain files give no fully atomic takeover.

   A narrow window is left: while a live lock sits under the renamed name, a third app can create a new lock, and then
   the put-back fails and two apps may write, so one change can be lost.

   This needs an app that crashed holding the lock plus three apps writing within milliseconds.

   If the lock's owner finishes during that window, its release finds no lock and the put-back leaves its lock behind,
   which blocks writers until it is 30 s old and is taken over as stale.

   On a file system without hard links the old behaviour stays (two apps taking over the same stale lock at once may
   both write). Apps that follow the older version of this step stay compatible: same names, tokens and timings.

   The worst case is one lost mark, so this is accepted.
2. Re-read the file under the lock. **If it exists but cannot be parsed, or `version` is greater than 1, refuse to
   write** and report the error: never replace a damaged or newer list with a fresh one.
3. Change only the one machine being changed. Adding a machine already in that list updates its `note` only if a
   new non-empty note is given, and keeps its original `added` (and `dph`). Adding to one list deletes the machine
   from the other list.
4. Write to `vast-machines.json.tmp-<pid>-<random>` in the same folder, flush, then rename it over the file.
   On Windows the rename can fail while another program has the file open: retry up to 5 times, 100 ms apart.
5. Release the lock in a `finally`: delete the lock file only if it still holds this app's token (another app may
   have taken it over as stale).

## Searching

All of this happens in the app's **shared search function**, not only in the UI, so every path that picks an offer
follows it: manual search, Fleet, races, queues, automatic picks, re-finding an offer before renting, CLIs.

- **Ignored:** offers on ignored machines are removed. The search returns the kept offers and, separately, the
  hidden ones, so the UI can show "N ignored · Show" and list the hidden rows with an **Un-ignore** button.
- **Favorites:** offers on favorite machines that passed the filters are moved to the top of the list, keeping the
  normal sort order among themselves and among the rest. Each offer carries a `favorite` flag for the UI.
- Filtering and ordering happen after the vast.ai search; do not send `machine_id` filters to the API.
- **Re-finding before renting:** when an app looks an offer up again by id just before renting it, it reads the list
  fresh and, if the machine is now ignored (for example ignored in another app while the results were open), refuses
  to rent with "Hidden: this machine is on your ignored list. Un-ignore it to rent it." Nothing is rented.

## Automatic picks

Wherever an app picks an offer without the user choosing a row. Today only Model Merger's engine does; Fleet, races
and queues work on instances you already rent. Every app keeps a tested helper for this rule so a future automatic
pick uses it:

1. Take the candidates exactly as the app does today (after its filters and fit checks, ignored machines removed),
   and find the one it would pick today (normally the cheapest by total $/hour). Call its price `base`.
2. If any candidate is a favorite with total $/hour **at most `base * 1.15`** (compare with a tolerance of
   `1e-9`, so exactly +15% always counts), pick the cheapest such favorite instead.
3. Otherwise pick as today. If `base` is 0 or unknown, favorites win only on an equal or lower price.

The 15% is a named constant (`FAVORITE_PRICE_MARGIN = 0.15`) in each app.

## UI (each app, in its own toolkit, RulZ design guide)

- **Search result row:** a **star** toggle (Lucide `Star`, outline when off, filled `accent` when on; tooltip
  "Favorite" / "Remove favorite") and an **Ignore** button (ghost, Lucide `EyeOff`). Starring asks for an optional
  note and saves the GPU and $/hour automatically; ignoring asks for an optional note. Favorites show first with the
  filled star; an ignored row disappears and the "N ignored · Show" count goes up.
- **Rented instance:** **Favorite** and **Ignore this machine** actions on each instance the app shows. They only
  change the list; they never stop or destroy the instance. The machine id comes from the instance record's
  `machine_id` from vast.ai, or from the offer saved at rent time; `dph` from the instance's price.
- **Settings:** a section "vast.ai machines" with two lists, **Favorites** and **Ignored**, each entry showing
  machine id, GPU, $/hour seen (favorites), note, date and the app that added it, with **Remove favorite** /
  **Un-ignore**, and a line saying the lists are shared by all RulZ apps.
- Text: "Favorite", "Remove favorite", "Ignore", "Ignore this machine", "Un-ignore", "N ignored · Show",
  "Hidden: this machine is on your ignored list." Sentence case, no emoji.

## Model Merger

The Windows side (Electron main) reads the file and writes the ids into `job.json` as `"ignore_machines": [12345, ...]`
and `"favorite_machines": [23456, ...]`. The engine in WSL skips offers whose `machine_id` is in `ignore_machines` and
applies the automatic-pick rule above with `favorite_machines`.

A missing key means an empty list. Both lists come from one read of the file per job.

If that read reports an error, the run still starts with empty lists, but the error is shown to the user (in the run log
and the price check), never dropped silently.
