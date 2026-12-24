# RulZ Image Crawler: plan for the 10 new features

Written 2026-12-24 against version 1.17.8. Status: 1.18.0 and 1.19.0 built; the rest not started. The owner accepted all recommended answers. Scope is
`apps/rulz-image-crawler/` plus its wiki pages (`wiki/Image-Crawler*.md`) and catalog entry if needed. No launcher or
other-app changes.

## Summary

Five releases, one pull request each. Each starts after the previous one is merged.

| Release | Features | What you get | Size (with tests) | Level |
|---|---|---|---|---|
| 1.18.0 | 1 Full-size pictures it misses, 4 Follow Next page | More and better source pictures | about 600 lines | 2 |
| 1.19.0 | 2 Remove wrong matches, 8 Sort, 5 Suggested confidence | Fast clean-up of results | about 900 lines | 3 |
| 1.20.0 | 7 Skip pictures you already have, 3 One dataset from several searches | No repeats across searches | about 950 lines | 3 |
| 1.21.0 | 6 Test on 20 pictures, 9 Time left and alerts | Less waiting on a bad checklist | about 800 lines | 2 |
| 1.22.0 | 10 Press Load more | Galleries that show only a first batch | about 500 lines | 3 |

About 3,700 lines in total, roughly half of them tests. Line counts are estimates.

Why this order differs from the ranking: features that change the same code go together, and later ones rely on earlier
ones. 3, 5 and 7 all need to know what "removed" means, so 2 comes before them. 10 is last and alone because it is the
only one that presses things on websites, so it is easy to hold back.

## Rules for every release

- Nothing of yours is deleted or overwritten. Run folders and `matches.json` keep their format, and old searches still
  open, list and zip.
- A new search option must survive the queue, **Run again** and refilling the form. Searches already in the queue or in
  Past searches keep behaving as they did when you made them.
- The sign-in guard, robots.txt checks and the limit on image memory in use (`CRAWLER_MAX_INFLIGHT_MB`) stay in force.
- Back-end work first, then one agent changes `static/index.html`, because every feature touches it.
- New controls follow the RulZ design guide.
- Each pull request includes tests, README, wiki pages (with the version added to Recent versions), and the version in
  `crawler_app/__init__.py`, `crawler_app/pyproject.toml` and `image_detection/pyproject.toml`.
- Automatic tests use a fake model and need no GPU. Any real-model check waits for your yes, one job at a time.

---

## Release 1.18.0: find more pictures

### Feature 1: full-size pictures it misses now

**You see:** no new setting. With **Get full-size originals** on, a search also finds plain links to picture files,
the file a background-image tile links to, and zoom addresses such as `data-full` and `data-zoom-image`.

**Build** (`crawler.py`, small change in `runs.py`)
- `EXTRACT_JS` also returns about 8 common zoom attributes per picture (7 were built: `data-large` is often a mid-size copy), and background tiles with their link.
- `extract_candidates` tries: the address without resize markers, then the link, then the zoom attributes, then the
  page's own copy.
- Plain links are added after the page's own pictures. Several sizes of one picture count once: skip a link when any
  of its `original_candidates` is already known, and keep the largest size named in the address.
- `_linked_alone` in `runs.py` must also accept zoom addresses. Otherwise pictures that share a placeholder are lost
  from the second page on, and **Run again, new images only** never finds the new originals.

**Limits:** zoom addresses that don't end in a picture file name are not picked up. More candidates count toward Max
images.

**Key tests:** each of the three page shapes in real Chromium; two pages sharing one placeholder; a five-size link list
gives one picture; a seen list holding only the thumbnail still gets the full file; risky links dropped when signed in.

### Feature 4: follow Next page to the end

**You see:** a **Follow Next page links** box, ticked on new searches. Next links no longer use up link depth. Max pages,
Stay in this folder, link patterns, robots.txt and the page delay still apply.

**Build** (`crawler.py`, `_crawl` in `runs.py`, `server.py`)
- A new function picks at most one Next link per page: `rel=next` first, then exact labels such as "Next", "Older
  posts" or "Load more" with a real address, then arrows.
- **Two waiting lines.** The Next chain from the start page gets every second page load; ordinary links get the rest,
  and either line uses what the other leaves. Always reading Next first would spend the default 10 pages on listings
  and never open a photo page.
- The server's default is **off** and the page always sends the value. Queued and past searches therefore stay as
  they were.
- Workflow steps (`jobs.py`) are unchanged, since they have no setting to turn it off.

**Key tests:** a Next-only gallery is read up to Max pages; 5 listings with 10 photo pages each and Max pages 10 reads
both kinds; an old `queue.json` without the setting runs with it off.

---

## Release 1.19.0: clean up results

### Feature 2: remove wrong matches

**You see:** on a finished search, every card has **Remove**. **Show removed (N)** brings removed cards back dimmed, with
**Restore**. Removed pictures stay out of the zip, export, Send to Image Preparer, counts and re-checks. The file stays on
disk. Remove applies to the whole search, so to all its descriptions.

**Build** (`storage.py`, `server.py`, `dataset_export.py`, `review.py`)
- A new `removed.json` in the run folder. `matches.json` is not touched.
- One route: `POST /api/history/{name}/removed`. Refused while that search is still running.
- `iter_zip`, `shown_matches` (which feeds export, its estimate and Send) and `recheck_items` all respect it. A smaller
  hidden copy of a removed picture stays out too.
- **If `removed.json` can't be read, the app must not treat it as "nothing removed".** The search still opens with a
  notice, but zip, export, Send and re-check are refused until it can be read. A damaged file is moved aside, never
  overwritten.
- The removed list is held in memory, so a slow disk can't freeze a running search. It is reloaded when the file changes.
- Fix the same weakness in `labels.json`: today an unreadable marks file counts as empty, so the next mark could
  replace all the others. Feature 5 relies on those marks.

**Known limit:** if you go back to an older app version, removed pictures show again there. Nothing is lost.

**Key tests:** `matches.json` is byte-identical after remove and restore; all outputs agree; locked, damaged and
newer-version files.

### Feature 8: sort results

**You see:** **Sort by** order found, confidence, size or source page. The choice is remembered. With a description
chosen, confidence means that description's.

**Build:** page only (`static/index.html`). New matches go to their sorted place during a search. The Review tab
follows the same order.

### Feature 5: suggested confidence from your marks

**You see:** in Review, once a description has at least 3 Right and 3 Wrong marks, a box compares the confidence you used
with a suggested one: how many kept pictures are right, and how many right pictures are kept. **Use this confidence**
applies it to the slider or a re-check.

**Build:** `measure_marks` in `review.py`, returned by the review and labels routes. No model calls. Removed pictures
stay visible in Review, dimmed, so you can still see the marks behind the numbers.

**Limit:** the figures cover only pictures you marked, and Review holds only matches and near-misses. The page says so.

---

## Release 1.20.0: no repeats across searches

### Feature 7: skip pictures you already have

**You see:** a **Skip pictures already saved by past searches** box, off by default. A counter shows how many were
skipped, with a list linking to the copy you already have. The label says it applies whatever the earlier search was for.

**Build** (new `library.py`, `_accept` in `runs.py`)
- Compare exact content first, then the visual fingerprint with the Strict rule.
- A larger copy than the one you have is still checked, and saved if it matches.
- **Skipped pictures must not go into the new search's seen list.** Otherwise, if you later delete the older search,
  the picture would never be found again by **Run again, new images only**.
- Fingerprints missing from old searches are worked out once and kept in one `fingerprints.json` beside
  `checklists.json`. Old run folders are never written to.
- Skipped pictures are listed in `already_saved.json` in the new run folder.

**Cost:** the first search with the box ticked can start slowly if you have many old searches. It shows progress and can
be cancelled.

**Key tests:** search A saves, B skips, delete A, re-run B finds it; a larger copy is still judged; Cancel while
fingerprints are being made leaves no run folder.

### Feature 3: one dataset from several searches

**You see:** tick two or more finished searches and press **Export selected as one dataset**. It is the usual export into
one empty folder, with repeats removed (largest kept). An optional `dataset-sources.json` lists where each picture came
from and which were left out and why.

**Build** (`dataset_export.py`, reusing `library.py`)
- New routes for the start and the estimate; progress and Cancel are shared with today's export.
- Fingerprints and duplicate removal run inside the export job, so progress and Cancel work.
- One trigger word for the whole dataset. No extra confidence field at first.
- If you removed a picture in one search but another still keeps it, the page says so and offers to leave it out.

**Key tests:** repeats across searches appear once; names never clash; removed pictures stay out; the source folders are
unchanged; a cancelled export still writes a correct record.

---

## Release 1.21.0: know sooner

### Feature 6: test on 20 pictures

**You see:** a **Test on 20 pictures** button beside Crawl & Download. It uses the form as filled in and shows every
picture with yes/no, confidence and reason, including clear "no" answers. Changing the confidence repaints the results at
once. Nothing is saved to disk.

**Build** (`runs.py`, `server.py`, `thumbs.py`)
- It is an ordinary run with a `sample` flag, so sign-in, robots.txt and size rules apply unchanged.
- The model's answers are cached, so the full search doesn't judge those pictures again. It does download them again.
- A test always ignores feature 7's skip and the seen list; this is forced in one place.
- Failed or too-small pictures show as cards too, so 20 means 20.

### Feature 9: time left and alerts

**You see:** folder scans and re-checks show a bar and time left. Website searches show counts while pages are being
read, then a bar and time left once the total is known. A **Notify me** box, off by default, sends a browser
notification when a search ends, fails or pauses by itself.

**Build:** one helper counts a picture as done at every exit in `runs.py`, so the bar always reaches the end. The page
reuses its existing 3-second queue check instead of adding another.

**Limits:** notifications need the tab open, and Windows Focus Assist can hide them. A notification without the tab needs
a launcher change, which is outside this plan.

---

## Release 1.22.0: Load more

### Feature 10: press Load more

**You see:** a **Press Load more and collect while scrolling** box, off by default, disabled while a saved sign-in is used.

**Build** (`crawler.py`, `runs.py`)
- Collect addresses after every scroll step, so lists that drop off-screen pictures lose nothing.
- Press only a visible button whose whole label is a known phrase such as "Load more" or "Show more photos". Never
  inside a form, never a link to another page. Clear picture labels are tried before a bare "Show more".
- A press counts as useful only if it adds pictures. A useless button is never pressed again. At most 3 useless and 20
  total presses, and 90 seconds of extra time, per page.
- A press can't leave the page, and pop-ups are closed.
- With **Respect robots.txt** on, requests caused by a press are checked too.
- Stop early only by counting pictures that would really be downloaded. Otherwise a new-images-only search would stop
  at the first batch of old ones.
- The server ignores the option when signed in, whatever the page sends.

**Key tests:** a sidebar "Show more" placed before the real button; a list that drops off-screen pictures; a page that
redirects itself; new-images-only where the first batch is all old; refused when signed in.

---

## How it gets built

| Step | Who |
|---|---|
| Back end, releases 1.18.0 and 1.21.0 | Sonnet |
| Back end, releases 1.19.0, 1.20.0 and 1.22.0 (saved data and website presses) | Opus, high effort |
| The page, each release | One Sonnet, after the back end is checked |
| Review | One fresh Sonnet at level 2, two at level 3. The orchestrator reads each diff and runs all tests |

These reviews are Claude only. A Codex review on your PC is worth doing for 1.19.0, 1.20.0 and 1.22.0.

## Checks only your PC can do

All optional, and GPU ones only after your yes.

| Release | Check | GPU |
|---|---|---|
| 1.18.0 | One real gallery that gave you thumbnails or stopped early | Yes |
| 1.19.0 | Mark about 30 real results, then re-check at the suggested confidence | Yes |
| 1.20.0 | Start-up time of feature 7 on your real output folder; one small combined export opened in RulzTrainer | Yes |
| 1.21.0 | One 20-picture test followed by the full search; time left on a folder of a few hundred | Yes |
| 1.21.0 | A notification with the browser minimised | No |
| 1.22.0 | One real site with a Load more button | Yes |

## Decisions for you

The plan above assumes the recommended answer to each.

| # | Question | Recommended | Alternative |
|---|---|---|---|
| 1 | How should Next pages share Max pages? | Take turns with ordinary links | Always read Next pages first |
| 2 | Should **Remove** also mark the picture Wrong? | No: you may remove a picture for other reasons, which would skew feature 5 | Yes, or offer it as a second click |
| 3 | What should the suggested confidence favour? | A balance, with both figures shown | Fewer wrong pictures, even if some good ones go |
| 4 | Should a picture you removed count as "already have" in feature 7? | Yes, skip it | No, let a later search save it again |
| 5 | Should pictures skipped by feature 7 use up Max images? | Yes, as duplicates do today | No |
| 6 | Who merges the pull requests? | Claude merges when CI is green, as this repo's `.claude/CLAUDE.md` says; each merge publishes a release | Leave each one open for you to merge on the PC, as your global cloud rules say |

