# Searches and Settings

## The checklist

Your description is turned into a checklist (SUBJECT, REQUIRE, EXCLUDE, FALSE IF) that the model uses to judge every
picture. Editing it is how you make a search stricter or looser:

- Too many wrong matches? Add them to **EXCLUDE**, for example *"drawings or cartoons"* or *"soccer players"*.
- Missing pictures you wanted? Make **REQUIRE** less demanding, or remove a line from EXCLUDE.

**People are treated as adults.** When a description is about people, the checklist says the person must be an
adult and lists children and teenagers under EXCLUDE, unless your description itself names a child.

**Tag name** is a short name for the search, made from your description. It's used in the name of the results folder.
If you change it, use only lowercase letters, digits and underscores (up to 64), such as `red_hair_women`.

## Test on 20 pictures

Since 1.21.0. Click **Test on 20 pictures**, beside **Crawl and download**, to try your descriptions before a long search.
It runs the search as filled in, stops after 20 pictures and shows every one with the answer for each description: yes
or no, the confidence and the reason. **Nothing is saved.**

- Change **Save if confidence ≥** or any / all, and the page shows at once which pictures would be kept. A change to a
  description or a checklist needs a new test; the page says so.
- It takes the first 20 pictures it finds, or fewer when there are no more. A website may show others the next time.
- A picture that fails, or is too small for the model, takes one of the 20 places and says why.
- **Skip pictures already saved by past searches** does not apply to a test.
- The full search downloads those pictures again, but the model does not have to check them again.
- The results are gone once you start something else, reload the page after the test, or quit the app.

## Saved checklists

A checklist you have tuned can be kept for next time, up to 200 of them.

- **Save:** under the checklist, type a name in **Save this description and checklist as** and click
  **Save checklist**. If the name is taken, the app asks before replacing it.
- **Use:** pick it from **Saved checklists** under the description and click **Use**. The description, tag name and
  checklist are filled in, and no checklist is generated.
- **Rename** and **Delete** act on the one picked. Deleting a saved checklist never touches your past searches.

They are kept in `checklists.json` in the app's folder. If that file is ever damaged, the app moves it aside (as
`checklists.json.bad-<date>`) and starts a new list instead of overwriting it.

## Several descriptions

One search can look for up to 8 things at once. Click **Add another description** under the first one; each
description gets its own **Generate checklist**, checklist, tag name and **Save if confidence**. **Remove** takes a
description out. Tag names must all be different (the app adds `_2`, `_3` to generated ones that clash).
If you changed a checklist, **Remove** and **Generate checklist** ask before they drop it.

With more than one description, choose **Keep a picture when**:

- **any description matches**: a picture is saved if at least one description matches it.
- **all descriptions match**: a picture is saved only if every description matches it.

Each description is checked in its own model call, so a search with 3 descriptions takes about 3 times as long per
new picture. (Checking several in one call was measured on the real model and changed some answers.)

In the results:

- The chips **All** and one per description filter the cards. The confidence slider applies to the chosen description,
  and each card lists the descriptions it matched.
- **Download shown as zip** puts each description's pictures in a folder named after its tag. A picture that matched
  two descriptions is in both folders. With a description's chip chosen, you get only that folder.

**Saved checklists → Use** fills the first empty description, or adds one.

## Near-duplicates

The same picture often appears on a site several times: as a thumbnail, a medium size and the full size, or saved
again at a different quality. **Near-duplicates** finds these copies by what the picture looks like, not by its
exact bytes:

| Choice | What it does |
| --- | --- |
| Off | Resized and re-saved copies are all checked, and saved if they match; only identical files are skipped (**duplicates**) |
| Strict (default) | Only copies that look the same at a glance are treated as one picture |
| Loose | Also groups copies that differ a little more; it can occasionally group two different but very similar photos |

A copy the same size or smaller than one already checked is skipped without asking the model (Progress shows
**near-duplicates skipped**). A larger copy is checked, and if it matches everything the smaller saved copy matched,
the smaller one is hidden from the results and the zip. Hidden files stay in the run folder; nothing is deleted.
Cropped versions of a picture are not detected as copies.

## Skip pictures already saved

Since 1.20.0, for websites and folders. Tick **Skip pictures already saved by past searches** (off by default) and the
search leaves out every picture that any earlier search in the `output` folder saved, whatever it was looking for. The
AI model is not asked about them. A counter shows how many were skipped; open it for a list with a link to each copy you
already have.

- The very same file is skipped, and so is a resized or re-compressed copy that is not larger than yours. A **larger**
  copy is still checked, and saved if it matches; the smaller one stays where it is.
- Pictures you [removed](Image-Crawler-Results-and-Past-Searches#remove-wrong-matches) count as saved too. Near-misses do
  not.
- Skipped pictures count toward **Max images**.
- If you later delete the older search, **Run again, new images only** checks the skipped pictures again.
- The first time can start slowly when you have many older searches: their pictures are looked at once. The status line
  shows how far it is, and **Cancel** works.

## Settings

Every setting of a search: how sure the model must be to save a picture, how far to crawl, how many pictures to
collect, and more.

<details>
<summary>Show the settings</summary>

![A website search set up: address, description, checklist and the website options](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/rulz-image-crawler/screenshots/04-website.png)

| Setting | What it does | Default |
| --- | --- | --- |
| Save if confidence ≥ | Only matches the model is at least this sure of are saved (0 to 1). For small details such as hands or eyes, **0.8** works better; **Generate checklist** sets 0.8 for you when your description mentions one | 0.7 |
| Max pages | Website only: how many pages to visit at most | 10 |
| Max link depth | Website only: how many clicks away from the first page it may go (0 = just that page) | 3 |
| Max images | Stop after finding this many pictures | 300 |
| Delay between pages (s) | Website only: a pause between pages, to be polite to the site. With **Respect robots.txt** on, a longer wait the site asks for (up to 10 s) is used instead | 1 |
| Min size (megapixels, 0 = any) | Skip pictures smaller than this. 1 megapixel is about 1000 × 1000 pixels | 0 |
| Get full-size originals | Website only: see below | On |
| Stay in this folder | Website only: only visit pages in the start address's folder and below. See below | Off |
| Follow Next page links | Website only: read on through a gallery's Next pages, whatever Max link depth says. See below | On |
| Only follow links containing | Website only: see [Link patterns](#link-patterns) | Empty (every link) |
| Never follow links containing | Website only: see [Link patterns](#link-patterns) | Empty |
| Keep a picture when | With several descriptions: any or all must match. See [Several descriptions](#several-descriptions) | Any |
| Near-duplicates | Off, Strict or Loose. See [Near-duplicates](#near-duplicates) | Strict |
| Respect robots.txt | Website only: skip pages and pictures the site asks robots not to visit. A picture is checked against the robots.txt of the site that serves it; if a full-size original is ruled out, the page's own copy is used. An address that redirects is checked again at every step | Off |
| Skip pictures already saved by past searches | Leave out what an earlier search already saved. See [Skip pictures already saved](#skip-pictures-already-saved) | Off |

Tiny pictures (under 96 pixels on their short side, such as icons and buttons) are always skipped. Pictures in
the newer AVIF format, which many sites now use, are kept like JPEG, PNG and WebP ones.

Folder searches look at JPEG, PNG, GIF, WebP, BMP and AVIF files. TIFF and SVG files are left out, and HEIC photos
are listed under **Problems** as an unsupported type. The app's own `output` folder is never scanned.

</details>

## Full-size originals

Websites often show small copies of pictures. With **Get full-size originals** on, the app first tries to get the
original, and saves the page's own copy if that doesn't work.

<details>
<summary>How it finds them, and what happens when a site says "too many requests"</summary>

**Where it looks for the original:**

- the picture a thumbnail links to
- the address without the site's "make it smaller" markers (it knows the ones used by Wikimedia, WordPress, Shopify,
  Google/Blogger and common image services)
- the file a background-picture tile links to (since 1.18.0)
- the large versions that zoom and pop-up viewers keep in the page (since 1.18.0)

Since 1.18.0 it also takes picture files behind a plain text link such as "Download" or "Original". These count toward
**Max images** like any other picture.

It also saves the page's own copy when the site answers with a tiny or "not available" picture instead of the original.

**When a site is busy:** the app downloads at most two pictures at a time from each site. If a site answers "too many
requests":

- **for an original**, the app uses the page's copies for that site until the site says it's fine again
- **for the page's own copy**, the app waits as long as the site asks before downloading more from it, then tries once
  more

Either way it's noted under **Problems**.

</details>

## Stay in this folder

Normally the app follows any link on the same website, so a search that starts in one gallery can drift to the
home page and other sections. Tick **Stay in this folder** to keep it inside the address you started from and
anything below it.

| You start at | It visits | It skips |
| --- | --- | --- |
| `example.com/gallery/cats` | `/gallery/cats/…` | `/gallery/dogs/`, `/blog/`, the home page |

`…/cats`, `…/cats/` and `…/cats/index.html` all mean the same folder. Pictures on those pages are still saved even
if the site stores them somewhere else.

With or without this option, a link that turns out to redirect to another website (or, with it, out of the folder)
is skipped as soon as the app sees where it landed, and so is a page **Respect robots.txt** rules out at its new
address. These count as **pages skipped** and toward **Max pages**.

## Follow Next page links

Since 1.18.0. Many galleries are split over pages with a **Next** link. Each click normally counts toward **Max link
depth**, so a gallery with only Next links used to stop after four pages. With this box ticked (the default for new
searches), Next pages of the page you start at don't count toward the depth, so the gallery is read on until **Max
pages** or **Max images** is reached.

For a long gallery, raise **Max pages** (10 by default). Next pages take turns with the other links, so a small
**Max pages** still leaves room for the gallery's photo pages.

- **Stay in this folder**, [link patterns](#link-patterns), **Respect robots.txt** and the delay between pages apply to
  Next pages too. If you use **Only follow links containing**, include something that the Next addresses contain, such
  as `page=`.
- Searches made or queued before 1.18.0 keep it off, also when you run them again.
- For "Load more" buttons that stay on the same page, see [Press Load more](#press-load-more).

## Press Load more

Since 1.22.0, off by default, for websites. Some galleries show only a first batch of pictures and a **Load more** button.
Tick **Press Load more and collect while scrolling** and the app presses it, up to 20 times and 90 seconds a page. It
starts with what a normal search finds, then adds the pictures that appear while it scrolls and presses. Pages take longer.

- Only a visible button with a known English label is pressed: **Load more**, **Show more photos**, **View more** and the
  like. "Show more comments", a button in a form and a link to another address are not pressed.
- **It is never used with a saved sign-in.** The box is off while **Use my saved sign-in** is ticked.
- A press can't leave the page, and windows it opens are closed.
- A button that adds no pictures is not pressed again. After three of those the app moves on.
- It stops once the page has enough pictures for **Max images**.
- With **Respect robots.txt** on, what the page asks for after a press is checked too.
- Now and then a small placeholder picture is checked as well.
- *Load more presses* under Progress counts them. Searches made or queued before 1.22.0 keep it off.

## Link patterns

Two boxes limit which links a website search follows, one pattern per line:

- **Only follow links containing**: a link is followed only if it contains at least one of these.
- **Never follow links containing**: a link that contains any of these is never followed, even if it also matches
  the first box.

A pattern is plain text found anywhere in the link's address, upper or lower case alike; `*` stands for anything.

| Pattern | Matches | Doesn't match |
| --- | --- | --- |
| `/gallery/` | `example.com/gallery/cats` | `example.com/blog/cats` |
| `/photos/*2024` | `example.com/photos/trip-2024` | `example.com/photos/trip-2023` |
| `login` | `example.com/login?next=/` | `example.com/gallery` |

The patterns only apply to links found on pages: the start address is always visited, and pictures are never
filtered. Progress shows **links skipped (your link patterns)**. If no link on the start page passes, only the start
page is read and **Problems** says so. Folder searches don't use these boxes.

## Sites that need a sign-in

Since 1.13.0. Some sites only show their pictures to members. To search one of them:

1. Open **Sign-ins**, type the site and press **Open sign-in window**.
2. A normal browser window opens at the site. Sign in there yourself: the app never sees your password. CAPTCHAs and
   two-step sign-in are done in that window too.
3. Press **Save sign-in** (or **Discard**). Closing the window saves nothing until you press Save.

**What is saved:**

- Only that site's own cookies and stored page data (localStorage) are kept: the site, its subdomains and its parent
  domain (`example.com` for `members.example.com`). A Google or other provider sign-in leaves its own out.
- There is one file per site in the app's `sessions` folder. Keep that folder private: the files can sign in as you.
- They are never shown, logged, zipped or exported. **Forget** deletes a saved sign-in.

A search of a site with a saved sign-in shows **Use my saved sign-in for this site**, ticked. Its pages and pictures
are then loaded signed in. After three pages in a row that send it to a sign-in page, the search stops with "The site
seems to have signed you out; sign in again."

Sign-ins can only be made, and signed-in searches started, on this PC itself, never from a phone or another device.
The results of a signed-in search can be viewed and downloaded like any other search's.

**What keeps your account safe while signed in:**

<details>
<summary>What the guard blocks</summary>

- The crawler never opens an address that looks like log out, delete, remove, unsubscribe or deactivate: not as a
  link, a start address (refused) or a redirect step.
- Every request of the page and its frames (pictures, scripts, the page's own requests and WebSockets) is checked by
  the browser, each redirect step included.
- A window the page opens gets every request blocked and is closed at once; the crawl's page stays where it is.
- Background workers do not start, and the page cannot send requests meant to outlive it (beacons, pings).

</details>

**Limits:**

- The guard is strong against ordinary sites, but not a guarantee against a page written to defeat it.
- A site's own preloading markup (speculation rules, which prefetch or prerender pages in the background) is not
  checked: no browser setting stops it. It does the same when you visit that page in Chrome.
- A script or picture file is not refused for its name alone when the name is more than a risky word
  (`logout-modal.js` loads, `logout.js` does not), so a site action dressed up as such a file is not caught.
- Some sites ban accounts that crawl. Google and some other providers may refuse a sign-in from an automated
  browser. A sign-in at a shared address such as `github.io` is refused.

## Confidence

Confidence is how sure the model is of its yes-or-no answer, from 0 to 1. Clear-cut pictures score about 1.00 and
borderline ones lower. For simple descriptions almost everything is near 1.00; the slider on the results is most
useful for subtle ones.

## Speed and graphics cards

Each new picture takes about 1 to 2 seconds for each description. The app remembers its answers, so pictures it
checked before with the same checklist are instant and running a search again is quick. Changing the checklist means
pictures are checked again.

The app loads one copy of the model on **every** NVIDIA card with at least about 12 GB of memory and shares the work
between them. A card that's busy with something else is skipped.
