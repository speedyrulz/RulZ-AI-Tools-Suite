# My Hub

The start page lists every model, dataset, space and bucket in one table.

![My Hub in the dark look](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/hf-manager/screenshots/01-my-hub.png)

## Choosing what to show

- **Namespace** picks whose repos you see: your account or one of your organizations. Type any other username to
  browse their public repos.
- **All / Models / Datasets / Spaces / Buckets** filters by type. The four tiles below show how many there are of
  each and how much storage they use; click a tile to show only that type, click it again to show everything.
- **Filter by name…** narrows the table as you type.
- Click a column heading to sort. The table starts with the most recently updated.
- **Public** and **private** show as a pill next to each repo; private ones are red.
- The last column shows downloads, likes and the number of files where the Hub gives them.
- The refresh button reloads the list.
- Tick repos and click **To vast.ai** to send them whole to your vast.ai instance, or add them to its transfer
  list: see [Sending to vast.ai](HF-Manager-Sending-to-vast.ai#2-pick-what-to-send).

## One action on many repos

Tick repos and click **Actions** to download them, make them private or public, or delete them together. Every repo is
listed by name before anything happens.

> **Deleting is for good.** The files and their history are gone from the Hub and cannot be brought back.

<details>
<summary>More details</summary>

Since version 1.23.0.

| Action | What it does | At most |
| --- | --- | --- |
| Download | Downloads each repo into its own folder in your download folder, each as its own card in the Activity panel | 100 repos |
| Make private | Only you, or your organization, can see them | 200 repos |
| Make public | Anyone on the internet can see and download them. You type `public` to confirm | 200 repos |
| Delete | Deletes them forever. You type `delete` and the number of repos to confirm | 200 repos |

- **Only what the question lists is touched.** Right before each delete or **Make public**, the app looks the repo up again.
  One that was renamed, or deleted and made anew, is left alone.
- **Repos hidden by the filter** stay ticked. The question lists them too and marks them.
- **The result** says what became of each repo. Close the tab and you still find it in the Activity panel, under **Show
  result**, until the app is closed.
- **Not known** means the Hub gave no clear answer. The change may still happen: look again in a few minutes.
- **Cancel** stops before the next repo. What is done stays done.
- When the Hub rejects your token or says you ask too often, the rest is not tried.
- Only **Download** works for repos of someone else, or with a token that can only read.

</details>

## Favorites and recent

The row above the table has your **favorites** (the star) and the repos you opened **recently**. Click one to open
it. Add or remove a favorite from a repo's **⋮** menu here, or with the star at the top of its file page.
Since 1.16.0 a repo you rename here keeps its place in this row, and one you delete leaves it.

## Opening a repo

Click a name (or the folder button) to open its files: see [Working with Files](HF-Manager-Working-with-Files).
The arrow button opens it on huggingface.co instead.

## Managing repos

**New** creates a model, dataset, space or bucket. Each row's **⋮** menu can pin it, send it to vast.ai, rename or move it, make it private or public, duplicate it, and more.

<details>
<summary>More details</summary>

**New** (top right) creates a model, dataset, space or bucket: pick the type, the owner (you or an organization),
type a name and choose **Private** or not (it starts switched on). Spaces also ask for their SDK (Gradio, Docker or
static). The new repo opens straight away. **New** is greyed out until you add a token.

The **⋮** menu on each row has:

| Item | What it does |
| --- | --- |
| Add to / Remove from favorites | Pins it to the favorites row |
| Send to vast.ai... / Add to vast.ai transfer list | Sends the whole repo to your vast.ai instance, or collects it to send later (see [Sending to vast.ai](HF-Manager-Sending-to-vast.ai)) |
| Rename / transfer | A new `owner/name`. A different owner moves it to that organization. For repos the Hub keeps a redirect from the old address. |
| Make private / Make public | Asks first |
| Duplicate | Makes a private copy on the Hub under a new `owner/name` (`<name>-copy` in your account is suggested), then opens it. Repos only, not buckets. If the Hub is still copying the large files, the message says so: they appear over the next minutes. |
| Delete… | Deletes it forever. You must type its full name to confirm. |

Buckets are Hugging Face's S3-like storage: no git history, so changes apply at once, and moves and copies inside a
bucket run on the Hub without downloading anything.

</details>
