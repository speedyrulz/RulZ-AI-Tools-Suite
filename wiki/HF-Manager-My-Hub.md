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

## Storage report

See how much space a repo's large files take, and which ones no branch, tag or pull request uses any more. Choose
**Storage report** in a repo's **⋮** menu here, or in the gear menu on its file page. Making the report deletes
nothing.

<details>
<summary>More details</summary>

Since version 1.24.0, for your own models, datasets and Spaces and those of your organizations. Buckets keep no old
versions, so they have no report.

- **Not used any more** lists old versions, the largest first. An earlier commit can still be downloaded because of them.
- **Files younger than 7 days** are left out of that list, because they may belong to an upload that is not finished.
- **Possible name:** the Hub tells files apart by their content and gives one name for each. A file may have had others.
- **Sizes stand there twice:** as this app writes them, and as huggingface.co does (1 GB is 1000 MB there). Compare the
  second one with the storage in the repo's settings on huggingface.co. The Hub's own numbers can lag behind.
- **No report** appears when any part of the check fails, or when the repo changes meanwhile, because a wrong list would be
  dangerous. Click **Check again**. A repo with very many branches, tags or pull requests can need more requests than the
  Hub allows.
- **"The Hub's two lists do not agree"** means the numbers may be wrong. Nothing can be deleted from that report.

</details>

### Delete old files for good

In the report, tick files under **Not used any more** and click **Delete for good...**. Check the list, tick that nothing
else is uploading to the repo, and type the repo's name.

**This cannot be undone.** The files can never be downloaded again, also not from an old commit that still shows them.

<details>
<summary>More details</summary>

Since version 1.26.0. You need a token that may write to the repo.

- **Nothing is ticked for you.** You can delete up to 1,000 files at a time.
- **The app checks everything again** right before it deletes. If the repo or one of the files has changed since the
  report, it deletes nothing and says why.
- **Uploads:** the app does not delete while it, or the attached vast.ai instance, writes to the repo, and it writes
  nothing to the repo while it deletes. When one of these uploads was cut off and may still arrive, the app waits 10
  minutes. It cannot see other computers, notebooks, other instances or a second copy of this app, so stop those
  uploads yourself.
- **The history is not rewritten.** Commit IDs, branches, tags, pull requests and your clones stay as they are.
- **Cancel** works until the app sends the deletion. After that, it can only be watched.
- **The result** lists what is gone, and says whether every branch, tag and pull request still has the same commit. Open
  it again with **Show result** in Activity.
- **"Still there"** means that the Hub has not removed the file yet, or will not. Do not upload to this repo
  meanwhile: a new copy of the same content could be deleted too. The app refuses to write to the repo until a new
  report shows that the files are gone, or for one hour. A second copy of the app does not know that. The storage number
  on huggingface.co can take longer.
- **If the app closes meanwhile,** make the storage report again to see which files are gone.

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
| Storage report | Shows which large files nothing uses any more, and can delete them for good: see [Storage report](#storage-report). Your own repos only, not buckets |
| Delete… | Deletes it forever. You must type its full name to confirm. |

Buckets are Hugging Face's S3-like storage: no git history, so changes apply at once, and moves and copies inside a
bucket run on the Hub without downloading anything.

</details>
