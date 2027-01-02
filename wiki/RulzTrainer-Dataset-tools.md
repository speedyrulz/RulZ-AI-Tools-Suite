# Dataset tools

![An open dataset: each picture with its Face ref / Body ref / Baseline ticks and its caption](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/RulzTrainer/docs/screenshots/07-dataset.png)

Upload, caption and check your pictures, and move out the ones that do not fit. This page names the classic UI's
**Dataset** tab; the new UI has the same tools under **Datasets**.

<details><summary>The Datasets page of the new UI (since 4.103.0)</summary>

The new UI is what the app opens with since 5.0.0. Each dataset has a page, which also opens as a side panel from the new UI's
Train page, with:

- captions that save as you type and warn when a caption changed on disk meanwhile
- **Captions in bulk**: find and replace or add a trigger word, with a preview and one undo
- Check, the Look filter, upload, copy and delete

</details>

The **Dataset** tab lists every dataset as a card with a few thumbnails:

- *Create dataset* makes a folder in `datasets/` on the machine running RulZ AI Trainer.
- *Add a folder* lists one you already have.
- *Remove from list* (in the opened dataset) takes it off the list again without touching its files.

Open a dataset to:

- **Upload** images, video clips, sound recordings (for MiniMax H3, since 4.121.0) and `.txt` / `.json` captions from
  the computer or phone your browser runs on to the machine running RulZ AI Trainer (a plain copy when it is the same
  machine, and the way in on a rented GPU): drop them on the upload box or click it to pick them.
  - Files go one at a time in 8 MB pieces (since 3.16.0).
  - When the connection drops, the piece is sent again after a pause and the files already sent stay, so a phone that
    loses signal for a moment does not lose the batch.
  - The box shows each file, the megabytes sent and the dataset they go into; keep the page open until it says
    *Uploaded* (it asks before you leave, and keeps a phone's screen on where the browser allows it, over https).
  - A file with the same name is replaced; other kinds of files are skipped and listed.
- **Copy from a folder** on the machine itself.
- **Edit captions** in the grid; they save to the `.txt` as you type.
- **Tick Face ref / Body ref**, see the loss watch's verdict on each image, and tick **Train on this dataset**.
- **Delete dataset** (since 4.67.0; only for datasets in `datasets/`). A confirmation shows its images, captions
  and size, and says where the folder goes:
  - On Windows it goes to the Recycle Bin. Windows still deletes it for good when it is bigger than the Recycle
    Bin's size limit (videos can be) or on a network drive.
  - Linux, Docker and vast.ai have no Recycle Bin, so there it is deleted for good.
  - It is unticked on the Train tab.
  - It is refused while a run going here, a queued run, a Fleet run or a Send still reads the dataset, or while a
    copy into it is under way.
  - Folders added with *Add a folder* only have *Remove from list*, and Hugging Face zip datasets keep *Forget*.

**Several datasets** can train in one run (tick them with **Train on this dataset**, or in the Train tab's Dataset
section). Each dataset has its own row with:

<details><summary>The settings of a dataset row</summary>

- **Own resolutions** (none picked: the run's training resolutions) and **Repeats**, how often each image comes up per
  epoch (a dataset at 2 counts twice as much as one at 1).
- **Loss weight** (above 0, default 1): multiplies the loss of every picture of the dataset, so 0.5 trains it half as
  firmly without changing how often it comes up.
- **Per epoch** (default 0 = every image times its repeats): at most that many pictures of the dataset per epoch, a
  fresh draw each epoch.
- **Trigger** (empty: the run's trigger word), **Is a** and **Kind** (auto, person, animal / thing or style): needed
  for LoRA Isolation, see below.
- **Control folder (edit pairs)**, shown for FIBO 2.0: the folder holding each picture before its edit, for edit
  training ([Training options](RulzTrainer-Training-options#edit-training-with-fibo-20-4220)).
- **Face probe prompt** and **Body probe prompt**, shown with LoRA Isolation (see
  [One likeness check per person](#one-likeness-check-per-person-4280)).

</details>

A folder of ordinary pictures of other subjects of the same kind can also train beside your datasets as a
regularisation set; that is set on the Train tab, not here
([Training options](RulzTrainer-Training-options#regularisation-dataset)).

<details><summary>Repeats from folder names, one caption per line, file formats, hidden files</summary>

- **Repeats from folder names** (`folder_repeats`, 3.35.0, off by default): a picture in a sub-folder named like
  `10_portraits` trains 10 times per epoch, times the dataset's own repeats; the nearest such folder counts, the
  dataset folder's own name never does.
- **One caption per line** (`caption_lines`, 3.35.0, off by default): each line of a caption file is its own caption
  and one is drawn each time the picture trains (video clips and JSON captions keep one).
- **Pictures that are cut off** (an interrupted copy or upload): before the model loads, a run decodes every picture
  that is not cached yet and names all that cannot be read in one message. It then stops, or trains without them when
  **Skip unreadable pictures** (`skip_unreadable_images`, off by default) is on.
  - A picture whose first bytes are already broken is left out with a warning either way. A control picture like that
    stops the run, or its pair is left out with the switch on.
- **Caption files** can be UTF-8, UTF-16 (PowerShell's `>`, Notepad's "Unicode") or Windows-1252.
- **Pictures** with a colour profile other than sRGB are converted to sRGB (3.35.0).
- **Large photos** train, also a phone's 200-megapixel ones. Only a picture of 420 megapixels or more is refused.
- **Picture types** that train: PNG, JPEG (`.jpg`, `.jpeg`, `.jfif`, `.jpe`), WebP, BMP and AVIF.
  - HEIC, HEIF, TIFF, GIF and JPEG XL pictures are not read. They are left out, and the dataset page, the start warnings
    and the log say how many of each type and name a few.
  - Save them as JPG or PNG to train on them. RulZ Image Preparer converts HEIC, HEIF and TIFF.
  - An original next to its converted copy (`IMG_1.heic` beside `IMG_1.jpg`) is not counted as left out.
- **`.jfif` and `.jpe` originals:** versions before 5.29.0 did not read these two types, so many folders hold one next to
  the JPG made from it.
  - Beside a picture of the same name (`a.jfif` and `a.jpg`, or `a.png`) it is that picture's original. It does not
    train, is not shown or counted, and the log names it. This also holds for control pictures, the regularisation
    folder and folders of likeness references.
  - Copies, zips and sends keep the file, and **Set aside** takes it along with its picture.
  - Alone, it trains like any picture. In a regularisation folder it then needs a caption, and in an edit dataset a
    control picture, or the run stops. The start warnings name such files before the run.
- **Two pictures, one caption:** `a.jpg` and `a.png` in one folder both train with `a.txt`. If they are different
  pictures, one of them has the wrong caption. The log, the start warnings and **Check dataset** name them.
  - Give each its own name and caption file. If they are the same picture, keep one, or it trains twice.
- **Hidden files and folders** inside a dataset never train (v2.46.0): any name starting with ".", such as a NAS's
  `.thumbnails` or `.@__thumb` folders, macOS's `._` copies or a tool's cache.

</details>

## Datasets from a Hugging Face zip (4.35.0)

Keep a big dataset as a password-protected `.zip` in a Hugging Face repository (a private one works) and the Trainer
fetches it instead of you uploading the pictures every time. One zip holds one dataset.

- **Add from Hugging Face zip** (beside *Add a folder*, on the Dataset tab and in the run's dataset list) takes one or
  more rows of link, dataset name and password.
  - The link is the file's page or download link on huggingface.co, or an `hf://datasets/<owner>/<repo>/<file>`
    address; it must end in `.zip` or `.7z`.
  - The zip then shows in the lists as `datasets/<name>`, marked *on Hugging Face, not on this PC* until it is
    downloaded.
- **Send to vast.ai** has the instance download the zip from Hugging Face and unpack it there: nothing uploads from
  your computer.
  - Before each send the Trainer asks Hugging Face whether the zip changed; a zip the instance already has (same
    checksum) is not fetched again.
  - Cancelling the send stops the unpacking on the instance.
- **Download here** unpacks it on this computer, for runs here.
  - If you edited its captions since, it asks before replacing them.
  - A run on this computer is refused while one of its datasets is a zip that is not here yet or is still downloading.
    The Fleet queue refuses such runs too and points to *Send to vast.ai*.
- **Passwords** are kept only on the computer running the page, in a private file in your user folder (plain text,
  readable by your user only), never in run settings, reports or logs.
  - An instance gets the password only while it unpacks.
  - The dialog warns when the page runs on another machine (an instance's own page), since the password is then saved
    there.
- **Private repositories** use your Hugging Face sign-in on this computer (`hf auth login` or `HF_TOKEN`). The token
  never goes to a rented instance: it only gets a short-lived download address.

<details><summary>How to make the archive: AES-256, .7z</summary>

- **Make the zips with AES-256** (7-Zip: *Encryption method* AES-256).
  - The older ZipCrypto method (7-Zip's default for `.zip`) is unpacked with 7-Zip on Windows or `unzip` on Linux when
    they are there; otherwise it crawls at about 1 MB/s, and the progress says so.
  - The zip must be uploaded with the Hugging Face upload (stored with LFS/Xet), as every large file is.
- **.7z works too (4.36.0).** The link may point to a `.7z` instead: plain, AES-256, or AES-256 with *Encrypt file
  names*.
  - It unpacks fast (no slow mode like ZipCrypto) under the same checks as a zip.
  - It needs the `py7zr` package, which install.bat installs; an older install and the instance get it by themselves
    the first time.
  - Split archives (`.7z.001`) are not taken.

</details>

*Not tried yet with a real private repository or a real rental: built and tested against stand-ins, with the
Hugging Face lookup checked live on a public file.*

## Cleaning up a dataset (new UI)

Find pictures by their caption or by what Check found, set single ones aside and bring them back. Nothing is deleted.

<details>
<summary>More details</summary>

These are on a dataset's **Pictures** and **Check** tabs under **Datasets** in the new UI.

- **Filter.** **Caption contains** looks in every caption of the dataset, in any case. **Show** picks All, No caption,
  Flagged by Check (face, size or near-duplicate findings of the last check) or Set aside. Both apply together.
- **Set aside.** Moves a picture and its caption to `excluded_by_look/` inside the dataset, which never trains. A
  caption you are still typing is saved first; if it cannot be saved, the picture stays where it is.
- **Undo and Restore.** **Undo** in the message brings back what you just set aside. **Restore**, under Show > Set
  aside, brings one picture back later. Nothing is overwritten: if the name was taken meanwhile, the picture gets a
  numbered one (`a_2.png`). Face ref and Body ref ticks are removed when you set a picture aside; tick them again
  yourself.
- **Captions on the Check tab.** Lists captions used on more than one picture, captions that are probably too long for
  the chosen model (token counts are estimates), and words in nearly every caption (90% or more of at least 10
  captions, without the trigger word and words like woman, man or person). No check run is needed. There is no
  missing-trigger warning, because the app adds the trigger itself.

</details>

## Ignore areas: paint over parts of a photo (new UI)

Paint over a watermark, a hand, another person or a logo, and training learns nothing from that part. The photo is never changed. The model still sees the painted area around the rest, so this reduces learning it and guarantees nothing.

<details>
<summary>More details</summary>

**Ignore areas** on a picture (under **Datasets**) opens an editor the size of the window.

- **Tools.** Brush, Eraser, a size slider, Undo, Clear and Save (Ctrl+S). Closing with unsaved paint asks first.
- **Mouse, touch and keyboard.** Drag to paint. With the painting area focused, arrow keys move the brush, Space or
  Enter paints a dot and Shift with an arrow paints a line. B and E pick the tool, `[` and `]` the size.
- **On the card.** The share shows as, say, 12% ignored. Above 75% the editor warns: the rest of that photo then
  trains several times harder in each spot. A photo painted over completely is left out of the run.
- **In training.** Painted parts add nothing to the loss. The areas follow the picture through face and bust crops,
  mirroring, every training size and *Reduce the background sent through the model*, also on two GPUs and in a
  parallel race. Region sweeps read the unpainted part alone.
- **They travel with the photo.** Set aside and Restore, Copy from a folder and a send to vast.ai take them along.
  An upload takes a `<picture name>.mask` file too: pick it with the picture. An instance whose
  Trainer is too old to know them would train the painted parts too, so a send or a queued run does not start there:
  update it first (the Send dialog offers it). A queued run goes on to the next instance.
- **Where they are kept.** `ignore_masks/<picture name with its ending>.mask` inside the dataset folder. A photo
  replaced after painting does not use its old areas, and its card says so.
- **Not covered.** Masked photos are left out of the identity loss, the element boost and the Isolation pairs, and the
  run's log says so. Videos, edit pairs (FIBO 2.0) and regularisation pictures do not use painted areas. Likeness
  references still read the whole photo.
- *Not tried yet on a real GPU or a rented instance: tested with small runs on the CPU.*

</details>

## Look consistency filter (face and body outliers)

Finds the pictures that don't look like the rest of your dataset, so you can move them out. Nothing is deleted.

<details><summary>Scan, mark and move out, step by step</summary>

After Fizgig's tool.

1. Open the dataset, expand **Look consistency filter** and choose **Face outliers** or **Body outliers**.
2. Tick **Baseline** on 3 or so pictures that show exactly what you want (a front-facing face; the body you want).
3. **Scan.** Every picture is compared with the baselines and listed worst first.
   - **Face** uses the same ArcFace model as the probes: 0.45 and up is a solid match, 0.30 to 0.45 drifting, under 0.30
     likely off-look or someone else.
   - **Body** uses the DINOv2 body window; those scores sit close together, so it reads off the scan's own median and
     fence, with no 0.25 floor.
     - A picture that does not show the neck to mid-thigh gets no score.
     - The body filter has its own baselines, marks and saved scores, and runs on the *SAM 3 / NLF device* (Train tab,
       Identity similarity).
   - The scores are saved in the dataset (`look_scores.json`, and `look_scores_body.json` for the body), which is what
     **Warm up look outliers** reads.
4. **Auto-suggest** marks the pictures under the fence: the median minus 1.5 times the interquartile range of the scores,
   never under 0.25 for faces, and only when at least 4 pictures got a score. Tick or untick others by hand. **Clear
   marks** removes the marks.
5. **Move marked out** moves them, with their captions, to `excluded_by_look/` inside the dataset. That folder is never
   trained on, nothing is deleted, and **Move all back** restores everything.

On the Train tab, **Warm up look outliers** keeps unusual-but-real pictures in the dataset but eases them in: they start
at a lower loss weight and reach full weight after a few epochs, while the identity forms from the typical pictures.

</details>

## Check dataset (since v4.18.0)

Looks for what is known to hurt a character LoRA: near-identical photos, missing, small or cut-off faces, too few full-body shots and pictures too small for the training size. Runs on the CPU and changes nothing by itself.

<details><summary>What it looks for, and how the report works</summary>

Open a dataset and expand **Check dataset**, then press **Check**. It looks for:

- **Near-identical photos.** A LoRA tends to copy photos it sees twice.
  - The same copy detector as the copy check compares every pair, and pairs above its limit (0.50, or a little above
    the set's own typical best match when the whole set already looks alike) are grouped.
  - Each group shows thumbnails; pick the one to keep and **Move the others out** (they go to `excluded_by_look/` with
    their captions; **Move all back** in the Look consistency filter restores them).
  - Since 4.78.2 one press finds every group: the typical best match is worked out with the copies already found set
    aside, so a set full of copies no longer hides most of them behind a raised limit (before, such a set needed
    Check, move, Check again, round after round).
- **Faces.** Photos with no face, several faces of similar size, or a face that is too small (under 48 pixels) or cut
  off by the frame, the spread of face sizes, and how many faces look frontal (up to 20 degrees of turn), three-quarter
  or in profile (from 60 degrees); the turn is a rough guess from the five face keypoints.
- **Framing.** How many photos are headshots, waist-up or full body.
- **Resolution.** Photos that would be upscaled more than 1.25x at the Train tab's training resolution, and how many
  size buckets the set makes.
- **Shared captions.** Pictures with the same name and different endings (`a.jpg` and `a.png`), which train with one
  caption file.

**The report:**

- Warnings sit at the top, and the first one is also listed with the start warnings before a run starts while the
  report is current (starting never runs the check, and a report is out of date once a photo is added, removed or
  changed).
  - On a 20-photo set the first check took about 30 seconds and a repeat about 3 seconds: results are kept in the
    dataset's `.rulz_cache` folder (`check.json`), and only changed photos are read again.
  - The check changes nothing by itself.

</details>

## LoRA Isolation

Keeps your character's face off everyone else in a picture. With it, almost no strangers took on the subject's look in Fizgig's test.

**Prompt with the joined trigger word** afterwards: `gwelt, a man` trains as `gweltman`.

<details><summary>What it adds, and what it costs</summary>

A character LoRA tends to put its subject's face on everyone else. Fizgig measured on Krea 2 with two people in one
LoRA: **48 of 50 strangers looked like the subject with a normal LoRA, 0 of 50 with Isolation**, with the subject's own
likeness unchanged. Turn on **LoRA Isolation** (Train tab) and RulZ AI Trainer adds:

- **DOP**: every second step each picture also trains with its trigger removed, held to what the model predicts without
  the LoRA, so without the trigger the LoRA changes nothing. `gweltman at a cafe` becomes `a man at a cafe`, and
  `gweltman, a young man walking` becomes `a young man walking` (before 5.29.0: `a man, a young man walking`).
  In doubt the word is swapped: `rexodog, a red dog leash` becomes `a dog, a red dog leash`.
- **A fused trigger**: `gwelt, a man` trains as `gweltman`. **Prompt with the joined word** in ComfyUI. Your caption files
  are never changed.
- **Side-by-side pairs**: each person gets 16 pictures of their photo next to a generated stranger, so the LoRA learns
  that the stranger stays a stranger.

  Since 4.42.0 (after Fizgig) their captions end "a split-screen diptych of two separate close-up portraits", and only
  the stranger themself trains on their half, not their background (a person mask per stranger), so a LoRA with two
  people in one picture no longer draws them split down the middle.
- **Several subjects**: one dataset each, each with its own trigger, balanced so they train equally often. A second
  person in the LoRA helps even if you only care about one.

With an Automagic or Keel optimizer, Isolation trains with AdamW instead (3.35.0, after Fizgig): its pull-back every
second step made Automagic lower its rate to the floor, so learning stopped. Start and the log say so.

- Under AdamW your learning rate is used when it is 1e-3 or less, else 2e-4, and the optimizer's min and max lr do
  nothing.
- Since 4.30.0 the **Keep Automagic / Keel** switch (`isolation_keep_optimizer`, experimental, off by default) trains
  the pick as picked, within its own min and max lr. Keel under Isolation has not been measured: watch the lr in the
  log.

It takes about 1.5 to 2 times as long to train.

Each dataset row has a **Kind**: a person gets everything, an animal or thing the fused trigger, a style keeps its
trigger as written.

With one dataset you can also say it in Isolation's own boxes, **Subject is a** (man, woman, dog) and **Kind**. They count
where the dataset's row says nothing; with several datasets only the rows count. Before 5.29.0 these two boxes did nothing
in a run started from the page. A run you resume keeps the joined word it was trained on: the log says so.

A trigger that already ends in a class word, such as `gweltman`, is used as written. But `emmaroman` only happens to end in
"man": when most captions open with another class (`emmaroman, a woman in red`), it trains as `emmaromanwoman`. One odd
caption is not enough: they must be more than a third of the captions with the trigger. A class you set yourself wins over
the captions.

Measured by Fizgig; not yet measured on RulZ AI Trainer's own runs.

</details>

### One likeness check per person (4.28.0)

With two or more people in one Isolation run, each person gets their own references, scores and best file.

<details><summary>How it works, and what is not in it yet</summary>

With two or more people in an Isolation run and likeness probes on, each person gets a likeness check of their own
(`likeness_per_person: auto`, the default; `off` keeps one check over everyone's photos). Before, a single check mixed
the people's reference photos, so a test picture of one person that looked like the other still scored well.

- **References**: the **Face ref** and **Body ref** photos you tick are split by which person's dataset folder holds
  them. A reference outside every person's folder, or a person with none, stops the run at start with a message saying
  what to tick.
- **Probe prompts**: each person's come from the run's probe prompt with that person's joined trigger in place of the
  other's.
  - A dataset row can set its own **Face probe prompt** and **Body probe prompt**; it must name that person alone.
  - A preset picked without a run trigger word reads "the character, ...": since 4.30.0 that becomes each person's
    joined trigger.
  - Keep the rest of the prompt generic ("a person"), since every person's copy gets the same words.
- **Per person**: their own 0-100 scale, their own line on the Monitor's likeness graph and
  `<job>_best_<person>.safetensors` when the best checkpoint is kept.
- **The run's own best, early stop, learning-rate control, curriculum and resolution step-up follow the weakest
  person.** While a person has no usable score at a probe, the run decides nothing that round.
- **Bleed**: each person's test pictures are also scored against the other people's faces. The Monitor and the run
  report show it; it decides nothing.
- Probe time grows with the number of people (two people: about twice as long per probe).
- **Not yet in this mode** (the run stops at start and says so): identity loss, identity alignment, reward steps,
  self-training, background probes, in-process races, seed soup, the probe noise check, the block audit and the
  anchored body score.
  - Probes render on the training machine, not on a remote render helper.
  - Fleet races on vast.ai still work.
  - Not yet tried in a real training run.

</details>
