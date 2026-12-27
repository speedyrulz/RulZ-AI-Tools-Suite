---
id: datasets
title: Datasets
group: Datasets
families:
- all
settings:
- dataset_dir
- datasets
- trigger_word
- caption_dropout
- caption_dropout_keep_trigger
- cep_gamma
- caption_ext
- caption_lines
- max_token_length
- enable_buckets
- flip_augment
- folder_repeats
- resolutions
- resolution
- min_bucket_side
- max_bucket_side
- crop_augment
- crop_augment_min_px
- crop_augment_weight
- crop_bust_caption
- crop_bust_scale
- crop_face_caption
- crop_face_scale
- crop_skip_cover
- crop_skip_face_frac
- reg_dir
- reg_caption
- reg_per_epoch
- reg_weight
- train_frames
- train_video_mode
- video_resolution
- audio_loss_weight
- cache_dir
- recache
- skip_unreadable_images
replaces:
- Datasets
dropped:
- item: '''The Dataset tab'', ''the Train tab (Dataset section)'' as places'
  reason: classic layout; the new UI has the Datasets place and the dataset rows on Train
- item: Setting key training_maps_images that the pack attached to this section
  reason: the pack listed it, but the section's text does not mention it
summary: 'How to make, fill, check and combine datasets, plus the dataset settings: captions, buckets, auto crops, regularisation pictures, video clips and caches.'
---
A dataset is a folder of pictures, each with a caption file of the same name. Use the **Datasets** place to make and check them. Use the dataset rows on **Train** to choose which ones a run trains on.

## Your datasets

The list shows every dataset with a few thumbnails. It holds the folders in `datasets/` (where **Create dataset** puts new ones) and folders elsewhere that you added with **Add a folder**. Click one to open it.

- **Upload** sends images and their `.txt` or `.json` captions from the computer the browser runs on to the machine running RulZ AI Trainer. On the same machine it is a plain copy. A file with the same name is replaced.
- **Copy from a folder** copies the images and captions of a folder on that machine. Sub-folders are kept. Files the dataset already has are left alone.
- Each picture has its caption and the **Face ref** and **Body ref** ticks.
- **Train on this dataset** ticks it for training.
- Pictures can be `.png`, `.jpg`, `.jpeg`, `.jfif`, `.jpe`, `.webp`, `.bmp` or `.avif` files. Other picture types (`.heic`, `.heif`, `.tif`, `.gif`, `.jxl`) do not train. The dataset page, the start warnings and the log say how many are left out. Save them as JPG or PNG to train on them.
- A `.jfif` or `.jpe` beside a picture of the same name (`a.jfif` and `a.jpg`) is that picture's original. It does not train and is not counted, and the log names it. Alone, it trains like any picture. Versions before 5.29.0 did not read these two types, so the start warnings name a file that would stop the run: a regularisation picture without a caption, or an edit picture without a control picture.
- `a.jpg` and `a.png` in one folder both train with the caption `a.txt`. If they are different pictures, give each its own name and caption file. The start warnings, the log and **Check dataset** name them.
- **Delete dataset** works on an opened dataset, and only for folders made in `datasets/`. On Windows it moves the folder to the Recycle Bin. Where there is none (Linux, Docker, vast.ai) it deletes the folder for good. A Hugging Face zip dataset has **Forget** instead. A dataset a run reads is refused.

## Check dataset

**Check dataset** is in an opened dataset, under the Look consistency filter. It reads the pictures on the CPU and reports what hurts character LoRAs:

- Near-identical photos. Pick one to keep per group. **Move the others out** sends the rest to `excluded_by_look/`, and **Move all back** restores them.
- Photos with no face, several faces, or a face that is too small or cut off.
- A set that is nearly all frontal.
- Too few full-body or close face photos.
- Photos that would be upscaled at your training resolution.
- Pictures with the same name and different endings, which share one caption file.

It saves its report in the dataset (`.rulz_cache/check.json`). A later Check only reads changed pictures. A current report's first warning also shows with the start warnings.

## Several datasets in one run

On Train, tick the datasets a run trains on ([Datasets](setting:datasets)). Each one can have:

- Its own resolutions. With none picked, it uses the run's [Training resolutions](setting:resolutions).
- **Repeats**: how many times each of its images comes up per epoch. A dataset at 2 counts twice as much as one at 1.

Each dataset caches its latents in its own `.rulz_cache`, so it trains again without re-encoding whatever it is combined with. A config file lists them as `datasets:` entries (`path`, `resolutions`, `repeats`). A single `dataset_dir` still works.

## Captions

- [Trigger word](setting:trigger_word) is added to the captions, at the start of each one. A structured caption (FIBO's JSON, for example) takes it in its own field: for FIBO, in `short_description`.
- [Caption dropout](setting:caption_dropout) trains some pictures with no caption. [Dropped captions keep the trigger word](setting:caption_dropout_keep_trigger) makes the dropped caption the trigger alone: the dataset's own, else the run's.
- [Caption embedding noise](setting:cep_gamma) adds a little random noise to the encoded captions while training, so the model memorises its pictures less. Off by default; try 2.
- [One caption per line](setting:caption_lines) turns each line of a `.txt` file into its own caption.
- [Max caption tokens](setting:max_token_length) cuts longer captions off.
- [Caption file ending](setting:caption_ext) is `.txt` by default.

## Resolution and buckets

[Training resolutions](setting:resolutions) takes megapixel values. See [Training resolutions](topic:training-resolutions). [Aspect-ratio buckets](setting:enable_buckets) trains each picture at the size nearest its own shape. [Horizontal flip augment](setting:flip_augment) mirrors pictures and doubles the cache. [Repeats from folder names](setting:folder_repeats) reads kohya-style folder names such as `10_portraits`.

## Auto crops

[Auto crops](setting:crop_augment) adds face or head-and-shoulders crops of each picture as extra training items. It needs insightface. Its settings (crop sizes, captions, minimum size, skip rules and sampling weight) appear only when Auto crops is on.

## Regularisation pictures

[Regularisation folder](setting:reg_dir) trains pictures of the same kind of thing as your subject beside your datasets, so the LoRA changes less besides its subject. See also [Pictures per epoch](setting:reg_per_epoch), [Loss weight](setting:reg_weight) and [Caption for pictures without one](setting:reg_caption).

## Video clips

For video models, [Frames per training clip](setting:train_frames) turns video files into clips. [Clip frames](setting:train_video_mode) chooses real time or spread over the whole video. [Clip size](setting:video_resolution) sets a clip's size. LTX-2.3, LTX-2.5 and MiniMax H3 also have [Audio loss weight](setting:audio_loss_weight): clips in real time train with their own sound.

## Sound recordings

MiniMax H3 can also learn a voice from plain sound files in the dataset folder (`.wav`, `.mp3`, `.flac`, `.m4a`, `.aac`, `.ogg`, `.opus`). They need no video. Put a `.txt` of the same name beside each one with the exact words said. The Dataset page counts recordings beside video clips, and a folder of recordings only is a valid dataset. Other model families leave recordings out. This is experimental and not tested on the real weights. See [MiniMax H3](topic:minimax-h3).

## Cleaning up a dataset

In the new UI, a dataset's Pictures tab can filter the whole dataset: **Caption contains** (any case) and **Show** (All, No caption, Flagged by Check, Set aside).

**Set aside** moves one picture and its caption to `excluded_by_look` inside the dataset. That folder never trains, and nothing is deleted or overwritten. **Undo** in the message, or **Restore** under Show > Set aside, brings it back. If its name was taken meanwhile, it gets a numbered one. Face ref and Body ref ticks are removed and are not ticked again.

The **Captions** part of the Check tab lists captions used more than once, captions that are probably too long for the model, and words found in nearly every caption. It reads the caption files each time, so no check run is needed. Token counts are estimates.

## Ignoring parts of a photo

In the new UI, **Ignore areas** on a picture opens an editor. Paint over what training should not learn from, such as a watermark, a hand, another person or a logo. Painted parts add nothing to the training loss. The rest of the picture trains as usual, and the photo file is never changed.

The model still sees a painted area as context around the rest. So this makes learning it much less likely, and **guarantees nothing**.

- **Brush** paints, **Eraser** takes paint away, and the size slider sets the width. **Undo** takes back a stroke, **Clear** removes all paint.
- **Save** keeps the areas (Ctrl+S). Closing with unsaved paint asks first.
- Paint with a mouse, a pen or a finger. From the keyboard, with the painting area focused: arrow keys move the brush, Space or Enter paints a dot, Shift with an arrow paints a line. B and E pick the tool, `[` and `]` the size.
- The card shows the share, for example 12% ignored. Above 75% the editor warns: the rest of that photo then trains several times harder in each spot. A photo painted over completely is left out of the run.

The areas follow the picture through crops, mirroring and every training size. Region sweeps read the unpainted part alone. They go along when you set a picture aside and restore it, copy a folder or send the dataset to vast.ai. An upload takes a `<picture name>.mask` file too: pick it with the picture. An instance whose Trainer is too old to know them would train the painted parts too, so a send or a queued run does not start there: update it first (the Send dialog offers it). A queued run goes on to the next instance.

**Masked photos are left out of the identity loss, the element boost and the Isolation pairs**, and the run's log says so. Videos, edit pairs and regularisation pictures do not use painted areas. A photo that was replaced after painting does not use them either, and its card says so. This has not been tried yet on a real GPU or a rented instance.

## Caches

Latents, text embeddings, face and body analysis and region maps are cached. By default the cache lives in `.rulz_cache` inside each dataset folder ([Cache folder](setting:cache_dir)). [Force re-cache](setting:recache) rebuilds every cache. Use it only when a cache looks wrong.

## Pictures that cannot be read

A copy or upload that was interrupted can leave a picture cut off halfway. Before a run loads the model, it decodes every picture that is not in the cache yet, control and regularisation pictures too. If some cannot be read, it stops and names all of them, so you can replace them in one go. [Skip unreadable pictures](setting:skip_unreadable_images) trains without them instead, with a warning in the log. A picture whose start is already unreadable is left out with a warning either way. A control picture like that counts as one that cannot be read: it stops the run, or its pair is left out with the switch on.
