# RulZ Image Preparer

Cleans up and crops a set of pictures before you use them to train an AI model. Drop in a folder of images, move
three sliders, check the result on any picture, and save them all in one go. Or type what you want, such as
"face", and crop every picture to it. Everything runs on your own PC; nothing is
uploaded.

![The main window with a set of pictures and the three sliders](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/image-preparer/screenshots/01-grid.png)

## What it does

- **Color noise removal:** gets rid of the colored speckles (red, green and blue blotches) you see in photos taken
  in low light. Only the color is smoothed, so detail stays sharp.
- **JPEG artifact removal:** removes the damage JPEG compression leaves behind: little 8×8 squares, halos around
  edges and blocky color. Pick **Balanced** (a fast filter) or **Best quality (AI)** (an AI model that runs on an
  NVIDIA graphics card and does a much cleaner job).
- **Detail recovery:** sharpens fine detail back up after the clean-up, without making leftover noise worse.
- **One setting for all, or per picture:** the sliders on the main screen apply to every picture. Open any picture
  to give it its own values.
- **Copy and paste settings:** give several pictures the same values as another one.
- **Sizes and look-alikes:** each card shows its size, pictures too small for your training size are marked, and a
  filter shows only those, the look-alikes, the ones with own settings or the ones that could not be opened.
- **Before and after:** compare the original and the cleaned picture side by side, or with a divider you drag
  across.
- **Shadow areas:** paint over a shadow and it's brightened to match the light around it, keeping texture,
  contrast and color, with the edge blended in.
- **Remove brush:** paint over a watermark, a date or text and an AI model fills the area, on your processor. What was
  hidden is made up, so don't use it on eyes, faces or text you need, and only on pictures you have the right to change.
- **Auto crop:** type what to crop (a face, a dog, a car) and an AI model (SAM 3.1) finds it in each picture.
  Preview the crop, then crop and save them all, optionally cleaning them up in the same press.
- **One crop per match:** in Auto crop, **Each match separately** saves every match (every face, say) as its own
  numbered file. Click a box to leave it out or adjust it. No captions are copied to these crops.
- **Crop box by hand:** drag the crop box's edges and corners, move it, or draw one. This needs no AI.
- **Save all** (or **Save selected**): writes the pictures, each with its own settings, to a folder you choose. Your originals are never
  changed. Caption files (`.txt`) are copied with their pictures.
- **Phone photos:** HEIC, HEIF and AVIF pictures open too, and are saved as JPG, or as PNG when they have
  transparency.
- **File types:** by default TIFF is saved as PNG, because RulZ Trainer doesn't read TIFF, and `.jpe` and `.jfif`
  become `.jpg`, because RulZ Training Captioner and some other programs don't take them. You can keep each picture's
  type instead.
- **Camera details:** re-saved JPG, PNG and WebP pictures keep the camera details (make, model, dates, exposure, lens)
  but never the GPS location, thumbnails or the camera maker's notes; pictures copied unchanged keep everything.

## Start here

| If you want to… | Read |
| --- | --- |
| Install it and set up the AI mode | [Getting Started](Image-Preparer-Getting-Started) |
| Know what each slider does and when to use it | [Clean-up Options](Image-Preparer-Clean-up-Options) |
| Compare, fine-tune and save your pictures | [Comparing and Saving](Image-Preparer-Comparing-and-Saving) |
| Brighten shadows in a picture | [Shadow Areas](Image-Preparer-Shadow-Areas) |
| Take away a watermark, a date or text | [Remove Brush](Image-Preparer-Remove-Brush) |
| Crop pictures to something you describe | [Auto Crop](Image-Preparer-Auto-Crop) |
| Find where settings and files are kept | [Settings and Data](Image-Preparer-Settings-and-Data) |
| Fix a problem | [Troubleshooting](Image-Preparer-Troubleshooting) |

## Requirements

- Windows 10 or 11
- Python 3.10 or newer: the launcher installs it for you if it's missing
- About 440 MB of disk space for the app (about 160 MB to download)
- **Only for Best quality (AI) mode and Auto crop's search** (cropping to boxes you draw needs none of this): an NVIDIA graphics card (GeForce 20-series or newer, RTX 50-series included)
  with an up-to-date driver, and a few GB more for the AI parts (about 3 GB to download, plus 1.7 GB for Auto
  crop's model). Without a supported card the AI features still run, but very slowly.
- **Only for the Remove brush:** a 209 MB model download (and onnxruntime, about 20 MB) and about 1.3 GB of free
  memory while it fills. It runs on the processor: no graphics card is needed.

## Links

- Source code: <https://github.com/speedyrulz/RulZ-AI-Tools-Suite/tree/main/apps/RulZ-Image-Preparer>
- Full technical README: [README](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/RulZ-Image-Preparer/README.md#readme)
- Report a bug or request a feature: [Issues](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/issues)
- License: MIT. The RulZ name and logo are excluded from it (see [LOGO-NOTICE](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/RulZ-Image-Preparer/LOGO-NOTICE.md)).
  The AI models are by their authors: [FBCNN](https://github.com/jiaxi-jiang/FBCNN) under Apache-2.0, and
  SAM 3.1 by Meta under the SAM License. The Remove brush runs
  [big-LaMa](https://github.com/advimman/lama) (the model file is labelled Apache-2.0 by
  [its publisher](https://huggingface.co/smile-forge/big-lama-onnx)) with onnxruntime (MIT).

## What's new

| Version | Highlights |
| --- | --- |
| **0.19.6** | **Small fixes to the screens.** The small pictures at the bottom of **Auto crop** no longer overlap while they load. **Custom** is a badge on the picture, so the values on its card are no longer cut off. |
| **0.19.5** | **Fixes from an audit of the screens.** Removing pictures that have painted areas, a crop box or their own values asks first. When pictures in the output folder would be replaced, Enter cancels, and the button says that pictures are replaced. Auto crop opens in **What to crop**, the card Enter would open is marked, and Shift+Left and Shift+Right move the compare divider. Screen readers hear the names of the pictures and of the Auto crop controls. |
| **0.19.4** | **Smaller install.** A new install downloads about 160 MB instead of 330 MB. A copy you already have keeps what it has. |
| **0.19.3** | **Speed fixes from an audit.** With many pictures in the list, the thumbnails of the cards you see are read first, also after you scroll, instead of after all the ones above them. |
| **0.19.2** | **Fixes from an audit of the screens.** **Clear list** and **Replace files?** have **No** as their default. Left and Right on a switch such as **Balanced / Best quality** choose there instead of opening the next picture. Sliders and boxes have names for screen readers. |

<details>
<summary>Versions 0.12.3 to 0.19.1</summary>

| Version | Highlights |
| --- | --- |
| **0.19.1** | **Fixes from an audit.** A PNG or WebP with see-through parts that is named `.jpg` keeps them: it is saved as `.png`. CMYK pictures keep their right colors. The Adobe RGB mark of camera photos and the color profile of gray PNGs are kept. Crop uses the picture as it is now, also after you turned it elsewhere. Saving WebP and adding many pictures are faster, and closing no longer hangs when a drive went away. |
| **0.19.0** | **Remove brush.** Open a picture, choose **Remove** beside **Shadow** (or press **R**) and paint over a watermark, a date or text: it is filled when you let go. The fill is also in the thumbnails, **Save all**, **Save selected** and **Auto crop**, and the mark is never saved unfilled. A one-time setup downloads a 209 MB model that runs on the processor, without a graphics card. What was hidden is made up: don't use it on eyes, faces or text you need, and only on pictures you have the right to change. The background workflow step does not use it ([Remove Brush](Image-Preparer-Remove-Brush)). |
| **0.18.0** | **One crop per match.** In **Auto crop**, **Matches** has a third choice, **Each match separately**: every match gets a numbered box and its own file (`photo_1`, `photo_2`). Click to leave one out, drag to adjust it. **At most** and **Smallest match** limit how many count, and near-duplicates count as one unless you tick **Keep near-duplicates**. Captions are not copied to these crops. Files of an earlier run with higher numbers are pointed out, never deleted ([One crop per match](Image-Preparer-Auto-Crop#one-crop-per-match)). |
| **0.17.0** | **Fix the crop box by hand.** In **Auto crop**, drag the box's edges and corners, move it, or draw one, also where nothing was found. **Back to found box** and **Ctrl+Z** undo it. A box set by hand stays when you change words or padding, snaps to **Divisible by**, and is remembered when you close the app. You can crop by hand without setting up the AI: pictures without a box are then skipped and counted ([Set the box yourself](Image-Preparer-Auto-Crop#set-the-box-yourself)). |
| **0.16.0** | **HEIC and AVIF.** Phone photos (`.heic`, `.heif`) and `.avif` pictures can now be added, cleaned and cropped. They are saved as JPG at quality 97, or as PNG when they have transparency, with either **File types** choice; your originals are never changed. HDR photos become normal colors, and only the main picture of a burst or live photo is used. A HEIC file named `.jpg` opens too. **Update** in the launcher installs the two new packages; run from source, the start file does it ([HEIC and AVIF](Image-Preparer-Comparing-and-Saving#heic-and-avif)). |
| **0.15.0** | **Selections, sizes and look-alikes.** Right-click a card to **Copy settings**, **Paste settings** onto the selected pictures (**Ctrl+C** / **Ctrl+V**) or **Save selected**. Cards show each picture's size, and **Small** marks the ones too small for the **Training size** you choose. A **Show** filter lists only the too small, look-alike, own-settings or unopenable pictures; hidden ones stay in the list, and **Save all** still saves them. **Select all but the largest** picks the others of each look-alike group, so you can look and then remove them from the list; no file is deleted ([Sizes, filters and look-alikes](Image-Preparer-Comparing-and-Saving#sizes-filters-and-look-alikes)). |
| **0.14.0** | **Your work is remembered.** The list of pictures, their own values and painted shadow areas are still there when you start the app again. A card says **Not found** when its file isn't there (the settings are kept) and **Changed** when the file is different from before. **Save all** and **Auto crop** leave out pictures that are not found and say how many. A second window starts empty and is not remembered. When another RulZ app sends pictures to a restored list you haven't touched, the app asks whether to add them or start fresh ([The list is kept](Image-Preparer-Comparing-and-Saving#the-list-is-kept)). |
| **0.13.0** | **Ready for training, captions included.** A new **File types** setting, on the main screen and in Auto crop: **Training-ready** (the default) saves TIFF as PNG and `.jpe` and `.jfif` as `.jpg`, types RulZ Trainer skips; **Keep each picture's type** works as before. Only the first page of a multi-page TIFF is kept when it becomes PNG, and a converted picture keeps the camera details without the GPS location. **Save all** and **Auto crop** now copy each picture's `.txt` caption, and ask before replacing captions that have other text. Saved pictures no longer share a name with different types (`a.jpg` and `a.png` become `a.jpg` and `a_prepared.png`), nor take the name of another picture or video already in the folder. The workflow step also turns TIFF into PNG. |
| **0.12.6** | **Fixes from an audit.** The app starts, and says what is wrong in the AI setup, when the folder for the AI models can't be made (for example a link to a drive that isn't connected); before, it didn't open at all with **Best quality (AI)** on. When pictures fail, **Save all** and Auto crop give the reason in plain words and say how many more failed than the 10 they list. A floating-point TIFF with values such as 0 to 255 is refused with a message instead of being saved as solid white. A PNG with a harmful color profile can no longer fill the memory. With an older PySide6, the light/dark switch changes the logo and its own button too. Tick boxes show their check mark also when the Windows user name has an apostrophe. All files of the SAM 3.1 download are now checked, not only the largest, and updating replaces an old version of OpenCV with a known security hole. |
| **0.12.5** | **Less memory, from an audit; the pictures come out the same.** On the graphics card, **Auto crop** takes about 1.6 GB instead of 2.3 GB while it searches (1.8 GB for a moment when you type new words), and no longer climbs to 3 GB or more on pictures with many matches; **Best quality (AI)** takes about 0.6 GB instead of 0.8 GB. In normal memory, lifting **shadow areas** in a 24-megapixel photo needs about 0.6 GB instead of 1.4 to 1.7 GB, **Best quality** about 0.5 GB instead of 0.8 GB, and saving with a color profile up to half as much. An open 24-megapixel photo with only **Color noise removal** or **Detail** on holds about 0.3 GB less. In exchange, the first picture searched for new words takes about a quarter of a second longer, and the full result of moving one of those two sliders on such a photo about a tenth of a second. |
| **0.12.4** | **Auto crop tries other settings much faster.** Pressing **Preview** again after changing **Confidence**, **Mask threshold** or which matches to use no longer runs the AI again on pictures it has just checked (that took about a quarter of a second a picture on an RTX 5060 Ti); the result is exactly the same. New words, or closing Auto crop, start afresh, and in very long lists (over about 100 pictures) the later pictures are still checked again. **Best quality (AI)** cuts some picture sizes into fewer pieces: 768 × 768 is cleaned about 17% faster and 1280 × 720 about 6%, while many sizes, such as 1920 × 1080, take the same time. A few pixels where pieces meet can differ slightly from before, and small pictures no longer have such joins at all. |
| **0.12.3** | **Faster, from a speed audit.** **Save all** takes about half the time (six 24-megapixel JPEGs with every slider at 50: 7 seconds instead of 13 on a 4-core PC), and cleaning one such picture, without the saving, takes about a third. In the editor a slider change and a brush stroke on a big photo show about two to three times sooner, and painting and dragging the before/after divider are smoother. Photos are saved as PNG and 16-bit TIFF two to five times faster, in files of about the same size or smaller; a 16-bit TIFF photo is now stored without compression when compressing would only make it bigger. Cleaning also needs less memory. The pictures come out exactly as before. |

</details>

<details>
<summary>Older versions</summary>

| Version | Highlights |
| --- | --- |
| **0.12.2** | **Faster and lighter, from an audit.** Cleaning a black-and-white picture with **Balanced** takes less than half the time, a crop with **Color noise removal** on about half, and a painted PNG is no longer read twice by **Save all**. Cleaning needs up to half the memory. Closing **Auto crop** after a crop frees the pictures' search results (they used to pile up until the app closed), and so do **Save all** and the setup windows. Cropping again with another padding or shape no longer searches the pictures again, also without a **Preview** first, and going quickly along the strip shows the picture you stop at straight away. **Undo** of a brush stroke is instant however many there are. Color pictures come out exactly as before; a black-and-white one can differ by one brightness step (of 256) in a few pixels. |
| **0.12.1** | **Fixes from an audit.** The app no longer closes by itself, losing the list and painted areas, when a **Preview** in Auto crop ends at an unlucky moment, or when you start **Save all** or **Crop…** again right after **Cancel**: it now waits until the cancelled one has stopped. **Close** in Auto crop is immediate after a cancelled crop too, and **Preview** tries pictures that failed again. A brush stroke isn't carried over to the next picture or lost to a right-click, and painting beside the picture paints nothing. Leaving **Best quality** while it still loads frees the graphics card's memory. Some BMP, 16-bit TIFF, BigTIFF and grayscale PNG files came in see-through, dark, as a negative or without their transparency, and are now right; the few kinds of TIFF that can't be read correctly now say so instead of being saved scrambled or black. A damaged saved setting no longer keeps the app from starting, and the start file finishes an install that failed the first time. |
| **0.12.0** | **A workflow step without the window.** The workflows of the coming RulZ AI Studio can crop around your words and clean pictures up (light or strong) in the background, with the same code as **Save all** and **Crop all**, so the files come out the same. A picture in which nothing is found is left out or kept whole, as the workflow says, and none of the window's saved settings are used. Nothing changes in the window, and there is nothing new to use until the workflow screens come. |
| **0.11.1** | Testing without interrupting you, for Send to as well: pictures sent by an app a coding agent is testing are added without the window coming in front of your work, and Send to Training Captioner from such a test says so too. A send of your own brings the window forward as before. |
| **0.11.0** | Testing without interrupting you: when a coding agent such as Claude starts the app to test it, it sets `RULZ_BACKGROUND=1`, and the window then opens minimized on the taskbar without taking the keyboard focus. Started the usual way, nothing changes. |
| **0.10.0** | **Send to.** Takes pictures sent by the Image Crawler, the Image Organizer and the Image Tournament, and after **Save all** a **Send to Training Captioner** button hands on the output folder. Needs launcher 1.44.0 or newer, which asks first. See [Send to](Settings-and-Launcher-Updates#send-to). Adding a folder no longer goes round when a junction (folder link) inside it leads back to a parent folder. |
| **0.9.3** | Best quality's model loads faster: the step before the first cleaned picture took up to about 11 seconds on a busy PC and now takes under half a second. The results are exactly the same. Best quality and Auto crop were also tested with the real models on a graphics card and in the app's window. |
| **0.9.2** | Fixed: when an output file is a link, a save that was cut short could leave a temporary `.part` file in the folder the link points to; it is now cleared (only that file's own, since the folder may be shared). Replacing a hidden or system file keeps it hidden or system. |
| **0.9.1** | Fixed: if the full-size result failed after you went back to earlier settings, the quick draft of the other settings stayed on screen under the error message; it's now taken down. A failure for settings you've already left no longer shows an error for your current ones. |
| **0.9.0** | **Camera details, a quick draft, and the rest of the audit's open items.** Cleaned, cropped and shadow-lifted JPG, PNG and WebP pictures keep the camera details: make and model, the dates, exposure and lens. The GPS location, thumbnails, the camera maker's notes and serial numbers are left out on purpose. TIFF pictures keep their color profile. On a big photo the editor shows a quick **Draft** of Color noise and shadow changes in under a second, then the full-size result. The Best quality download picks up where it stopped after a dropped connection, and Cancel answers within about 2 seconds. Cancel in Save all and Crop now stops Best quality partway through a picture. Painting with many strokes stays quick, and a long list uses about half the memory. Also fixed: saving into a folder with links writes through the link again, and leftover temporary files from a crash are cleaned up. |
| **0.8.0** | **Fixes and speed-ups from an audit.** Saving is safe against crashes: a picture is written to a side file and only then swapped in, so a crash or a full disk can't leave a cut-off file over one you agreed to replace. When Best quality runs on the processor instead of the graphics card, the editor and Save all now say it's very slow instead of looking stuck. The window stays smooth while card previews update after a slider move (they're made in the background), slider steps react faster with thousands of pictures, and Auto crop opens at once with thousands of pictures. Black-and-white pictures ignore Color noise removal (it changed nothing you could see but made Save all re-save them instead of copying), and a picture whose painted shadow areas were all erased is copied unchanged. Also fixed: the editor's picture counter and Next button after adding pictures while it's open; a Preview asked for while Auto crop's old search was ending; damaged saved Auto crop settings stopping the screen from opening. |
| **0.7.0** | **Light theme and new look.** A Light mode / Dark mode button switches the look (**Ctrl+Shift+L**) and your choice is remembered. Both looks use the launcher's colours, fonts, buttons and keyboard focus outline. The app has its own icon, a wand. |
| **0.6.0** | New: **Keep lit spots** in Shadow areas. A lit spot with shadow all around it, like sun through leaves, looks just like a bright object in the shadow and was brightened far too much. Tick it and lit spots in the painted shadow are left lit, in any light. While it's on, a thing in the shadow about as bright as sunlit ground isn't brightened either, so it's off at first and set per picture ([Shadow Areas](Image-Preparer-Shadow-Areas)). |
| **0.5.2** | Fixed: a lit strip between two painted shadows, or one cutting into a shadow, was brightened like a bright object when it was narrower than about an eighth of the picture, and its edges came out much too bright. It's now left lit. A lit spot with shadow all around it is still brightened, and so is part of a strip with something bright in it: erase those ([Shadow Areas](Image-Preparer-Shadow-Areas)). |
| **0.5.1** | Fixed: painting past the soft edge of a shadow (which the guide says is fine) left a bright ring around it, because the soft edge got the whole shadow's lift. Now the soft edge is brightened only as much as it was darkened, and bright things inside the shadow still get the full lift. [Shadow Areas](Image-Preparer-Shadow-Areas) has a new picture. |
| **0.5.0** | Saved JPGs keep full color detail (4:4:4), and a photo's color profile (Display P3, Adobe RGB) is kept in saved JPG, PNG and WebP files, so they look the same as the originals in other apps. Much faster with big lists: Save all and Crop… start in a fraction of a second with 3,000 pictures instead of over a minute, and adding a big folder is about seven times faster. Brush strokes are about 40% faster after the first one on a picture, Auto crop's Preview opens big JPGs twice as fast, and the window no longer stutters when a full-size preview arrives. Fixed: Auto crop could write over a picture in the list that wasn't selected; a brush stroke could jump to the top-left corner if the full picture loaded while you painted, or across the picture in Side by side; ← / → right after moving a slider opened another picture; closing Auto crop while the AI was loading froze the window; the AI could stay in graphics memory after closing Auto crop straight away; a cancelled AI setup could leave a broken PyTorch that the app treated as ready; thumbnails on screen updated last after moving a slider; closed Auto crop windows kept their memory. |
| **0.4.2** | Painting shadow areas responds about three times faster on big photos, and Save all finishes in a little over half the time (two pictures at once on PCs with 16 GB of memory or more). Pictures with no changes are copied exactly instead of saved again, so they lose nothing. The next picture opens straight away even while the last one is still being worked on, and a long list uses about a quarter of the memory. Fixed: Save all could write over another picture in the list with the same name; Auto crop took only the last picture you opened instead of all of them; Esc or closing the setup window left the AI download running; see-through TIFFs came in darker; the *Starting SAM 3.1…* note never showed; an empty file gave a wall of technical text. |
| **0.4.1** | New **Set all to 0** button, on the main screen for the global sliders and in the single-picture view for that picture. Fixed: the percentage on progress bars (Auto crop, Save all, AI setup) was cut off. |
| **0.4.0** | Closing Auto crop gives back about 1.6 GB of graphics memory, and the JPEG clean-up model is released when you switch to Balanced or finish a batch. Pictures open about twice as fast and JPEG thumbnails about six times faster; Crop all cleans only the cropped area (much faster in Best); moving the colour or detail slider no longer re-runs JPEG clean-up. Fixed: the Auto crop preview crashing on an empty mask, and transparent PNG/WebP files ignoring their rotation. |
| **0.3.2** | Auto crop's number boxes (Padding, Top/Bottom/Left/Right, Divisible by, Confidence, Mask threshold) showed nothing and hid what you typed. Fixed. |
| **0.3.1** | All three global sliders start at 0, so pictures are left as they are until you choose a setting (Color noise removal used to start at 50). Values you've set are kept. |
| **0.3.0** | [Shadow areas](Image-Preparer-Shadow-Areas): paint over shadows to brighten them to match their surroundings, keeping texture and contrast, with Shadow lift and Edge blend sliders. |
| **0.2.0** | [Auto crop](Image-Preparer-Auto-Crop): crop pictures to something you describe, found by SAM 3.1, with every RulZ Mask Intelligent Crop setting, a preview, and optional clean-up in the same press. |
| **0.1.0** | First version in the RulZ AI Tools Suite: color noise removal, JPEG artifact removal (Balanced, or Best quality with AI), detail recovery, global and per-picture settings, side-by-side and slider comparison, and Save all. |

</details>
