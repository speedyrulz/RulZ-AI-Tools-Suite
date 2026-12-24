# Prompts

The caption style comes entirely from the prompt you send with each image. The **Captioning Prompt** panel on the left holds two parts:

| Field | What it is |
| --- | --- |
| **System prompt** | Standing instructions: role, style, what to include or avoid, output format |
| **User message** | The short request sent along with every image (e.g. "Write a detailed caption for this image.") |

Both are sent for every image, together with the picture.

## Saved prompts

The drop-down at the top lists your saved prompts. Six are included:

| Name | Output |
| --- | --- |
| **Natural language** | One detailed descriptive paragraph, no preamble |
| **Short caption** | One sentence under 30 words |
| **Booru tags** | Comma-separated lowercase tags (subject, attributes, clothing, pose, setting, style, composition) |
| **Character / person LoRA** | Describes clothing, expression, pose, background and lighting but *not* permanent features such as hair colour or face shape, so the trigger word learns the identity |
| **Style LoRA** (2.12.0) | Describes what is in the picture, never the style itself, so the trigger word learns the style |
| **Object LoRA** (2.12.0) | Describes surroundings, pose and light, not the object's fixed features, so the trigger word learns the object |

Buttons under the editor:

- **Save**: overwrite the selected prompt with the current text
- **Save As…**: store the current text under a new name (since 2.8.4 it asks before replacing another prompt)
- **Delete**: remove the selected prompt (asks first)
- **More** (new look: the **…** button) ▸ **Add built-in prompts** (since 2.12.0): adds the included prompts your list lacks. An update never adds them by itself

Prompts live in `%APPDATA%\RulzCaptioner\prompts.json`. You can back them up or share the file. The last prompt you used is selected on the next start.

> Changing the text without saving still works for the current run. It simply isn't stored until you press **Save** or **Save As…**.

## Prompts that remember their settings (2.12.0)

A prompt for tags often needs other settings than one for full sentences. Tick **Also remember these settings** in
**Save As…** to keep these with the prompt: caption prefix and suffix, max new tokens, temperature, one line, image size
and required words. Such a prompt shows "+ settings" behind its name.

- **Picking** the prompt sets them all, and the status bar and the log say what changed. Picking it again sets them again.
- **More** (new look: the **…** button) ▸ **Put back the settings from before** undoes that, until the app closes.
- **Save** on such a prompt also updates its settings. If you did not pick it since the app started, it asks first. **Save As…** under the same name with the box unticked removes them.
- Starting the app, saving or deleting a prompt never changes your settings, and neither does the mouse wheel.
- The trigger word is not part of it: it belongs to the dataset.
- **Re-caption flagged** takes only the prompt's max new tokens. **Compare prompts**, **Folder settings** and workflows in
  other RulZ apps ignore remembered settings.
- The launcher's settings backup keeps a prompt's text, not its remembered settings. Copy `prompts.json` to keep both.

## Two prompts in one run (2.13.0)

Ask the model twice about each image and get one caption. Pick a saved prompt under **Second prompt**, then choose **How**:

| How | The caption is |
| --- | --- |
| **Refine the first answer** | The second answer. The second prompt sees the first answer where it says `{previous}` |
| **Join, first prompt first** | Both answers on one line, such as a sentence followed by tags |
| **Join, second prompt first** | The same, the other way round |

Example for refining, saved as a prompt of its own: system prompt "You turn a caption into lowercase comma-separated tags.
Output only the tags.", user message "The caption is: {previous}. Check it against the image and write the tags."

- A run takes about twice as long. Time left, counts, undo, the restore point and **Review changes** work per image as always.
- Without `{previous}` in a prompt that refines, the app asks before the run: that prompt would not see the first answer.
- The saved text of the second prompt is used, not what you are typing. Its remembered settings are ignored.
- A folder's own prompt replaces the first prompt only. Prefix and suffix are added once, around the whole caption.
- If one of the two answers fails or is empty, or you press **Stop** in between, that image is not saved with half a caption.
- **Join** also refuses an answer that is a refusal or starts with chat text ("Sure, here are the tags:"): the image counts as failed.
- Not for video clips, **Revise existing captions**, **Caption on vast.ai**, **Compare prompts** or **Re-caption flagged**. The
  app asks or says so.
- **Preview** shows both prompts as they are sent.

## Prefix and suffix

Under **Output** in the same panel:

- **Caption prefix**: text added before every generated caption, e.g. `ohwx person, ` (include the trailing comma and space yourself)
- **Caption suffix**: text added after, e.g. `, high quality`

They are added by the app, not the model, so they are always exact. They are only added to a real caption: if the model returns nothing, or stops while still thinking, the image fails instead of being saved as just the prefix.

## Placeholders (1.11.0)

Since 1.11.0 the prompts can name things that differ per image. Each image gets its own text:

| Placeholder | Becomes | Example |
| --- | --- | --- |
| `{folder}` | The name of the image's folder, underscores as spaces | folder `red_dress` → "red dress" |
| `{filename}` | The file name without its extension, underscores as spaces | `beach_03.png` → "beach 03" |
| `{trigger}` | The **Trigger word** field under **Output** | "ohwx" |

- They work in the **System prompt**, the **User message**, the **Caption prefix** and **Caption suffix**, and in
  **Required words** ([Settings ▸ Caption check](Training-Captioner-Settings-Reference#caption-check-tab)).
- Only these three exact words in braces are replaced. Any other `{...}`, such as a JSON example in a prompt,
  stays as written.
- **Preview**, next to Save and Delete, shows the text the first selected image gets (or the first image in the
  grid).
- They work on [Caption on vast.ai](Training-Captioner-vast.ai) too.

Example for a dataset sorted into one folder per outfit: prefix `{trigger}, `, user message "Caption this image.
The outfit is {folder}."

## Folder settings (1.13.0)

When one list mixes datasets (two people, or a person and a style), **Captions ▸ Folder settings…** gives a
folder its own **system prompt**, **user message**, **caption prefix**, **caption suffix** and **trigger word**.
Tick **Override** next to a field to set it for that folder; a field left unticked uses the main setting.

- A folder's settings also cover its subfolders, unless a subfolder has its own. The list also offers the common
  parent folders of the listed ones, so one setting can cover several subfolders.
- The folder's trigger word fills `{trigger}` for its images, in the prompts, the prefix and suffix and the
  required words.
- They apply everywhere a caption is made or checked: **Caption All** and **Caption Selected**, **Caption on
  vast.ai** (also when results are read after a restart), **Preview** (which says which folder's settings apply)
  and the [caption check](Training-Captioner-Using-the-Grid#needs-review-caption-check).
- They are kept in the app's own settings, keyed by the folder's path. Nothing is written into your dataset
  folders. Moving or renaming a folder means setting it up again. **Remove settings** takes a folder's settings off.

## Compare prompts (1.13.0)

**Captions ▸ Compare prompts…** (also in the grid's right-click menu) tries prompts on a few images before you
caption a whole dataset.

1. Select 1 to 4 images.
2. Choose **Different prompts** (2 or 3 columns: pick a saved prompt or edit the text; edits are for this run
   only) or **Same prompt, several tries** (2 or 3 tries; a temperature of 0 is raised to 0.8 for this run so the
   tries differ).
3. **Run**, then pick **Keep this** for the caption you want per image, or **Use column for all**.
4. **Save kept captions** writes them as one undo step. Nothing is written before that. A caption that could not be
   saved is in **View ▸ Log**.

Compare runs on the managed server or your external endpoints (not on vast.ai). If the model is not loaded it
offers to load it. Each image's folder prefix, suffix and trigger word still apply, so every caption shown is
exactly what would be saved.

## Writing good caption prompts

- **Say what to leave out.** "Do not mention that this is an image or photo" and "no preamble, lists or markdown" remove most unwanted filler.
- **Match your trainer.** Natural-language trainers (Flux, Qwen-Image, SD3 style) like full sentences; SDXL/Pony-style trainers often want tags.
- **Describe what you want the model to *not* learn as part of the subject.** For a character LoRA, caption clothing and setting but not the fixed traits.
- **Keep it short.** Small models follow a few clear rules better than a page of them.
- **Test on a few images first.** Select 3–5 images, press **Caption Selected**, tweak the prompt, repeat.
- **Length is capped** by *Max new tokens* in [Settings](Training-Captioner-Settings-Reference#generation-tab). Raise it for long paragraphs.

## Example prompts

**Style-neutral, detailed**

> System: You are an expert image captioner creating training data for text-to-image models. Describe only what is visible: subject, clothing, pose, expression, setting, lighting, camera angle and style. Do not mention that this is an image or photo. Output one paragraph with no preamble.
> User: Write a detailed caption for this image.

**Short tags**

> System: Output 15 to 30 comma-separated lowercase tags for diffusion training. No sentences.
> User: Tag this image.

**Art style dataset**

> System: Caption images from an art dataset. Start with the medium and style, then the subject and composition, then colours and mood. One sentence, no preamble.
> User: Caption this image.
