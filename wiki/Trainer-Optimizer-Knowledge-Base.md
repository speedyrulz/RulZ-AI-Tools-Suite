# Knowledge Base

Every recommendation comes from the knowledge base: plain YAML files in the app's `knowledge` folder. The **Knowledge**
tab shows exactly what a recommendation used, one model at a time, read-only.

![Knowledge: what the ratings mean, a model's summary and facts](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/trainer-optimizer/screenshots/05-knowledge.png)

> **Recommendations are a starting point.** The app has never been checked against a finished training run, and
> the evidence behind each model differs a lot. Read the confidence rating on each setting.

## What it is built from

Community training reports, official model cards, the trainer's documentation and our own measured RulZ AI Trainer runs.
For each fact the knowledge base records the kind of place, the month, how many people agreed and the kind of evidence.
It carries no names and no dataset details. The ratings are explained in
[Recommendations](Trainer-Optimizer-Recommendations#confidence-ratings).

## What the Knowledge tab shows

Pick a model to see:

- the summary and the trainer's model preset and model path
- **Facts** with their confidence
- the **character starting recipe**: the base settings, each with value, reason, confidence and sources
- **Steps**: how the step count is worked out
- **Adjustments by dataset and goal**: the rules that change the recipe, for example for a tiny dataset
- **How to evaluate**: the strength, sampler, steps and CFG to test checkpoints with
- **Known flaws and fixes**: the model's own and the general ones, which the [Runs](Trainer-Optimizer-Run-Analysis) tab
  proposes from
- **Open questions** nobody has settled, and the **Sources**

**Where the knowledge is thin** (0.28.0) comes next. For the model you picked it counts the settings that are still a
**Guess**, only **Reported** (one source) or **Disputed**, the sources more than six months old, and the open
questions, and says whether anything is **Measured**, with a plain line for each gap. A table below compares all models
(Guess, Reported, Disputed, Measured, newest source), the thinnest first. Use it to aim a test run at the gap that
teaches most.

Below that there is a **Dataset rules** section: advice on the dataset itself (few or many images, small images,
near-duplicates, missing captions, a missing or odd trigger word, one outfit in every photo, watermarks and so on). It is
informational: the recommendation does not change settings because of it. If the knowledge files had problems when they
were loaded, a **Problems in the knowledge base** section at the top lists them, naming the file or the knowledge entry (for example a model's rule) each one is in.

The tab opens on the model you picked on **Recommend**. What each rating means is printed under the model picker.

## How much evidence each model has

How much each model's recommendations rest on, from **Strong** (many reports and our own runs) through **Moderate** and **Thin** to **None**.

<details>
<summary>More details</summary>

Most knowledge files were last updated on 2026-12-19 (0.35.0), when they were checked against the training
community's Discord logs (AI Toolkit, OneTrainer and banodoco, to December 2026) for character LoRAs and full
fine-tunes. FLUX.2 Klein 9B is newer (2026-12-23); Ostris MGIT (2026-12-16) and PAN 2 (2026-11-16) are older.

This is how much they stand on:

| Model | Evidence |
| --- | --- |
| **Krea 2** | **Strong.** About a dozen community reports and our own races. Most base settings are confirmed or measured. Train on Raw and judge on Raw. |
| **Qwen-Image 2.1** | **Strong, with one open fight.** Many community reports and our own matched runs. The optimizer choice is disputed. |
| **MiniMax H3** (FL2VA and Ref2VA) | **Strong for likeness from still photos.** Many reports. Clips and voice are separate, harder jobs with little evidence. |
| **MiniMax-H3-Image** | **Thin.** A new model with a few single-user runs and our own measurements. Expect to change things. |
| **MOSS-Image** | **Moderate.** Many reports, but two public recipes disagree on optimizer and timesteps, so the file starts on the safer one and documents the other. |
| **Ideogram 4** | **Moderate.** Many reports about captions (it was trained on structured JSON captions), but no character recipe newer than June. The starting numbers are partly borrowed. |
| **Ideogram 4.6** | **Thin.** New in 0.35.0. Rank 128, plain AdamW at 1e-5 and 1024 px, after the community's best real-person runs (two near-perfect at 5000-6500 steps) and Ideogram's own recipe; AdamW8bit at 1e-4 burnt a character quickly. Few runs, none measured here. |
| **FLUX.2 Klein 9B** | **Moderate.** A handful of reports. The best-supported start is a low learning rate, which differs from the trainer's default, so the file starts in between. LoRA against a community LoKr 4 recipe is disputed, with a race row. Previews run on the distilled model, as in the trainer; users report that likeness looks better on Base. |
| **FLUX.2 Klein 4B** | **None.** New in the trainer, never measured. The file borrows the 9B's recipe with 4B's sampling defaults, and most settings are marked as guesses (a few as documented or reported). One report says a 4B fine-tune lost its editing ability after about 20 epochs. |
| **Z-Image** | **None** in RulZ AI Trainer. New in the trainer, never measured. The base and turbo recipes follow Fizgig's and ai-toolkit's published settings, and most settings are marked as guesses (a few as documented or reported). Since 0.35.0 Base trains at 2e-4, because many community trainers found 1e-4 never locked a face on Base. |
| **FLUX.3 Klein** | **Poor.** Several people got no likeness or a poor one on it where other models worked on the same photos. The file gives the vendor's recipe with one optimizer change. None of it is a verified character recipe. Pick another model if you can. |
| **FIBO 2** | **Thin.** A vendor recipe for objects, one object test and a few likeness reports. Many numbers are reasoned defaults. |
| **P-H3-Image** | **None.** No proven recipe for a person. The recipe is borrowed from the MiniMax-H3 family, and much of it is marked as a guess. |
| **Ostris MGIT** | **None from the community.** An experimental preview model whose weights will change. Memory use and a small likeness test come from our own runs; almost every setting is marked as a guess. |
| **PAN 2** | **None from the community.** The only evidence is our own first run. |
| **Anima** | **None.** New in the trainer, never run on real weights. The settings come from Fizgig's Anima presets and the model card; most are marked as guesses, a few as documented or reported. Train on Base; previews render on Anima Turbo. The licence is non-commercial. The community 2.9B model is a variant. |
| **LTX-2.3** and **LTX-2.5** | **None** here. Never run on the real models. Since 0.35.0, community likeness reports set LTX-2.3's steps (1000-3000). The recipe is an untested starting point from Lightricks' documentation and trainer example; each setting is marked as documented or as a guess. |
| **Wan 2.2 TI2V-5B** | **None.** Never run on the real model. An untested starting point from published defaults and ai-toolkit. |
| **Wan 2.2 T2V-A14B** and **I2V-A14B** | **None.** Never run on the real models. An untested starting point from Wan-AI, ai-toolkit and Lightning defaults, with both experts trained and LoRA Isolation off. |
| **SDXL** | **Old advice only.** Three public guides, and the trainer's SDXL support has never run on real weights. |

A model with thin or no evidence shows many **Guess** rows and the warning that some settings are reasoned defaults.
Treat a first run on such a model as an experiment.

</details>

## Add or edit a recipe

The knowledge base is plain YAML files, one per model, so you can change it without touching the program.

<details>
<summary>More details</summary>

The knowledge base is data only, so you can change it without touching the program. Each model is one file,
`knowledge\models\<model>.yaml`, and `knowledge\general.yaml` holds what is shared: the list of flaws (symptoms), the
cross-model fixes and the sources. Use UTF-8 and LF line endings.

To edit a model, change its file. To add one, copy a similar file to a new name. Rules:

- `id` must be the same as the file name (without `.yaml`), and should be one of RulZ AI Trainer's model ids.
- Required: `id`, `name`, `kind` (`image` or `video`), `updated`, `summary`, `base` and `steps`. `steps` needs `epochs`,
  `min`, `max`, `round_to`, `why`, `confidence` and `sources`.
- Every setting is a key from the trainer's config with a `value`, a `why`, a `confidence` (`CONF`, `MEAS`, `DOC`,
  `REP`, `DISP` or `GUESS`) and `sources`, a list of ids from the file's `sources`. A key the trainer doesn't know is
  dropped when the config is made.
- Optional: `facts`, `adjust` (rules with a `when` condition and a `set`), `evaluate`, `flaws`, `variants`,
  `open_questions`, `model_preset` and `model_path`. A `when` can use `images_min`, `images_max`, `videos_min`,
  `videos_max`, `goal`, `focus`, `vram_min_gb`, `vram_max_gb`, `target`, `has_captions`, `variant`, `median_mp_min` and
  `median_mp_max`; any other name is reported as a problem.
- A setting can carry an `op` (`mul`, `add`, `min` or `max`) to change the value set before it instead of replacing it.
  A `learning_rate` quoted from a source trained at another alpha and rank can say so with `source_alpha` and
  `source_rank` (both, together): the app converts it to alpha = rank and says so in the reason.
- Public wording only: no names, no handles, no personal details and no dataset names. A source names the place, the
  month and how many people agreed.

A small example of a setting and a source:

```yaml
base:
  lora_rank:
    value: 16
    why: "Low rank was enough for one person in two independent reports."
    confidence: CONF
    sources: [community_2026_10]
sources:
  community_2026_10:
    kind: community        # community | web | official | measured
    where: "a training Discord"
    date: "2026-10"
    people: 2
```

Then open **Settings**, click **Reload knowledge**, and reload the browser page. Problems with the knowledge files are listed on the
**Knowledge** tab, with the file name, so you can fix them. If a file is so broken that it can't be read, the Recommend
tab can't make a recommendation until you fix it.

The full format is in the app's [design file](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/RulZ-AI-Trainer-Optimizer/docs/DESIGN.md).

A launcher update may replace the files in the app folder, so keep a copy of your changes. If you have evidence that
should be in the shared knowledge base, [open an issue](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/issues).

</details>
