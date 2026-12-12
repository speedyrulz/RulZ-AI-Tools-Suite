---
id: probe-prompt-presets
title: Probe prompt presets and the prompt check
group: Train
families:
- all
settings:
- probe_subject
- probe_face_prompt
- probe_body_prompt
- probe_face_expect
- probe_body_expect
- probe_checks
- probe_check_seeds
- likeness_best_min_kept
- likeness_framing
- likeness_curriculum_framing
- race_drop_drift
replaces:
- Probe prompt presets and the prompt check
dropped:
- item: Names of the individual presets
  reason: the sources give no list
summary: The prompt check notices when an overtrained LoRA stops following its prompt's framing. Presets write ready-made probe prompts, and extra prompts watch other framings without scoring them.
---
An overtrained LoRA stops following the prompt's framing: a full-body prompt comes back as a portrait, and the likeness scores do not notice. The prompt check catches this. Use it with the [likeness probes](topic:likeness-probes).

## The prompt check

It reads every probe render's frame (a close face, waist-up, or the body down to the hips) from the face's size and the pose. It compares that with the step-0 probe of the same seed. A render that showed its prompt's frame then and does not now has drifted.

- The log has a "Prompt check" line per probe.
- The classic UI's Monitor shows "on-prompt" beside the scores.
- It sees framing and the number of faces, not clothing or setting.

**Face probe should show** (`probe_face_expect`) and **Body probe should show** (`probe_body_expect`) say what each probe asks for. Empty guesses it from the prompt's words, such as full-body, waist-up, headshot and close-up. Full body means the body at least down to the hips with a small face: the models draw "full body" from head to thigh as often as head to toe.

## Presets

The preset lists beside the probe prompts write a ready-made prompt, with your trigger word and **Subject** (`probe_subject`), into the **Face probe prompt** (`probe_face_prompt`, a headshot; empty = no face probe) or **Body probe prompt** (`probe_body_prompt`, full body, upright; empty = no body probe).

**Subject** is what the presets call the person, a few words such as "a young woman with long dark brown hair". Empty uses a dataset's class (LoRA Isolation), else "a person". Only the presets read it.

## Extra prompts to check

**Extra prompts to check** (`probe_checks`) renders more presets at every probe without scoring them, so the likeness scale stays as it is. Use them to watch poses and framings the two likeness prompts do not cover. Each costs its seeds in renders per probe: **Seeds per extra prompt** (`probe_check_seeds`, default 4, up to 16). Prompts of your own go into the config file (`probe_checks`).

## When it acts

By default it only reports. Two guards act on it. Both are experimental and unit-tested only.

- **No new best under this share on-prompt** (`likeness_best_min_kept`, default 0 = off): a drifted probe cannot set a best checkpoint, overall, face or body. It reads the prompt that drifted most, against the step-0 probe. 0.5 means at least half the renders must still be on-prompt. It stops a best from resting on a body score taken from the two renders of eight that still show a body. It needs a probe whose frame is known.
- **Drop one that leaves the prompt** (`race_drop_drift`, drift share; 0 = off): in a race, a configuration whose renders have left their prompt's frame in at least this share for its own consecutive probes leaves the race (`race_drop_drift_probes`, default 2). The last one never leaves. A dropped one cannot win on an earlier best score. To race seeds, turn *Drop the lowest* off (score gaps between seeds are mostly noise) and set this to 0.5. Not in a relay race.

Two more settings handle lost framing in the score:

- **Lost body renders count as zero** (`likeness_framing`, on): a full-body probe render that no longer shows a body counts as zero in the body score, against how many showed one at the first probe. Off: the body score is the average of the renders that still show a body, so the last few of them can set a best checkpoint (in a test of nine runs that happened in eight). The "Body probe framing" log line gives the count either way.
- **Count lost framing** (`likeness_curriculum_framing`, 0 = off; experimental, untested) counts a body probe that shows no body against the body for the curriculum. 1 means a probe with no body in any render reads as a body score of 0.
