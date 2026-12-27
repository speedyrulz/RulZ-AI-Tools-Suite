"""Turn a model recipe and dataset summary into trainer settings."""
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import math
import re
import yaml
from .dataset_scan import DatasetScan, trigger_warning
from .knowledge import Knowledge, Setting, load_yaml
from .trainer_keys import (KEYS, DEFAULTS, MODEL_KEYS, ARCH_FULL_SAMPLE, ARCH_TURBO, ARCH_SAMPLE_MODEL, FIZGIG_PREVIEWS,
                           family_named_in)

# Models that read an image's .json caption before its text caption (caption_file in the trainer's archs.py).
JSON_CAPTION_MODELS = ('ideogram4', 'ideogram46', 'fibo2')
# Models whose recipe trains video clips; the others train with train_frames 1, where the trainer leaves clips out.
CLIP_MODELS = ('minimax_h3',)
NO_VRAM_WARNING = ('GPU memory is empty, so the settings are not fitted to your card. Enter it and press Recommend '
                   'settings again.')


@dataclass
class Goals:
    goal: str = 'balanced'
    focus: str = 'face_body'
    target: str = 'local'
    vram_gb: float | None = None
    trigger: str | None = None
    variant: str | None = None
    base_config: Path | None = None
    preview_recipe: str = 'fizgig'  # '' for a trainer without the setting (bridge.preview_recipe_for)


@dataclass
class Choice:
    key: str
    value: Any
    why: str
    confidence: str
    sources: list[str]
    origin: str


@dataclass
class Recommendation:
    model_id: str
    goals: Goals
    choices: dict[str, Choice]
    steps: int
    warnings: list[str]
    notes: list[str]
    evaluate: dict
    facts: list[dict]
    open_questions: list[str]
    scan: Any = None  # the DatasetScan it was made from (race.py recomputes it with a side chosen)

    def config(self) -> dict:
        return {key: coerce(key, c.value) for key, c in self.choices.items() if key in KEYS}


def coerce(key, value):
    kind = KEYS[key]
    if key == 'compile_model' and isinstance(value, bool):  # the trainer's one 'bool | str' setting: auto, true, false
        return value
    if kind in ('int', 'float') and isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            raise ValueError(f'{key}: expected {kind}') from None
    if kind == 'int' and isinstance(value, (int, float)) and not isinstance(value, bool):
        if not math.isfinite(value) or int(value) != value:
            raise ValueError(f'{key}: expected an integer')
        return int(value)
    if kind == 'float' and isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if kind in ('list', 'bool', 'str', 'dict') and type(value).__name__ != kind:
        raise ValueError(f'{key}: expected {kind}')
    if kind in ('int', 'float'):
        raise ValueError(f'{key}: expected {kind}')
    return value


def apply_operation(old, value, op, key=None):
    if key and op:
        old = coerce(key, DEFAULTS[key] if old is None else old)
        # Multipliers may be fractional even for integer settings.
        value = float(value) if isinstance(value, str) else value
    if op is None:
        return coerce(key, value) if key else value
    if old is None:
        return value
    result = {'mul': lambda: old * value, 'add': lambda: old + value,
              'min': lambda: min(old, value), 'max': lambda: max(old, value)}[op]()
    if key and KEYS[key] == 'int':
        result = round(result)
    return coerce(key, result) if key else result


def _matches(conditions, scan, goals, model_id=None):
    values = {'images': scan.image_count if scan else None, 'videos': len(scan.videos) if scan else None,
              'median_mp': scan.median_mp if scan and scan.images else None, 'vram': goals.vram_gb}
    for key, wanted in conditions.items():
        if key in ('goal', 'focus', 'target', 'variant'):
            actual = getattr(goals, key)
            if actual not in (wanted if isinstance(wanted, list) else [wanted]):
                return False
        elif key == 'has_captions':
            if scan is None or scan.captions_ok(json=model_id in JSON_CAPTION_MODELS,
                                                videos=model_id in CLIP_MODELS) != wanted:
                return False
        else:
            name = key.replace('_min_gb', '').replace('_max_gb', '').replace('_min', '').replace('_max', '')
            actual = values.get(name)
            # Image-count rules describe still-image datasets, not video-only datasets.
            if name == 'images' and actual == 0:
                return False
            if actual is None or ('_min' in key and actual < wanted) or ('_max' in key and actual > wanted):
                return False
    return True


def base_family(base: dict) -> str | None:
    """The model family of a base config, as the trainer's arch_name: model_arch, or for auto (or none) the family its
    model path or file names. None when nothing names one."""
    arch = str(base.get('model_arch') or 'auto')
    if arch != 'auto':
        return arch
    return family_named_in(' '.join(str(base.get(k) or '') for k in ('model_path', 'transformer_file')).strip())


def fizgig_previews(model_id: str, variant: str | None, variant_settings: dict) -> dict:
    """The sample and probe settings a new setup of this family starts with under Fizgig's preview recipe ({} for a
    family the recipe does not change): the trainer's FIZGIG_PREVIEWS entry over its own tables. variant_settings: the
    chosen variant's. The sampler, the negative prompt and the LoRA files "auto" stands for are the trainer's."""
    entry = FIZGIG_PREVIEWS.get(model_id)
    if entry is None:
        return {}
    values = {'probe_size': entry['probe_size']} if 'probe_size' in entry else {}
    model = entry.get('model')
    # A variant that previews on the model it trains (Anima on Base, Anima 2.9B, Z-Image Turbo) keeps its own steps.
    named = variant_settings.get('sample_model_path')
    if (named is not None and not named.value) or (model and variant not in (None, model.get('variant', variant))):
        return values
    model = model or ARCH_SAMPLE_MODEL.get(model_id)
    if model:
        values.update(sample_model_path=model['path'], turbo_lora='')
        steps, cfg = model['steps'], model['cfg']
    elif model_id in ARCH_TURBO and not entry.get('turbo_off'):
        turbo = {**ARCH_TURBO[model_id], **entry.get('turbo', {})}
        values.update(turbo_lora='auto', turbo_lora_strength=turbo['strength'])
        steps, cfg = turbo['steps'], turbo['cfg']
    else:
        steps, cfg = entry.get('full') or ARCH_FULL_SAMPLE[model_id]
        if entry.get('turbo_off'):
            values['turbo_lora'] = ''
    if 'sample_lora' in entry:
        values.update(sample_lora='auto', sample_lora_strength=entry['sample_lora']['strength'])
    values.update(sample_steps=steps, sample_cfg=cfg, probe_steps=steps, probe_cfg=cfg)
    return values


def _wrong_preview_model(model_id: str, path: str) -> bool:
    """A base config's preview model that the recipe's few steps cannot render: a Base checkpoint. The file's name
    counts, not its folder's; Z-Image's Base is named without "base", so there the trainer's turbo rule decides."""
    name = re.split(r'[\\/]', path.strip().rstrip('\\/'))[-1].lower()
    if model_id == 'zimage':
        return 'turbo' not in name or bool(re.search(r'de[-_ ]?turbo', name))
    return model_id in ('flux2_klein', 'flux3_klein') and 'base' in name


def kept_settings(base: dict, model_id: str, recipe: dict) -> tuple[dict, list[str]]:
    """(the model and hardware settings of a base config that are kept for model_id, warnings about the others). recipe:
    the recommended values. Nothing is kept from another family's config; empty values count as not set."""
    if base_family(base) not in (None, model_id):
        return {}, ['Base config architecture differs from selected model; model settings were not copied.']
    kept, bad = {}, []
    for key in MODEL_KEYS:
        if key == 'model_arch' or base.get(key) is None:
            continue
        # Previews on the training model and previews on a turbo model need other steps and CFG, which are the recipe's.
        # (Z-Image Turbo, and Base for a trainer without the preview recipe, sample on the trained model and name none.)
        if (key == 'sample_model_path' and (key in recipe or model_id == 'zimage')
                and bool(recipe.get(key)) != bool(base[key])):
            continue
        # The same for a Base file named as the preview model: the recipe's steps are the distilled or Turbo one's.
        if key == 'sample_model_path' and recipe.get(key) and _wrong_preview_model(model_id, str(base[key])):
            continue
        try:
            kept[key] = coerce(key, base[key])
        except ValueError as exc:
            bad.append(f'Base config value not used: {exc}.')
    return kept, bad


def _other_variant(model, chosen_path: str | None, base: dict) -> dict | None:
    """The variant the base config's model is when that is another one than the recipe is for, else None."""
    def plain(text):
        return re.sub(r'[^a-z0-9]', '', re.split(r'[\\/]', str(text or '').rstrip('\\/'))[-1].lower())
    variants = {}  # one per model_path: some variants differ in the previews only
    for v in model.variants:
        variants.setdefault(v.get('model_path') or model.model_path, v)
    if len(variants) < 2 or not chosen_path:
        return None
    # the trainer reads transformer_file only with model_source files
    named = (base.get('model_source') == 'files' and base.get('transformer_file')) or base.get('model_path')
    explicit = None
    if model.id == 'zimage':  # the trainer ignores the setting for every other model
        explicit = next((p for p, v in variants.items() if v.get('id') == base.get('zimage_variant')), None)
    if model.id == 'zimage' and not explicit and named:  # the trainer's rule: turbo in the name, but not de-turbo
        last = re.split(r'[\\/]', str(named).strip().rstrip('\\/'))[-1].lower()
        turbo = 'turbo' in last and not re.search(r'de[-_ ]?turbo', last)
        explicit = next((p for p, v in variants.items() if v.get('id') == ('turbo' if turbo else 'base')), None)
    found = explicit or max((p for p in variants if plain(p) and plain(p) in plain(named)),
                            key=lambda p: len(plain(p)), default=None)
    if found is None or found == chosen_path:
        return None
    return variants[found]


def _variant_warning(model, chosen_path: str, other: dict) -> str:
    chosen = next((v for v in model.variants if (v.get('model_path') or model.model_path) == chosen_path), None)
    label = chosen.get('label', chosen['id']) if chosen else chosen_path
    return (f"The base config's model is {other.get('label', other['id'])}, but these settings are for {label}. "
            'Pick the matching variant, or clear the base config.')


def recommend(k: Knowledge, model_id: str, scan: DatasetScan | None, goals: Goals,
              pins: dict[str, Setting] | None = None) -> Recommendation:
    """pins (race.py: a disputed setting's race side chosen): settings applied after the base, the variant and the
    adjust rules, that the closing rules below may not drop or reset (an automagic side keeps the rate its source
    used). The rules still act on everything else, as they would had the file recommended the pinned values."""
    model = k.models[model_id]
    choices, notes, warnings = {}, [], list(scan.warnings) if scan else []
    def put(key, value, why, confidence='GUESS', sources=None, origin='default'):
        choices[key] = Choice(key, value, why, confidence, sources or [], origin)
    def apply(settings, origin):
        for key, setting in settings.items():
            if key not in KEYS:  # shown and warned about at the end; config() leaves it out
                put(key, setting.value, setting.why, setting.confidence, setting.sources, origin)
                continue
            old = choices[key].value if key in choices else None
            put(key, apply_operation(old, setting.value, setting.op, key), setting.why,
                setting.confidence, setting.sources, origin)
    def wizard(key, value, why):
        put(key, value, why, 'DOC', origin='trainer_wizard')
    paths = []
    for path in (scan.folders if scan else []):
        path = Path(path).resolve()
        if path not in paths:
            paths.append(path)
    paths = [p for p in paths if not any(p != other and other in p.parents for other in paths)]
    folders = [str(p) for p in paths]
    trigger = goals.trigger or (paths[0].name.lower().replace(' ', '') if paths else 'character')
    if not trigger:
        trigger = 'subject'
        warnings.append('Dataset folder has no name; using subject as the trigger.')
    if scan and (warning := trigger_warning(scan.trigger_found, trigger)):
        warnings.append(warning)
    wizard('gradient_checkpointing', True, 'Saves most activation memory for a modest slowdown.')
    wizard('checkpoint_keep_blocks', -1, 'Measured at the start: as many blocks as fit skip recompute.')
    wizard('compile_model', 'auto', 'Auto skips compilation for short test runs.')
    # The trainer uses 1 MP from 12 GB and 0.5 MP below that.
    target = 1.0 if goals.vram_gb is None or goals.vram_gb >= 12 else 0.5
    reason = '1 MP is the model training size.' if target == 1.0 else '0.5 MP keeps memory low.'
    # Avoid upscaling when the median image is below 90% of the target.
    if scan and scan.median_mp and scan.median_mp < target * 0.9:
        target = max(0.25, int(scan.median_mp * 4) / 4)
        reason = 'Training above the median image size only upscales it.'
    if model_id == 'qwen_image21' and target >= 0.5:
        target, reason = 0.5, 'Qwen Image 2.1 trains quickly at 0.5 MP and retains sharpness.'
    if model_id in ('minimax_h3', 'minimax_h3_image', 'p_h3_image'):
        target, reason = 1.0, 'H3 uses about 1 MP and 1024 image tokens a step.'
    wizard('resolutions', [target], reason)
    wizard('enable_buckets', True, 'Keeps every image aspect ratio instead of cropping it square.')
    wizard('flip_augment', False, 'Faces are not symmetric; mirrored copies blur details.')
    wizard('crop_augment', 'face' if goals.focus == 'face' else 'face+bust', 'Close-up crops teach face detail and, for face and body, the bust.')
    if model_id == 'ltx25':
        wizard('model_source', 'hf', 'LTX-2.5 reads Lightricks/LTX-2.5-Diffusers only; single files are refused.')
    if model_id not in ('ltx2', 'ltx25', 'wan22_14b', 'wan22_14b_i2v'):
        wizard('region_weights', True, 'The best measured single setting for face likeness.')
    wizard('look_warmup', False, 'No outliers are available from saved look scans.')
    if model_id in ('wan22_14b', 'wan22_14b_i2v'):
        wizard('isolation', False, "LoRA Isolation is not available for Wan 2.2 A14B: its trigger-free pass draws noise levels of its own, which could fall in the idle expert's range.")
    elif model_id == 'ostris_mgit':
        wizard('isolation', False, "LoRA Isolation is left off for Ostris MGIT: its trigger-free pass (DOP weight) is refused there, because this model has no noise levels to hold it against.")
    else:
        wizard('isolation', bool(trigger), 'Keeps the subject face off other people; needs a trigger word.')
    wizard('batch_size', 1, 'Small batches with more steps beat large batches for LoRAs.')
    wizard('optimizer', 'adamw8bit', 'AdamW with 8-bit state uses less memory.')
    wizard('learning_rate', 0.0002 if model_id == 'qwen_image21' else 0.0001, 'The usual LoRA learning rate; lower it if samples look burnt.')
    wizard('network_type', 'oft' if model_id == 'krea2' else 'lora', 'The wizard character recipe for this model.')
    rank = 8 if model_id == 'qwen_image21' else 16 if model_id in ('flux2_klein', 'flux2_klein4b', 'zimage', 'anima', 'ostris_mgit', 'minimax_h3', 'minimax_h3_image', 'p_h3_image') else 32
    wizard('lora_rank', rank, 'The wizard character rank leaves room for face detail.')
    wizard('lora_alpha', float(rank), 'Alpha equal to rank keeps the adapter scale at 1.')
    if model_id not in ('wan22_14b', 'wan22_14b_i2v'):
        wizard('lora_ema', 0.98, 'Weight averaging improves likeness and reduces checkpoint swings.')
    if model_id in ('minimax_h3', 'minimax_h3_image', 'p_h3_image', 'sdxl', 'flux2_klein', 'flux2_klein4b', 'zimage', 'anima', 'ostris_mgit', 'wan22_5b', 'ltx2', 'ltx25'):  # not Wan 2.2 A14B: it draws inside each expert's range and ignores this
        wizard('timestep_sampling', 'reference', 'Uses the model reference timestep schedule.')
    if model_id in ('krea2', 'qwen_image21', 'flux3_klein', 'moss_image', 'ideogram4', 'fibo2'):
        wizard('resolution_shift', True, 'Shifts the noise levels by image size, as the sampler does; 1024 px learns slowly without it.')
    if model_id in ('minimax_h3', 'minimax_h3_image', 'p_h3_image', 'qwen_image21'):
        wizard('training_adapter', 'auto', 'Use the model training adapter to prevent drift.')
    if model_id == 'flux3_klein':
        wizard('lr_scheduler', 'constant', 'BFL Klein recipe uses a constant schedule.')
        wizard('warmup_steps', 200, 'BFL Klein recipe uses 200 warm-up steps.')
    wizard('face_refs', folders, 'Every image with a face becomes a reference.')
    wizard('body_refs', folders if goals.focus == 'face_body' else [], 'Body references score the full body; face-only probes skip them.')
    sample_steps, sample_cfg = ARCH_FULL_SAMPLE.get(model_id, (20, 3.0))
    if model_id in ARCH_TURBO:
        turbo = ARCH_TURBO[model_id]
        wizard('turbo_lora', 'auto', 'Use the model turbo LoRA for fast previews.')
        if 'file_2' in turbo:
            wizard('turbo_lora_2', 'auto', 'Use the low-noise expert turbo LoRA for fast previews.')
        sample_steps, sample_cfg = turbo['steps'], turbo['cfg']
    for key, value in (('sample_steps', sample_steps), ('sample_cfg', sample_cfg), ('probe_steps', sample_steps), ('probe_cfg', sample_cfg)):
        wizard(key, value, 'Use the model sampler settings for previews and probes.')
    wizard('sample_prompts', [f'portrait photo of {trigger}', f'full body photo of {trigger}'], 'Use the trigger in sample prompts.')
    wizard('probe_face_prompt', f'portrait photo of {trigger}', 'A plain headshot scores the face reliably.')
    wizard('probe_body_prompt', f'full body photo of {trigger}' if goals.focus == 'face_body' else '', 'An upright full-body shot scores the build.')
    apply(model.base, 'base')
    variant = next((v for v in model.variants if v.get('id') == goals.variant), None)
    if goals.variant and variant is None:
        warnings.append(f'Unknown variant: {goals.variant}')
    if variant:
        apply(variant.get('base', {}), 'base')
    deferred = []
    for rule in model.adjust:
        if _matches(rule.when, scan, goals, model_id):
            cadence_keys = {'save_every', 'sample_every', 'probe_every'}
            apply({k: v for k, v in rule.set.items() if k not in cadence_keys}, 'rule:' + rule.id)
            deferred.append((rule, {k: v for k, v in rule.set.items() if k in cadence_keys}))
            if rule.note:
                notes.append(rule.note)
    if goals.preview_recipe == 'fizgig':  # over the knowledge file's values, which are for a trainer without it
        chosen = variant.get('base', {}) if variant else {}
        recipe = fizgig_previews(model_id, variant['id'] if variant else None, chosen)
        for key, value in {'preview_recipe': 'fizgig', **recipe}.items():
            if key not in choices or choices[key].value != value:
                why = 'Samples and probes render as Fizgig renders its previews.'
                if key == 'sample_model_path':
                    why += (' This model renders them, with your LoRA copied onto it: a further download'
                            + (', gated (accept its licence on Hugging Face first).'
                               if str(value).startswith('black-forest-labs/') else '.'))
                wizard(key, value, why)
    pinned = {}
    if pins:
        apply(pins, 'race_side')
        pinned = {key: choices[key] for key in pins}
    if goals.vram_gb is None:  # the resolution (and on most models the memory settings) goes by it
        warnings.append(NO_VRAM_WARNING)
    spec = model.steps
    crop = choices.get('crop_augment').value if 'crop_augment' in choices else 'none'
    factor = 1 if model_id == 'ideogram4' else {'face': 1.6, 'face+bust': 2.2}.get(crop, 1)
    # The trainer trains clips with train_frames above 1 only; otherwise it leaves every video out.
    clips = choices['train_frames'].value > 1 if 'train_frames' in choices else False
    count = (scan.image_count * factor + (len(scan.videos) if clips else 0)) if scan else 0
    if scan and scan.videos and not clips:
        warnings.append(f'{len(scan.videos)} video{"s are" if len(scan.videos) != 1 else " is"} left out: '
                        'these settings train still images only.'
                        + ('' if scan.images else ' There are no images, so RulZ AI Trainer will refuse this dataset.'))
    repeats = choices.get('repeats').value if 'repeats' in choices else 1
    batch = choices.get('batch_size').value if 'batch_size' in choices else 1
    quantum = spec['round_to']
    raw = spec['epochs'] * count * repeats / max(1, batch)
    steps = max(spec['min'], min(spec['max'], int(raw / quantum + 0.5) * quantum))
    put('steps', steps, spec['why'], spec['confidence'], spec['sources'], 'steps')
    # Ten checkpoints provide a useful first comparison; intervals snap to 50 steps.
    cadence = max(50 if steps <= 1500 else 100, int(steps / 10 / 50 + 0.5) * 50)
    for key in ('save_every', 'sample_every', 'probe_every'):
        if key not in choices:
            wizard(key, cadence if key != 'probe_every' or folders else 0,
                   'Save and evaluate about ten times during training when references are available.')
    for rule, settings in deferred:
        apply(settings, 'rule:' + rule.id)
        if settings:
            reference = next(iter(settings))
            for key in ('sample_every', 'probe_every'):
                if key not in settings and key != reference and (key != 'probe_every' or folders):
                    put(key, choices[reference].value, choices[reference].why, origin='rule:' + rule.id)
    probe_every = choices['probe_every'].value if 'probe_every' in choices else 0
    if isinstance(probe_every, (int, float)) and not isinstance(probe_every, bool) and probe_every > 0 \
            and 'likeness_patience' not in choices:
        wizard('likeness_patience', 5, "Stops the run after five probes without a new best, so it does not erode past its peak (the trainer's own wizard sets 5).")
    if 'keep_checkpoints' not in choices:
        wizard('keep_checkpoints', 0 if steps // max(1, choices['save_every'].value) <= 10 else 8,
               'Keep all checkpoints when there are at most ten; otherwise keep the newest eight.')
    if scan and scan.folders:
        put('datasets', [{'path': str(p), 'repeats': repeats, 'trigger': trigger} for p in paths],
            'Use the selected dataset folders.', origin='dataset')
        put('trigger_word', trigger, 'Use the selected trigger.', origin='dataset')
        put('caption_ext', '.txt', 'Use text captions.', origin='dataset')
    put('model_arch', model_id, 'Selected model architecture.', origin='default')
    path = (variant or {}).get('model_path') or model.model_path
    if path:
        put('model_path', path, 'Selected model path.', origin='default')
    if goals.base_config:
        try:
            base = load_yaml(goals.base_config.read_text(encoding='utf-8')) or {}
            if not isinstance(base, dict):
                raise ValueError('expected a mapping')
            kept, refused = kept_settings(base, model_id, {key: c.value for key, c in choices.items()})
            warnings.extend(refused)
            for key, value in kept.items():
                put(key, value, 'Preserved from base config.', origin='base_config')
            if kept and (other := _other_variant(model, path, base)):
                warnings.append(_variant_warning(model, path, other))
                # that model is what trains, so a preview model it cannot use (Anima 2.9B on Anima Turbo) would be refused
                previews = {k: s for k, s in other.get('base', {}).items() if k.startswith(('sample_', 'probe_'))}
                if 'sample_model_path' in previews and not previews['sample_model_path'].value:
                    apply(previews, 'variant')
        except (OSError, yaml.YAMLError, ValueError) as exc:
            warnings.append(f'Could not read base config: {exc}')
    if model_id == 'ideogram4' and str(choices['network_type'].value).lower() == 'lokr':
        choices.pop('lora_rank', None)
        choices.pop('lora_alpha', None)
    if str(choices['network_type'].value).lower() == 'oft':
        choices.pop('lora_rank', None)
        choices.pop('lora_alpha', None)
        if model_id == 'qwen_image21':
            wizard('learning_rate', 5e-5, 'The wizard OFT learning rate.')
        if model_id == 'krea2':
            wizard('isolation', False, 'Krea OFT does not use isolation.')
    if str(choices['optimizer'].value).lower().startswith(('automagic', 'keel3')) and model_id != 'ideogram4':
        choices.pop('learning_rate', None)
    if 'resolution_shift' in choices and choices['resolution_shift'].value and 'timestep_sampling' in choices \
            and str(choices['timestep_sampling'].value) == 'reference':
        wizard('resolution_shift', False, 'The reference noise levels already carry the model shift; this setting has no effect with them.')
    if clips and 'isolation' in choices and choices['isolation'].value:
        wizard('isolation', False, 'LoRA Isolation builds side-by-side pictures from photos: the trainer refuses it with video clips.')
    choices.update(pinned)
    unknown = sorted(key for key in choices if key not in KEYS)
    if unknown:
        warnings.append('Not exported, RulZ AI Trainer has no such setting: ' + ', '.join(unknown) + '.')
    if any(c.confidence == 'GUESS' for c in choices.values()):
        warnings.append('Some settings are reasoned defaults without direct evidence.')
    return Recommendation(model_id, goals, choices, steps, warnings, notes, model.evaluate, model.facts, model.open_questions,
                          scan)
