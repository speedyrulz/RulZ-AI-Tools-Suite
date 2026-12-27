// The folding blocks of the big cards of Train > All settings. A card with more than about eight settings is cut into a
// main block (the few settings most people touch, always open) and folded blocks named for what is in them; a block may
// have an owner, the switch that turns what is inside on. Pure: no React, so every rule has a test beside it
// (cardBlocks.test.ts, which also checks the map against the real settings list).
import { isOn, itemState, itemsSummary, type Group, type Item, type Layout } from './trainModel'
import type { Draft, Schema } from './trainTypes'

export interface BlockDef {
  id: string
  name: string
  /** The control (a switch) that turns the block's settings on: drawn at the end of the folded line, not repeated inside. */
  owner?: string
  /** Setting keys, in the order they are drawn. The owner's own setting is not listed. */
  keys: string[]
  /** A switch of another card that these settings only work with: the block says so, and whether it is on now. */
  needs?: BlockNeed
}

export interface BlockNeed {
  /** The control (a switch) the block's settings need on. */
  control: string
  /** Where that switch is, as the person reads it: "Lookahead (the pull back), in Training > Optimizer". */
  where: string
  /** The folded line while the switch is off: "Needs Lookahead on". */
  short: string
}

/** Keel's Lookahead: at a pull the weights go back toward the best-scoring ones. The timestep switches happen at its pulls. */
const LOOKAHEAD: BlockNeed = { control: 'keel_lookahead', where: 'Lookahead (the pull back), in Training > Optimizer', short: 'Needs Lookahead on' }

const b = (id: string, name: string, keys: string[], owner?: string): BlockDef => (owner ? { id, name, keys, owner } : { id, name, keys })
const main = (keys: string[]): BlockDef => b('main', 'Main', keys)

/**
 * Card id (the slug of its sub-group) -> its blocks. The first is the main block. A setting that is in no block of a card
 * that has blocks goes to a last block, "More"; the real-schema test keeps that from ever being needed.
 */
export const CARD_BLOCKS: Record<string, BlockDef[]> = {
  optimizer: [
    main(['optimizer', 'weight_decay', 'max_grad_norm', 'prodigyplus_args', 'hull_rho']),
    b('adam', 'Adam', ['adam_beta1', 'adam_beta2', 'adam_eps']),
    b('weight-noise', 'Weight noise', ['weight_noise', 'weight_noise_mode', 'weight_noise_bound_norm']),
    b('learning-rate-range', 'Learning rate range', ['automagic_min_lr', 'automagic_max_lr', 'automagic_lr_reset', 'automagic_lr_reset_to', 'automagic_taper', 'automagic_taper_to', 'automagic_groups', 'automagic_depth_rates', 'automagic_momentum']),
    b('automagic-update', 'Automagic update', ['automagic_polarity_history', 'automagic_clip_threshold']),
    b('keel-gradient', 'Keel gradient', ['keel_gauge', 'keel_gauge_eps', 'keel_cautious', 'keel_pair_sigma', 'keel_bands', 'keel_band_weights']),
    b('keel-consensus', 'Keel consensus', ['keel_consensus', 'keel_consensus_power', 'keel_consensus_mode', 'keel_history']),
    b('lookahead', 'Lookahead', ['keel_lookahead_pullback', 'keel_lookahead_lr', 'keel_lookahead_lr_to', 'keel_lookahead_lock', 'keel_lookahead_grace', 'keel_lookahead_holdout', 'keel_lookahead_holdout_band', 'keel_lookahead_step_up'], 'keel_lookahead'),
    b('face-and-body-gain', 'Face and body gain', ['keel_face_gain', 'keel_face_gain_max', 'keel_face_gain_beta', 'keel_body_weight']),
    b('hull-regions', 'Hull regions', ['hull_regions', 'hull_gain_body'])
  ],
  'regions-and-loss-watch': [
    main(['loss_watch', 'per_image_lr', 'region_watch', 'holdout_images', 'holdout_percent']),
    b('loss-watch-limits', 'Loss watch limits', ['loss_watch_buckets', 'loss_watch_beta', 'loss_watch_high', 'loss_watch_fence', 'loss_watch_low', 'loss_watch_improve_tol', 'loss_watch_healthy_mult', 'loss_watch_exclude_after']),
    b('region-weighted-loss', 'Region-weighted loss', ['face_loss_weight', 'body_loss_weight', 'background_loss_weight', 'face_margin', 'region_feather_cells', 'region_prior_weight', 'background_kept', 'region_class_weights'], 'region_weights'),
    b('element-boost', 'Element boost', ['element_boost_weight', 'element_boost_areas', 'element_boost_cycle_on', 'element_boost_cycle_off', 'element_boost_until_epochs', 'element_boost_until_steps'], 'element_boost'),
    b('region-steering', 'Region steering', ['region_steer_regions', 'region_steer_cap', 'region_steer_ahead', 'region_steer_boost', 'region_steer_prior', 'region_steer_min', 'region_steer_step', 'region_steer_strength', 'region_steer_signal', 'region_steer_subject_ahead', 'region_steer_holdout'], 'region_steer'),
    b('sweeps-and-held-out', 'Region sweeps and held-out photos', ['region_sweep_every', 'region_sweep_pictures', 'holdout_track_best', 'holdout_patience']),
    b('look-outliers', 'Look outliers', ['look_warmup_start', 'look_warmup_epochs'], 'look_warmup'),
    b('identity-loss', 'Identity loss', ['id_loss_weight', 'id_loss_sigma_max', 'id_loss_every', 'id_loss_backend', 'id_loss_margin_cells', 'id_loss_min_face_cells', 'id_loss_random_ref']),
    b('subject-attention', 'Attention on the subject', ['attn_localize_weight', 'attn_localize_layers'], 'attn_localize'),
    b('face-and-body-alignment', 'Face and body alignment', ['id_align', 'id_align_weight', 'id_align_layer', 'body_align', 'body_align_weight'])
  ],
  probes: [
    main(['probe_every', 'probe_face_prompt', 'probe_body_prompt', 'probe_at_start', 'probe_subject']),
    b('what-to-render', 'What to render', ['probe_frames', 'probe_seeds', 'probe_floor_seeds', 'probe_seed', 'probe_size', 'probe_steps', 'probe_cfg']),
    b('scoring', 'Scoring', ['probe_ema', 'likeness_noise_band', 'likeness_normalize', 'likeness_framing', 'likeness_per_person', 'probe_face_expect', 'probe_body_expect']),
    b('score-scales', 'Score scales', ['face_scale_span', 'face_scale_curve', 'body_scale_span', 'body_scale_curve']),
    b('extra-checks', 'Extra prompts to check', ['probe_checks', 'probe_check_seeds']),
    b('copy-check', 'Copy check', ['copy_check', 'copy_max']),
    b('gold-face-scorer', 'Gold face scorer', ['face_gold', 'face_gold_select']),
    b('block-audit', 'Block audit', ['block_audit_every', 'block_audit_groups', 'block_audit_seeds'])
  ],
  controller: [
    main(['likeness_track_best', 'likeness_track_best_face', 'likeness_track_best_body', 'likeness_patience']),
    b('best-checkpoint-details', 'Best checkpoint details', ['likeness_best_any_rise', 'likeness_best_min_kept']),
    b('lr-from-probes', 'Learning rate from the probes', ['likeness_lr_min', 'likeness_lr_max', 'likeness_lr_step'], 'likeness_lr_control'),
    b('curriculum', 'Face and body curriculum', ['likeness_curriculum_strength', 'likeness_curriculum_framing'], 'likeness_curriculum'),
    b('reward-stage', 'Reward stage', ['reward_steps', 'reward_lr', 'reward_group', 'reward_prompts', 'reward_sample_steps', 'reward_train_steps', 'reward_noise', 'reward_kl', 'reward_size', 'reward_probe_every']),
    b('self-training', 'Self-training', ['selftrain_at', 'selftrain_images', 'selftrain_min_likeness', 'selftrain_share', 'selftrain_weight', 'selftrain_prompts'], 'selftrain')
  ],
  'type-and-size': [
    main(['network_type', 'lora_rank', 'lora_alpha', 'dora', 'lora_plus_ratio', 'module_dropout']),
    b('fine-tune', 'Fine-tune', ['finetune_rotate_epochs', 'finetune_window_gb', 'finetune_reserve_gb', 'finetune_extract_ranks', 'finetune_save_delta', 'finetune_anchor', 'finetune_step_in_backward'], 'finetune'),
    b('lokr-and-oft', 'LoKr and OFT', ['lokr_factor', 'oft_block_size', 'oft_constraint', 'boft_stages', 'oft_scaled_lr', 'oftlora_oft_lr_ratio', 'combined_lokr_lr_ratio']),
    b('delora-and-psoft', 'DeLoRA and PSOFT', ['delora_lambda', 'psoft_svd', 'psoft_svd_niter', 'psoft_scales', 'psoft_orthogonal'])
  ],
  samples: [
    main(['sample_every', 'sample_prompts', 'sample_width', 'sample_steps', 'sample_cfg', 'sample_negative']),
    b('sampling-details', 'Sampling details', ['sample_shift', 'sample_sigmas', 'sample_seed', 'sample_frames', 'sample_walk_seed', 'sample_before_training', 'sample_skip_layer', 'sample_downscale']),
    b('sample-pictures', 'Start, end and reference pictures', ['sample_start_images', 'sample_end_images', 'sample_reference_images']),
    b('turbo-lora', 'Turbo LoRA', ['turbo_lora', 'turbo_lora_2', 'turbo_lora_strength']),
    b('sampling-lora-and-model', 'Sampling LoRA and model', ['preview_recipe', 'sample_lora', 'sample_lora_strength', 'guidance_lora', 'sample_model_path', 'sample_model_quant'])
  ],
  'memory-and-speed': [
    main(['gradient_checkpointing', 'block_swap', 'transformer_quant', 'text_encoder_quant', 'attention_backend', 'compile_model']),
    b('checkpointing-and-swap', 'Checkpointing and swap', ['checkpoint_keep_blocks', 'block_swap_compile', 'activation_offload', 'checkpoint_save_attention', 'ffn_chunk_rows']),
    b('int8-layers', 'int8 layers', ['int8_matmul', 'int8_backward', 'fused_lora']),
    b('nvfp4-layers', 'nvfp4 layers', ['nvfp4_matmul', 'nvfp4_backward', 'nvfp4_backward_cache', 'nvfp4_stabilizer_rank', 'nvfp4_fused_lora']),
    b('compile-and-retries', 'Compile cache and retries', ['compile_cache', 'oom_retries'])
  ],
  'timesteps-and-noise': [
    main(['timestep_sampling', 'timestep_shift', 'loss_weighting', 'loss_type', 'signal_correction_noise', 'resolution_shift']),
    b('noise-curve', 'Noise curve', ['logit_mean', 'logit_std', 'sigmoid_scale', 'logsnr_mean', 'logsnr_std', 'content_power']),
    b('noise-range', 'Noise range and slices', ['sigma_min', 'sigma_max', 'timestep_buckets', 'clean_share']),
    b('smaller-latents', 'Smaller latents on high-noise steps', ['high_noise_downscale', 'high_noise_sigma', 'high_noise_from']),
    // (moved here from the Optimizer card in 4.138.0: they change the timestep sampling; `needs` says what turns them on)
    { ...b('timestep-switches', 'Timestep switches at a Lookahead pull', ['keel_lookahead_switch1', 'keel_lookahead_switch1_lr', 'keel_lookahead_stage1_min', 'keel_lookahead_stage1_max', 'keel_lookahead_switch2', 'keel_lookahead_switch2_lr', 'keel_lookahead_stage2_min', 'keel_lookahead_stage2_max']), needs: LOOKAHEAD }
  ],
  pictures: [
    main(['resolutions', 'enable_buckets', 'flip_augment', 'crop_augment']),
    b('resolution-step-up', 'Resolution step-up', ['step_up_patience', 'step_up_stop_patience', 'step_up_holdout'], 'resolution_step_up'),
    b('auto-crops', 'Auto crops', ['crop_augment_min_px', 'crop_face_scale', 'crop_bust_scale', 'crop_skip_face_frac', 'crop_skip_cover', 'crop_face_caption', 'crop_bust_caption', 'crop_augment_weight'])
  ],
  'race-settings': [
    main(['race_configs', 'race_warmup_probes', 'race_parallel']),
    b('dropping-the-lowest', 'Dropping the lowest', ['race_drop_lowest', 'race_drop_margin', 'race_drop_confidence', 'race_max_close_rounds', 'race_drop_drift', 'race_drop_drift_probes']),
    b('patience-drop', 'Drop one that stops improving', ['race_patience', 'race_patience_rising'], 'race_patience_drop'),
    b('relay', 'Relay', ['race_pick', 'race_pick_minutes'], 'race_follow')
  ],
  'family-options': [
    main(['zimage_variant', 'sdxl_prediction', 'sdxl_zero_terminal_snr', 'training_adapter', 'training_adapter_strength']),
    b('wan-experts', 'Wan 2.2 experts', ['transformer_file_2', 'wan_experts', 'expert_switch_every']),
    b('h3-image-samples', 'H3 Image samples', ['sample_int8_attention', 'sample_speed_boost', 'sample_sampler', 'sample_lcm_noise', 'sample_lcm_noise_end']),
    b('ostris-mgit', 'Ostris MGIT', ['mgit_first_step_chance', 'mgit_feature_weight', 'mgit_feature_cutoff', 'mgit_temperature', 'mgit_temperature_end'])
  ],
  'start-and-resume': [
    main(['resume_from', 'finetune_resume', 'resume_state', 'merge_loras', 'lora_init']),
    b('saving-state', 'Saving the training state', ['save_state', 'save_state_every', 'keep_states', 'resume_force']),
    b('eva-start', 'EVA start', ['eva_batches', 'eva_rho', 'eva_tau', 'eva_whiten'])
  ],
  references: [
    main(['face_refs', 'body_refs', 'face_weight', 'body_weight']),
    b('face-scoring', 'Face scoring', ['face_model', 'face_provider', 'face_det_size']),
    b('body-scoring', 'Body scoring', ['body_score', 'nlf_model', 'body_backend', 'sam3_model', 'body_device'])
  ],
  gpus: [
    main(['device', 'multi_gpu', 'devices', 'split_plan', 'parallel_jobs', 'dp_balance']),
    b('second-gpu', 'Second GPU and caching', ['text_encoder_device', 'probe_async', 'probe_device']),
    b('second-gpu-experimental', 'More work on the second GPU', ['sample_async', 'maps_async', 'sweep_async', 'sweep_split'])
  ],
  isolation: [
    main(['isolation', 'isolation_class', 'isolation_kind', 'isolation_balance', 'isolation_keep_optimizer']),
    b('dop', 'Keeping the model\'s own look', ['dop_weight', 'dop_every']),
    b('side-by-sides', 'Side-by-sides', ['isolation_pairs', 'isolation_pair_weight'])
  ],
  'length-and-learning-rate': [
    main(['steps', 'learning_rate', 'lr_scheduler', 'batch_size', 'gradient_accumulation', 'lr_alpha_scale']),
    b('warm-up-and-schedule', 'Warm-up and schedule', ['warmup_steps', 'warmup_fraction', 'lr_min_factor', 'lr_cycles'])
  ],
  'model-files-and-downloads': [
    main(['model_source', 'transformer_file', 'transformer_link', 'model_file_quant']),
    b('other-model-files', 'Other model files', ['text_encoder_file', 'vae_file', 'tokenizer_path', 'text_encoder_file_quant'])
  ]
}

export const MORE_ID = 'more'

/** The owner's own item of a block (the setting that draws the owner control), or null. */
function ownerItem(def: BlockDef, layout: Layout, group: Group): Item | null {
  if (!def.owner) return null
  const it = layout.byControl.get(def.owner)
  return it && group.items.includes(it) ? it : null
}

/** The blocks of a card, with "More" for what no block lists; null when the card has no blocks (it draws rows only). */
export function blockDefs(group: Group, layout: Layout): BlockDef[] | null {
  const defs = CARD_BLOCKS[group.id]
  if (!defs) return null
  const listed = new Set(defs.flatMap((d) => d.keys))
  const owners = new Set(defs.map((d) => ownerItem(d, layout, group)).filter((x): x is Item => !!x))
  const rest = group.items.filter((it) => !listed.has(it.id) && !owners.has(it)).map((it) => it.id)
  return rest.length ? [...defs, b(MORE_ID, 'More', rest)] : defs
}

export interface BlockView {
  def: BlockDef
  main: boolean
  /** What the draft shows of the block, the owner's own setting left out. */
  items: Item[]
  /** The owner's setting when the draft shows it. */
  owner: Item | null
}

/** The blocks to draw: those with a shown setting (or a shown owner switch), main first. null: the card has no blocks. */
export function layoutBlocks(group: Group, draft: Draft, layout: Layout): BlockView[] | null {
  const defs = blockDefs(group, layout)
  if (!defs) return null
  const byId = new Map(group.items.map((it) => [it.id, it]))
  const out: BlockView[] = []
  defs.forEach((def, i) => {
    const o = ownerItem(def, layout, group)
    const items = def.keys.map((k) => byId.get(k)).filter((it): it is Item => !!it && it !== o && itemState(it, draft, layout).shown)
    const owner = o && itemState(o, draft, layout).shown ? o : null
    if (items.length || owner) out.push({ def, main: i === 0, items, owner })
  })
  return out
}

/** The id of the block that holds a setting (by its item), or null for a card without blocks. */
export function blockIdOf(group: Group, item: Item, layout: Layout): string | null {
  const defs = blockDefs(group, layout)
  if (!defs) return null
  for (const d of defs) {
    if (d.keys.includes(item.id)) return d.id
    if (d.owner && item.controls.includes(d.owner)) return d.id
  }
  return MORE_ID
}

/** What a block says about the switch it needs: null when it needs none. `on` is whether that switch is on in the draft. */
export function blockNeed(def: BlockDef, draft: Draft): { on: boolean; text: string } | null {
  if (!def.needs) return null
  const on = isOn(draft.values[def.needs.control])
  return {
    on,
    text: on
      ? `These are used at each pull of ${def.needs.where}. It is on.`
      : `These only work with ${def.needs.where}. It is off now, so they do nothing: turn it on there first.`
  }
}

/** One line for a folded block: "off" while its switch is off, else up to three of its values. */
export function blockSummary(view: BlockView, draft: Draft, layout: Layout, schema: Schema | null): string {
  const need = blockNeed(view.def, draft)
  if (need && !need.on) return (view.def.needs as BlockNeed).short
  if (view.owner) {
    const k = view.def.owner as string
    if (!isOn(draft.values[k])) return 'Off'
  }
  return itemsSummary(view.items, draft, layout, schema, true)
}

const controlsOf = (view: BlockView): string[] => [...(view.owner?.controls ?? []), ...view.items.flatMap((it) => it.controls)]

/** How many of the block's settings are the owner's own (the summary lists them as changes). */
export function blockYours(view: BlockView, changed: Set<string>): number {
  return [...(view.owner ? [view.owner] : []), ...view.items].filter((it) => it.controls.some((k) => changed.has(k))).length
}

/** A setting of the block holds text that was never sent, or has a mark that says a change was not kept. */
export function blockNeedsFixing(view: BlockView, unsent: Record<string, string>, marks: Record<string, { kind: string }[]>): boolean {
  return controlsOf(view).some((k) => k in unsent || (marks[k] ?? []).some((m) => m.kind === 'failed' || m.kind === 'skipped'))
}

/** The key under which the open state of a block is kept. */
export const blockKey = (cardId: string, blockId: string): string => `${cardId}/${blockId}`
