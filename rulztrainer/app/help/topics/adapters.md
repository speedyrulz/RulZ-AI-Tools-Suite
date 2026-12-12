---
id: adapters
title: Adapters (LoRA, LoKr, OFT, BOFT, LoHa, GLoRA, PSOFT, HRA, DoRA)
group: Train
families:
- all
settings:
- network_type
- lora_rank
- lora_alpha
- lokr_factor
- oft_block_size
- oft_constraint
- oft_scaled_lr
- boft_stages
- dora
replaces:
- 'Adapters: LoRA, LoKr, OFT, BOFT, LoHa, GLoRA, PSOFT, HRA and DoRA'
dropped:
- item: Keys the pack attached to this section (learning_rate, reward_lr, experiment)
  reason: only named in passing
- item: '''Train tab, LoRA section'' placement of the Adapter field'
  reason: classic layout only
summary: What each adapter kind learns, what is tested and what is not, which files load where, and how to compare kinds in a race.
---
The **Adapter** field (`network_type`) picks what each layer learns. Use this page to pick one. Most kinds are untested on real weights: compare them with a [Configuration race](topic:configuration-race), with rows such as `network_type=oft` or `dora=true` against a LoKr row.

## The kinds

**LoRA**: a rank-r pair of matrices added to the layer.

**LoKr**: a Kronecker pair. Factor 8 is Fizgig's best measured likeness (**LoKr factor**, `lokr_factor`).

**OFT**: rotates each layer's output channels in blocks instead of adding to the weights, which keeps the base model's structure. The OFT paper found better subject identity than LoRA and stable long runs.

- **OFT block size** (`oft_block_size`, 32).
- **OFT constraint** (`oft_constraint`) above 0 caps how far a layer rotates.
- **Scaled OFT lr** (`oft_scaled_lr`, experimental, untested) gives each block size its own learning rate so every size moves about as far per step as a block of 32. Block 32 itself is unchanged.

**BOFT** (butterfly OFT, untested): OFT in **Butterfly stages** (`boft_stages`, 2) stages, each mixing channels across twice the span of the one before. It reuses the OFT block size, constraint and scaled lr. Each stage costs about one OFT's step time and activation memory. Its files load in ComfyUI's normal LoRA loader, not in diffusers.

**PSOFT** (untested on real weights): finds each layer's top-rank singular directions once at the start (an SVD, logged with its time) and trains only a small rank x rank rotation of them. It saves as a plain LoRA of that rank and runs only from a state folder, not a LoRA file. It is refused in races, with DoRA, LoRA+ and a fine-tune.

**HRA** (Householder reflection adaptation; never run on real weights here, no likeness numbers yet): trains **Rank** Householder vectors per layer. The rank must be even and alpha is ignored. The layer's weight becomes itself times a product of reflections: an orthogonal change of the input side, like OFT's.

- It starts exactly at the base model and keeps the weights' norms.
- The file is a plain LoRA holding that exact change, so it loads in ComfyUI, diffusers and any LoRA loader. It is exact for the base weights it trained on and very slightly off on a base of another precision.
- A run resumes only from its state folder, not from the saved LoRA.
- DoRA, LoRA dropout and a full fine-tune are refused with HRA. Weight noise is skipped.

**LoHa** (LyCORIS, also in PEFT): two rank-r pairs multiplied element by element (a Hadamard product), so the change can reach rank r squared with only twice a LoRA's weights. It uses **Rank** and **Alpha**: alpha / rank scales it, like a LoRA.

**GLoRA** (LyCORIS): a change that scales with the layer's own weight, W a1 a2, plus a low-rank part b1 b2, so the frozen layer runs on a slightly changed input. **Rank** must stay below the smaller side of every targeted layer. A GLoRA file is exact for the base precision it was trained on, because its change comes from the base weights, and slightly different on a base of another precision.

LoHa and GLoRA are completeness options, not yet tested on real weights. LoKr and DoRA tied a plain LoRA on Krea 2, and LoHa is the same kind of adapter as LoKr.

## DoRA

**DoRA** (`dora`) is a switch for LoRA, LoKr, LoHa and GLoRA. A magnitude per input channel trains on its own while the adapter steers the direction. Steps are about 30 to 40% slower on Krea 2.

## Where the files load

| Kind | ComfyUI | diffusers |
| --- | --- | --- |
| OFT, BOFT and DoRA | exactly as trained | no |
| LoHa and GLoRA | as they are | no |
| HRA | yes | yes |

A LoHa file can be souped and post-hoc averaged (read as a rank r squared LoRA) and used as a sampling-only extra. A GLoRA file cannot, because its change needs the base weights.

Keel's gauge preconditioner does nothing on the kinds without LoRA pairs. See [Keel optimizers](topic:optimizers-keel).
