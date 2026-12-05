"""Two cards (M3): `twocopies` (a whole model copy per card, the step's samples shared by measured speed), `split`
(one model's decoder layers over two cards) and `assign` (the layer assignment the trainer and the Fit planner share).

Per-card state is kept by position in `gpus.devices` (0 = the primary card), never keyed by torch.device: tests run
two "cards" that are both the CPU."""
