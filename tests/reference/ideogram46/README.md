# Ideogram 4.6 reference code (vendored)

`modeling_ideogram4_6.py`, `constants.py`, `scheduler.py` and `LICENSE.md` come from Ideogram's own repository,
https://github.com/ideogram-oss/ideogram4.6 (Apache-2.0, `LICENSE.md` is theirs), unchanged except one import path in
`modeling_ideogram4_6.py`: `from ideogram4.constants import` became `from .constants import`, so that the folder loads
as a package without installing Ideogram's.

`tests/test_ideogram46.py` runs the trainer's port against them (same random weights, same inputs). The folder is test
data: nothing in `rulztrainer/` imports it.
