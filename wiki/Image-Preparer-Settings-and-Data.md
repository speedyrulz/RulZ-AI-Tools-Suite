# Settings and Data

The app has no settings page. It simply remembers what you last used, including the list of pictures with their own
values, painted shadow areas and crop boxes.

## What it remembers

| What | Remembered? |
| --- | --- |
| The three global slider values | Yes |
| **Balanced** or **Best quality (AI)** | Yes (it falls back to **Balanced** if the AI parts are missing) |
| **File types** (**Training-ready** or **Keep each picture's type**) | Yes (**Training-ready** until you choose) |
| **Side by side** or **Slider** view | Yes |
| **Training size** | Yes (1024 until you choose) |
| The **Show** filter | No (the app starts with **All**) |
| Settings taken with **Copy settings** | No (until you close the app) |
| The last folder you added pictures from, and the last folder you saved to | Yes |
| Everything on the Auto crop screen (the words, settings, clean-up tick box and last folder) | Yes |
| The **Brush** size of the Shadow and of the Remove brush, and the **Show areas** tick box | Yes |
| Dark or light look (the **Light mode** / **Dark mode** button in the top bar, or **Ctrl+Shift+L**) | Yes (dark until you choose) |
| The list of pictures | Yes (in `session.json`, see below) |
| Per-picture (**Custom**) values, painted shadow areas and their **Shadow lift** / **Edge blend** / **Keep lit spots** | Yes (in `session.json`) |
| Crop boxes set by hand in Auto crop | Yes (in `session.json`) |
| What you painted with the [Remove brush](Image-Preparer-Remove-Brush) | Yes (in `session.json`) |
| Matches left out, boxes changed on matches and **Keep near-duplicates** (**Each match separately**) | No (until you close Auto crop) |

Apart from the list and what belongs to its pictures, these are stored in the Windows registry, under `HKEY_CURRENT_USER\Software\RulZ\RulZ Image Preparer`. To go back
to the default sliders, close the app and delete that key (for example with Registry Editor).

To try the other look without saving it, start the app with the environment variable `RULZ_THEME` set to `light` or
`dark`. It overrides the saved choice for that run.

## The list file

The list is saved as you work in `%LOCALAPPDATA%\RulZ\Image Preparer\session.json`. It holds the pictures' file
paths and settings (crop boxes included), never the pictures themselves. An older version of the app leaves a list
saved by a newer one alone, for example one saved by 0.19.0. To start empty, click **Clear** on the main screen (it asks
first). What you see when you start again is described in
[The list is kept](Image-Preparer-Comparing-and-Saving#the-list-is-kept).

## Where files go

| What | Where |
| --- | --- |
| The app | `%LOCALAPPDATA%\Programs\RulZ AI Tools\RulZ Image Preparer` (when installed by the launcher) |
| The list of pictures and their settings (`session.json`) | `%LOCALAPPDATA%\RulZ\Image Preparer` |
| Its Python environment, and PyTorch once the AI mode is set up | `.venv\` inside the app's folder |
| The AI model (`fbcnn_color.pth`, 288 MB) | `%LOCALAPPDATA%\RulZ\Image Preparer\models` |
| Auto crop's SAM 3.1 model (1.7 GB) | `%LOCALAPPDATA%\RulZ\Image Preparer\models\sam3.1` |
| The Remove brush's model (`big-lama.onnx`, 209 MB) | `%LOCALAPPDATA%\RulZ\Image Preparer\models` |
| Areas the Remove brush filled (only those pixels, at most 500 MB; safe to delete) | `%LOCALAPPDATA%\RulZ\Image Preparer\removed` |
| Your cleaned pictures | The folder you pick in **Save all…** |
| Your cropped pictures | The folder you pick in **Auto crop ▸ Crop…** |
| Copies of your caption files | Beside the saved pictures, in the same folder |

To open a `%LOCALAPPDATA%` folder, paste the path into the File Explorer address bar.

The app never changes, moves or deletes your original pictures.

## Uninstalling

**Uninstall** (in the app's **⋯** menu in the launcher) moves the app's folder, including PyTorch, to the Recycle
Bin. The AI models, the `removed` folder and `session.json` in `%LOCALAPPDATA%\RulZ\Image Preparer` and the remembered settings stay;
delete them by hand if you want them gone. Your saved pictures are wherever you saved them, so they aren't touched.
