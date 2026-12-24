# Settings and Data

The app has no settings page. It simply remembers what you last used. **The list of pictures, their own values and
painted shadow areas are not kept**, so save before you close.

## What it remembers

| What | Remembered? |
| --- | --- |
| The three global slider values | Yes |
| **Balanced** or **Best quality (AI)** | Yes (it falls back to **Balanced** if the AI parts are missing) |
| **File types** (**Training-ready** or **Keep each picture's type**) | Yes (**Training-ready** until you choose) |
| **Side by side** or **Slider** view | Yes |
| The last folder you added pictures from, and the last folder you saved to | Yes |
| Everything on the Auto crop screen (the words, settings, clean-up tick box and last folder) | Yes |
| The shadow **Brush** size and the **Show areas** tick box | Yes |
| Dark or light look (the **Light mode** / **Dark mode** button in the top bar, or **Ctrl+Shift+L**) | Yes (dark until you choose) |
| The list of pictures | No: it starts empty each time |
| Per-picture (**Custom**) values, painted shadow areas and their **Shadow lift** / **Edge blend** / **Keep lit spots** | No: they last until you close the app |

These are stored in the Windows registry, under `HKEY_CURRENT_USER\Software\RulZ\RulZ Image Preparer`. To go back
to the default sliders, close the app and delete that key (for example with Registry Editor).

To try the other look without saving it, start the app with the environment variable `RULZ_THEME` set to `light` or
`dark`. It overrides the saved choice for that run.

## Where files go

| What | Where |
| --- | --- |
| The app | `%LOCALAPPDATA%\Programs\RulZ AI Tools\RulZ Image Preparer` (when installed by the launcher) |
| Its Python environment, and PyTorch once the AI mode is set up | `.venv\` inside the app's folder |
| The AI model (`fbcnn_color.pth`, 288 MB) | `%LOCALAPPDATA%\RulZ\Image Preparer\models` |
| Auto crop's SAM 3.1 model (1.7 GB) | `%LOCALAPPDATA%\RulZ\Image Preparer\models\sam3.1` |
| Your cleaned pictures | The folder you pick in **Save all…** |
| Your cropped pictures | The folder you pick in **Auto crop ▸ Crop…** |
| Copies of your caption files | Beside the saved pictures, in the same folder |

To open a `%LOCALAPPDATA%` folder, paste the path into the File Explorer address bar.

The app never changes, moves or deletes your original pictures.

## Uninstalling

**Uninstall** (in the app's **⋯** menu in the launcher) moves the app's folder, including PyTorch, to the Recycle
Bin. The AI models in `%LOCALAPPDATA%\RulZ\Image Preparer` and the remembered settings stay; delete them by hand
if you want them gone. Your saved pictures are wherever you saved them, so they aren't touched.
