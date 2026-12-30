# Controls and Shortcuts

| Action | Mouse / button | Keyboard |
|---|---|---|
| Keep left image | **Keep Left** | `←`, `A`, `1` |
| Keep right image | **Keep Right** | `→`, `D`, `2` |
| Keep both for the next round | **More > Keep both** (**Keep both** in the new look) | `↑`, `B` |
| Decide this pair later in the round | **More > Decide later** (**Decide later** in the new look) | `↓`, `L` |
| Take out the obvious rejects before the first pick | **More > Quick cull** (**Quick cull** in the new look) | |
| Undo last pick | **Undo** | `Ctrl+Z`, `Backspace` |
| Zoom both images | Mouse wheel (zooms toward the cursor) | `+` / `-` (zoom toward the middle of each pane) |
| Pan both images | Click and drag | |
| Reset zoom and position | Double-click, or **Fit** | `F`, `0`, `Home` |
| Switch side by side / split | **Side by Side**, **Split** | `V` or `S` |
| Move the split divider | Drag the red divider | |
| Flip view | **More > Flip view** | `X`; then hold `X` to see the other image |
| Show the [generation settings](Image-Tournament-Comparing-Images#generation-settings) | **More > Show generation settings** (a checkbox in the new look's Settings) | `I` |
| Show in Explorer, copy path, copy image, copy settings | Right-click an image | `Menu` key, `Shift`+`F10` |
| Add images | **Add Images…**, or drag and drop | `Ctrl+O` |
| Add a folder | **Add Folder…**, or drag and drop | `Ctrl+Shift+O` |

`1`, `2`, `+` and `-` work on the number pad too. On the main keyboard, `+` works with or without Shift (on a US keyboard, `+` is the `=` key). `0` works only on the main keyboard.

Keyboard shortcuts are ignored while the Losers folder box or the **Loser** dropdown has the keyboard focus. Click the images to get them back. In the new look they are also ignored while the **Settings** or **Help** panel has the focus: press Esc to close it, or click the images.

A pick needs a fresh key press or click. Holding a pick key down doesn't decide one match after another, and a click within a quarter of a second of a new pair appearing (the second half of a double-click) is ignored. The champion screen's buttons are guarded the same way.

## Toolbar

From left to right:

| Control | What it does |
|---|---|
| **Add Images… / Add Folder…** | Add files, or a whole folder, to the tournament |
| **Subfolders** | When adding a folder, include images in its subfolders too |
| **Shuffle** | Randomize the order of the images you add |
| **Loser** | What happens to the image you didn't pick |
| **Losers folder box and Browse…** | Where losing images are moved |
| **Side by Side / Split** | The two ways to compare |
| **Fit** | Reset zoom and position |
| **Keep zoom** | Keep zoom and position from one match to the next |
| **Undo** | Undo the last pick |
| **New Tournament** | Throw away the current tournament and start over. It asks first while matches are left; images that already lost stay where they were moved. |
| **More** | **Flip view**, **Hide names until there is a champion**, **Show generation settings**, **Decide later**, **Keep both**, **Quick cull** and **Standings** |
| **Light mode** | Switch between the dark and light looks |
| **Try the new UI** | Switch to the new RulZ look (a preview). Your tournament and options stay as they are. |

Hover over any button for a tooltip.

## The new look (preview)

Since 1.6.0, **Try the new UI** switches to the new RulZ look. The keys above work the same in it, and **Back to the old UI** in its Settings switches back. The app remembers which look you used last.

| Where | What's there |
|---|---|
| **Side bar** (left) | The RulZ mark, a ring with the share of matches decided, and at its foot **Help**, the theme (sun or moon) and **Settings** |
| **Header** | The round and match, how many images and matches are left, and what happens to the image you don't keep. At its right: **Add images**, **Add folder**, **Side by side / Split / Flip**, **Fit** and **Undo**. In a narrow window they show only their icons; hover for the name. |
| **Under the images** | **Keep left** and **Keep right**. They light up when you press their key. Between them: **Keep both**, **Decide later** and, before the first pick, **Quick cull**. When the tournament is decided: **Show in Explorer**, **Send to Image Preparer** ([when it's available](Image-Tournament-Troubleshooting-and-FAQ#the-send-to-image-preparer-button-is-missing)) and **New tournament**. |
| **Settings** panel | What happens to the loser (each choice explained), the Losers folder, *Include subfolders*, *Shuffle*, *Keep zoom between matches*, *Hide names until there is a champion*, *Show generation settings*, the theme, **Page size** (a slider from 75% to 110%, 90% until you choose another size), **New tournament** and **Back to the old UI** |
| **Help** panel | The keys, and how the bracket works |

Esc closes a panel. Questions such as *Resume your previous tournament?* open in the app's own window, with buttons that say what they do (**Resume**, **Start over**). Closing the resume question with Esc or its X keeps the saved tournament for later.

## Drag and drop

Drag image files, or whole folders, from Explorer into the window at any time. Dropping onto an empty window starts a tournament. Dropping onto a running one adds the images (see [How the Tournament Works](Image-Tournament-How-the-Tournament-Works)).
