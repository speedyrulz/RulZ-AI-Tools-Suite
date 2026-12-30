# Comparing Images

## Three ways to view a match

| Side by Side | Split |
|---|---|
| ![Side by side](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/RulZ-Image-Tournament/docs/screenshots/01-dark.png) | ![Split view](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/RulZ-Image-Tournament/docs/screenshots/03-split-view.png) |
| The two images next to each other. | The images are laid over each other, with a divider between them. |

Switch with the **Side by Side** / **Split** buttons, or press `V` (or `S`). The app remembers which one you used last.

### Split view

The left image shows on the left of the divider, and the right image on the right. **Drag the red divider** left or right to reveal more of either image. This makes small differences, such as sharpness, noise or color, easy to spot, because the same spot in both images is lined up under the divider.

### Flip view

Flip view shows one image at a time, as large as the window allows. Press `X` to switch to it (or use **More > Flip view**; **Flip** in the header of the new look). It starts with the left image. **Hold `X`** to see the right image in exactly the same spot, and let go to see the left one again, so even a tiny change jumps out. The label says which of the two you're looking at. `V` goes back to the view you had before.

## Zoom and pan

- **Mouse wheel** zooms in and out. It zooms toward the cursor, so the spot you're pointing at stays put. `+` and `-` keep the spot in the middle of each pane where it is.
- Zoom goes from the fitted view (you can't zoom out further) up to 400 times that.
- **Click and drag** pans.
- **Double-click**, the **Fit** button, or `F` (also `0` or `Home`) resets the view.
- From 300% zoom up, the true pixels are shown without smoothing, so you can judge fine detail honestly.

![Both images zoomed to the same spot](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/RulZ-Image-Tournament/docs/screenshots/04-synced-zoom.png)

### Both images move together

Zooming and panning are **synced**. Each image is first fitted to its own space, and then both are zoomed by the same amount around the same point.

The point is measured as a fraction of the image's width and height, so you always look at the same relative spot in both, even if the images have different sizes or shapes. For example, if you zoom in on the left eye of a portrait in one image, you're looking at the left eye in the other.

### Keep zoom between matches

Turn on **Keep zoom** to keep your zoom and position when moving to the next match. It's useful when you're choosing between a burst of similar shots and always want to inspect the same detail.

## The info labels

Each image has a label showing its file name, its size in pixels, its file size, and the current zoom level. The labels read **LEFT** and **RIGHT** so you can match them to the **Keep Left** and **Keep Right** buttons.

### Hide the names

Turn on **Hide names until there is a champion** (under **More**, or in the new look's Settings) to judge the pictures and nothing else: during a match the labels show only **LEFT** and **RIGHT**. Images you add are shuffled, and if you turn it on before the first pick, the ones already there are shuffled too. The champion is shown with its name.

## Generation settings

Turn on **Show generation settings** (under **More**, or in the new look's Settings), or press `I`, to see a box at the bottom of each image with what it was made with: model, LoRAs, seed, steps, CFG, sampler, scheduler and prompt.

- The settings are read from **PNG files** made with **ComfyUI** or **A1111/Forge**. JPEG and WebP files are not read.
- Lines that differ between the two images are marked with `≠`, in bold and in the accent colour. A value that only one of them has shows as `–` on the other. A long prompt is cut to the part where the two differ.
- Custom ComfyUI nodes may leave a line empty.
- While names are hidden, the settings are hidden too during a match; the champion shows them.
- In a small window the lower lines are left out.

## An image's menu

Right-click an image for **Show in Explorer**, **Copy path** and **Copy image**, and **Copy settings** for an image that has [generation settings](#generation-settings). The image copy is the whole image at its full size; transparent parts turn white. The `Menu` key or `Shift`+`F10` opens the same menu from the keyboard; during a match it first asks for **Left image** or **Right image**, except in Flip view, where it is the menu of the image you see. The menu is off during a match while names are hidden.
