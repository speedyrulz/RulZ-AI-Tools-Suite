# Shadow Areas

Paint over a shadow in a picture and RulZ Image Preparer brightens it to match the light around it. Texture,
contrast and color are kept, and the edge blends into the rest of the picture.

![A cloud shadow on a dune, painted over on the left and lifted on the right](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/image-preparer/screenshots/05-shadow-areas.png)

Added in RulZ Image Preparer 0.3.0.

## How to use it

1. Click a picture to open it on its own (side by side or slider view).
2. Below the sliders, check that the brush is **Shadow** (not [Remove](Image-Preparer-Remove-Brush); `R` switches) and
   click **Paint** (or press `B`).
3. Drag over the shadow on the picture. A circle shows the brush; what you paint is tinted red on the
   **Original** side. Paint the whole shadow. Running a little past its edge is fine, because lit parts are
   left alone.
4. Watch the **Processed** side. It updates a moment after each stroke.
5. Adjust **Shadow lift** and **Edge blend** until it looks right.
6. Click **Paint** again (or press `Esc`) to stop painting.

**Save all** writes the brightened pictures, and so does Auto crop when **Also remove noise and JPEG damage
first** is ticked.

**Painted areas are kept after you close the app** (see
[The list is kept](Image-Preparer-Comparing-and-Saving#the-list-is-kept)). They belong to the picture you painted
them on.

## Controls

Paint (`B`) to mark a shadow, Erase (`E`) to rub out, and more.

<details>
<summary>More details</summary>

| Control | What it does |
| --- | --- |
| **Paint** (`B`) | Left-drag to mark a shadow. Right-drag still moves the picture, and the mouse wheel still zooms. |
| **Erase** (`E`) | Left-drag to rub out part of what you painted. |
| **Brush** (`[` / `]`) | The brush size (1–100, default 40; each key press changes it by 5). It's remembered between sessions. |
| **Show areas** | Keeps the red tint visible when you're not painting. It's remembered between sessions. |
| **Keep lit spots** | Leaves lit spots inside the painted shadow lit, such as sun through leaves (see [Tips](#tips)). Off at first. |
| **Undo** (`Ctrl+Z`) | Takes back the last shadow stroke. |
| **Clear** | Removes all shadow strokes on this picture. |
| **Shadow lift** (0–100, default 70) | How far the shadow is brightened. 100 matches the light around it; lower leaves some of the shadow, which often looks more natural. |
| **Edge blend** (0–100, default 40) | How softly the brightened area fades into the rest of the picture. Raise it if you see an edge. |

**Shadow lift**, **Edge blend** and **Keep lit spots** belong to the picture you're on, like the painted areas:
every picture starts at 70, 40 and off. Setting **Shadow lift** to 0 turns the
brightening off without losing what you painted.

A picture with painted shadows shows **Shadows** on its card in the grid: in the red badge under its name, or, when the
slider values need that room, on the picture beside **Custom**. Its thumbnail shows the change.

</details>

## How it works

It separates the lighting from the surface detail and lifts only the lighting, so the shadow brightens without washing out.

<details>
<summary>More details</summary>

It doesn't just turn up the brightness, which would wash the shadow out and flatten it. Instead:

- The app separates the **lighting** from the **surface detail** (the bricks, the grain, the pattern).
- It measures how much darker the painted shadow is than the area just around it.
- It puts that light back, the way an extra lamp would. Everything in the shadow is brightened by the same
  amount, so a dark tyre stays darker than a bright car door, and texture keeps its contrast.
- Parts you painted that weren't in shadow are left almost unchanged. That includes a lit strip between two
  shadows, or one cutting into a shadow, and its soft edges (before 0.5.2 a strip narrower than about an
  eighth of the picture was brightened like a bright object).
- The shadow's soft edge, where the light fades back in, is brightened only as much as it was darkened, so
  painting past it onto open lit ground leaves no bright ring. (Before 0.5.1 the soft edge got the whole
  shadow's lift.) A bright thing inside the shadow still gets the full lift, because it's surrounded by shadow.
  So does a lit spot with shadow all around it, unless **Keep lit spots** is ticked (see [Tips](#tips)).
- Shadows outdoors are often bluish (lit only by the sky). That tint is matched to the surroundings.
- The edge of the painted area is feathered so there's no visible seam.

</details>

## Tips

How to get the best result: paint each shadow separately, and more.

<details>
<summary>More details</summary>

- Paint each separate shadow with its own strokes. The depth is measured from everything you painted on
  the picture, so one deep and one light shadow together are both lifted to about the same degree. If they
  differ a lot, do the deeper one and save, then the lighter one.
- Paint the soft edge of the shadow too. Any part of the shadow left unpainted stays dark and can show as a
  darker outline.
- **Lit spots inside a shadow** (sun through leaves, light through a window onto a shaded floor) look just like a
  bright object in the shadow, so they're brightened too. Not even their color tells them apart: sunlight is
  warmer than a shadow's skylight, just as a tan or orange thing is warmer than grey ground. Tick
  **Keep lit spots** to leave the lit spots in the painted shadow lit, in any light.
- **When to leave Keep lit spots off:**
  - The shadow also holds a thing about as bright as the sunlit ground: it isn't brightened either (a much
    brighter one still is). Rub the spots out with **Erase** instead.
  - The ground's own pattern is strong (grass, gravel) and some of its lighter patches stay a little dark. They
    are taken for lit spots, mostly in a faint shadow, beside something dark, or where the shadow also covers
    smoother ground.
- **Spots that come out too bright even with it on:** ones with something bright in them (a pale stone, or on
  strongly patterned ground the pattern's own lighter bits), or narrower than about a fiftieth of the picture.
  Erase those.
- **Lit strips that come out too bright.** Erase the part that does. It happens with:
  - a strip so narrow that its middle is still in the shadows' soft edges;
  - often, a strip in a faint shadow on busy ground (gravel, grass), where the ground's own pattern is about as
    strong as the shadow;
  - something bright in the strip or where it starts (a white line, a pale stone, a person in the sun), which
    makes the part near it count as a bright object too;
  - lighting that changes a lot across the picture.
- If the brightened area looks flat or too bright, lower **Shadow lift** to 50–70. This happens most on ground
  whose brightness changes a lot across the shadow (a dune's slope, a wall lit at an angle): the light level is
  filled in from around the shadow, so it comes out a little too bright toward the brighter side.
- Painting over something that is simply dark (a black car, dark hair) where there's no shadow does nothing
  useful. It works on shadows cast onto surfaces.

See also: [Comparing and Saving](Image-Preparer-Comparing-and-Saving), [Auto Crop](Image-Preparer-Auto-Crop).

</details>
