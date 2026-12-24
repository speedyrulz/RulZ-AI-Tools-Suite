# Clean-up Options

There are three sliders, each from **0** (off) to **100** (strongest). Drag a slider, or click the number next to it,
type a value and press **Enter** (**Esc** throws away what you typed). Hover over a slider's name for a short
reminder of what it does.

The app always applies them in this order: JPEG artifact removal first, then color noise removal, then detail
recovery. [Painted shadow areas](Image-Preparer-Shadow-Areas) are brightened just after the JPEG step, so the
other two also clean what the brightening brings out. What you painted with the
[Remove brush](Image-Preparer-Remove-Brush) is filled before all of these.

## Color noise removal

**What it fixes:** colored speckles, the red, green and blue blotches that show up in dark areas of photos taken in
low light or at a high ISO.

**How it works:** it smooths only the color of the picture, following its edges, and leaves brightness alone. Fine
detail, texture and sharpness stay as they were. Above about 15 it also knocks out single colored specks first.

**When to use it:** most photos from phones and cameras benefit from a little: around **50** is a good start. It starts at
**0** (off). Use less for clean studio shots; raise it for night photos. Too much can make small colored details (freckles, thin colored
lines) fade into their surroundings.

Black-and-white pictures have no color noise, so this slider does nothing to them.

## JPEG artifact removal

Removes JPEG compression damage: the grid of small squares, halos around edges and blocky color. A fast filter, or
an AI model on your GPU for the best result.

<details>
<summary>More details</summary>

**What it fixes:** compression damage in JPEG files: the grid of little 8×8 squares, halos or "ringing" around sharp
edges, and blocky, smeared color.

**When to use it:** pictures saved from websites or social media, and anything that has been saved as a JPEG more
than once. It starts at **0** (off). Pictures that were never JPEGs (PNGs or TIFFs straight from a camera or
renderer) usually don't need it.

The switch next to the slider picks how it's done:

| Mode | How it works | Speed | Best for |
| --- | --- | --- | --- |
| **Balanced** | A classic filter that smooths flat areas while keeping edges, and evens out blocky color | Instant | Light damage, quick work, PCs without an NVIDIA card |
| **Best quality (AI)** | [FBCNN](https://github.com/jiaxi-jiang/FBCNN), an AI model made for JPEG damage, run on your NVIDIA graphics card | About 1 second for a 2-megapixel picture, 6–8 seconds for 24 megapixels | Heavy damage, and whenever the result matters most |

In **Best quality**, the slider tells the model how damaged the picture is: the higher it goes, the harder it
cleans. 100 treats the picture like a very low-quality JPEG.

The first time you pick **Best quality (AI)**, the app offers a one-time setup (see
[Getting Started](Image-Preparer-Getting-Started#setting-up-best-quality-ai-mode)). The mode you pick applies to
every picture and is remembered next time.

While the AI works on a picture you've opened, the bottom panel says *AI is working… a few seconds*.

</details>

## Detail recovery

**What it does:** sharpens fine detail and edges. Very small differences, which are usually leftover noise, are not
boosted, so it doesn't bring the noise back.

**When to use it:** after JPEG artifact removal, which can leave a picture a little soft. Start low (20–40) and
look at the picture at **100%**. It starts at **0** (off). Too much gives bright outlines along edges.

## One setting for every picture, or its own

The main screen's sliders set every picture; open a picture to give just that one its own values.

Per-picture values are kept after you close the app (see
[The list is kept](Image-Preparer-Comparing-and-Saving#the-list-is-kept)).

<details>
<summary>More details</summary>

- The sliders on the **main screen** are the **global** settings. They apply to every picture that doesn't have its
  own value.
- Open a picture (click it) and the same three sliders appear at the bottom. Moving one gives **just that picture**
  its own value for that slider. Next to each slider it says **Global**, or for example **Custom · global 50** (it
  has its own value, and the global value is 50).
- The **↺** button next to a slider sends that picture back to the global value. **Use global for all** does it for
  all three sliders. **Set all to 0** gives that picture its own value of 0 on all three sliders (turning its
  clean-up off), without changing the global sliders.
- Pictures with their own values get a red **Custom** badge on their card, and the count at the top says how many
  there are (for example *12 images · 3 custom*). Pictures with [painted shadow areas](Image-Preparer-Shadow-Areas)
  or [Remove areas](Image-Preparer-Remove-Brush) get the red badge too, but aren't counted.
- On the main screen, **Reset all to global** clears every picture's own values. To do it for only a few, select
  them, right-click and choose **Use global settings**. While a
  [filter](Image-Preparer-Comparing-and-Saving#sizes-filters-and-look-alikes) is on, the button reads
  **Reset shown to global** and leaves hidden pictures as they are.
- To give pictures the same values as another one, right-click it and choose **Copy settings** (**Ctrl+C**), select
  the others and choose **Paste settings** (**Ctrl+V**). All three values are copied, its own or the global ones, and
  become the others' own values. Painted areas (both brushes) and crop boxes are not copied.
- On the main screen, **Set all to 0** moves all three global sliders back to 0 in one click.

Changing a global slider updates every picture that follows it; pictures with their own value for that slider stay
as they are.

</details>
