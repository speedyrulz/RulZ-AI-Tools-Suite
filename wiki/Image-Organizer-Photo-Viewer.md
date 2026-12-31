# Photo Viewer

Click any photo to open it full size. Videos open here too; their player and keys are on [[Videos|Image-Organizer-Videos]].

![Viewer with a named face](images/image-organizer/viewer-face.jpg)

## Navigating
- `←` / `→`, `Page Up` / `Page Down`, or the round arrow buttons at the sides move through the photos you opened it from, such as one month, a search result or a person's photos. `Space` also goes to the next photo. The top bar shows where you are (for example **12 of 340**).
- `Esc` or the back arrow returns to where you were.
- Toolbar buttons: show/hide face boxes (`F`), tag a missed face, show the photo in its folder, open it in your default app, and show/hide the info panel (`I`). The heart button marks the photo as a favourite (`H`), and **Add to album...** puts it in an album. See [[Favourites and Albums|Image-Organizer-Favourites-and-Albums]].

Each face box has a label: the person's name, **Unnamed** for a group that has no name yet, or **Who's this?** for a face that isn't in any group.

## Zoom
Zoom is for photos only, not videos.

| Key or mouse | What it does |
| --- | --- |
| Mouse wheel | Zoom at the pointer |
| `+` (or `=`) and `-` | Zoom in and out |
| `0` | Fit the photo |
| Double click, not on a face | Zoom in there; again to fit |
| Drag, when zoomed in (or drag with the middle button) | Move around the photo |

- The top bar shows the zoom in percent while you are zoomed in. 100% is one photo pixel per screen pixel.
- It goes up to 400%, and for a small photo to at least 4 times the fitted size. It never gets smaller than fitted.
- A double click goes to 100%. When 100% is less than 1.25 times the fitted size, it goes to 2.5 times the fitted size.
- Zoomed in, a large photo is read again in more detail (up to 50 megapixels).
- The next photo starts fitted.

## Slideshow
Click **Slideshow** on the **Photos** page, a person's page, an album, a place or the **On this day** card. The photos play full screen.

- It plays what the page shows, search and filters included. With 2 or more photos selected, only those.
- **Videos are skipped** unless you switch **Videos** on. Then each plays to its end, with sound.
- Move the mouse or press a key to see the bar: previous, pause, next, seconds per photo (2, 3, 5, 8, 12 or 20; 5 to start with), **Shuffle**, **Videos** and close. Your choices are remembered.
- At the end it starts over. With **Shuffle** on, it makes a new random order.

| Key or mouse | What it does |
| --- | --- |
| `Space`, or a click on the picture | Pause and play |
| `←` / `→`, `Page Up` / `Page Down` | Previous or next |
| `H` | Favourite |
| `M` | Mute or unmute videos |
| `Esc` or `F11` | Close |

- While it plays, Windows keeps the screen on. Minimizing pauses it; clicking on another monitor does not.
- Photos that are gone or can't be opened are skipped.

## Full screen
`F11` shows the RulZ window itself full screen, in the viewer too, and `F11` again puts it back. On the main pages `Esc` also leaves full screen.

## Drag a photo out
While the photo is fitted (not zoomed in), drag it out of the window into Explorer, a chat or an editor to copy it there (start next to the faces: a click on a face asks who it is). The photo itself stays in its folder.

## The info panel
From top to bottom it shows:

- **The photo:** the [date](#change-the-date) (the pencil beside it changes it; a date too long for one line is written short, and pointing at it shows it in full), the size in pixels and megapixels, the file size, file name and folder.
- **The place**, if the photo has a GPS position. Click it to open that place, see [[Places|Image-Organizer-Places]].
- **AI**, if [[AI tagging and search|Image-Organizer-AI-Tagging-and-Search]] is on or the photo already has AI results: its tags (click one to search for it), the Look for answers (a tick for found, a cross for not found), and the buttons **Tag with AI** (**Tag again** once the photo is tagged) and **Look for...**.
- **People:** one row for every face found, with their age if they have a [[birthday|Image-Organizer-People-and-Corrections#birthdays-and-ages]].

Under the name, each row in **People** says **Confirmed by you**, **Grouped automatically** or **Click to say who this is**, and then lists what RulZ worked out:

![Expression, direction and pose tags](images/image-organizer/viewer-pose.jpg)

For example **Smiling · Facing camera · Standing**. These tags are estimates, see [[Search and Filters|Image-Organizer-Search-and-Filters]].

## Change the date
A scan of an old print often has the day you scanned it, and a camera clock can be wrong. **Change date...** says when a photo or video was really taken. **Your files are not changed**: only RulZ keeps the date.

Where to find it:

- In the viewer: the pencil beside the date, or right-click the photo (or the Menu key, or `Shift+F10`).
- Select photos on the **Photos** page, an album, a place or a person's **Photos** or **Timeline** tab, then use the bar or right-click.

| Choice | What it does |
| --- | --- |
| **Day** | A full date. For one photo you can add the time, such as `15:30` or `3:30 PM`. Several photos each keep their own time |
| **Month** | Month and year, when you don't know the day |
| **Year** | Only the year |
| **Shift** | Moves each date by days, hours and minutes, **Later** or **Earlier**, for a camera whose clock was wrong |
| **Use the file's date** | Takes your date away, so the date in the file counts again |

The dialog shows what the date becomes. For several photos it shows the first one. **Change date** saves it, and `Ctrl+Z` undoes it.

- A date can be from 1800 up to tomorrow.
- **Shift** leaves some photos as they are: those of which only the month or year is known, those with only a day when you shift by hours or minutes, those without a date, and those that would move out of range. RulZ says how many and why.
- The viewer shows only what is known, such as **1987** or **June 1987**. **(corrected)** marks a date you gave. **(file date)** marks one that is only the date of the file on your disk.
- Photos of which you only know the year are under **1987, month unknown**, after that year's months.
- Your date stays when the file is edited, renamed or moved inside its library folder, or moved with **Copy to folder...**. It is lost if you remove the folder from the library, or move the photo to another library folder in Explorer. A copy does not get it.

## Correcting a face
Click a face box (or its row in the panel) to open a menu:

| Choice | Meaning |
| --- | --- |
| **Who is this? / This is someone else...** | Pick a person or type a new name. |
| **Name this person...** | Give an unnamed group a name. |
| **Confirm it's {name}** | Lock the automatic guess so it's never moved. Only shown for faces that were grouped automatically. |
| **Not {name}** | Remove it from that person. |
| **Go to {name}** | Open their page. |
| **Not a face / ignore** | Hide a false detection. You can take it back under [[Unsorted faces|Image-Organizer-People-and-Corrections#unsorted-faces]]. |

## Tag a face that wasn't found
Faces that are tiny, turned away, blurred or covered can be missed.

1. Click the **Tag a face** button (person with a plus).
2. Drag a box around the face. Press `Esc` to cancel instead.
3. Choose who it is. If you cancel this step, the box is thrown away.

RulZ measures the expression, direction and pose for your box too, and the face is treated like any other from then on. A face you tagged can be removed again from its menu (**Remove this face tag**).

You can tag faces in photos the scan hasn't analyzed yet: your box and name stay when the scan gets there, and the same face isn't added a second time.
