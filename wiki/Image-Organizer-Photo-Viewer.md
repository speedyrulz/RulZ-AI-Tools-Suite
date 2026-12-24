# Photo Viewer

Click any photo to open it full size. Videos open here too; their player and keys are on [[Videos|Image-Organizer-Videos]].

![Viewer with a named face](images/image-organizer/viewer-face.jpg)

## Navigating
- `←` / `→`, `Page Up` / `Page Down`, or the round arrow buttons at the sides move through the photos you opened it from, such as one month, a search result or a person's photos. `Space` also goes to the next photo. The top bar shows where you are (for example **12 of 340**).
- `Esc` or the back arrow returns to where you were.
- Toolbar buttons: show/hide face boxes (`F`), tag a missed face, show the photo in its folder, open it in your default app, and show/hide the info panel (`I`). The heart button marks the photo as a favourite (`H`), and **Add to album...** puts it in an album. See [[Favourites and Albums|Image-Organizer-Favourites-and-Albums]].

Each face box has a label: the person's name, **Unnamed** for a group that has no name yet, or **Who's this?** for a face that isn't in any group.

## Drag a photo out
Drag the photo out of the window into Explorer, a chat or an editor to copy it there (start next to the faces: a click on a face asks who it is). The photo itself stays in its folder.

## The info panel
From top to bottom it shows:

- **The photo:** the date taken, the size in pixels and megapixels, the file size, file name and folder.
- **The place**, if the photo has a GPS position. Click it to open that place, see [[Places|Image-Organizer-Places]].
- **AI**, if [[AI tagging and search|Image-Organizer-AI-Tagging-and-Search]] is on or the photo already has AI results: its tags (click one to search for it), the Look for answers (a tick for found, a cross for not found), and the buttons **Tag with AI** (**Tag again** once the photo is tagged) and **Look for...**.
- **People:** one row for every face found.

Under the name, each row in **People** says **Confirmed by you**, **Grouped automatically** or **Click to say who this is**, and then lists what RulZ worked out:

![Expression, direction and pose tags](images/image-organizer/viewer-pose.jpg)

For example **Smiling · Facing camera · Standing**. These tags are estimates, see [[Search and Filters|Image-Organizer-Search-and-Filters]].

## Correcting a face
Click a face box (or its row in the panel) to open a menu:

| Choice | Meaning |
| --- | --- |
| **Who is this? / This is someone else...** | Pick a person or type a new name. |
| **Name this person...** | Give an unnamed group a name. |
| **Confirm it's {name}** | Lock the automatic guess so it's never moved. Only shown for faces that were grouped automatically. |
| **Not {name}** | Remove it from that person. |
| **Go to {name}** | Open their page. |
| **Not a face / ignore** | Hide a false detection. |

## Tag a face that wasn't found
Faces that are tiny, turned away, blurred or covered can be missed.

1. Click the **Tag a face** button (person with a plus).
2. Drag a box around the face. Press `Esc` to cancel instead.
3. Choose who it is. If you cancel this step, the box is thrown away.

RulZ measures the expression, direction and pose for your box too, and the face is treated like any other from then on. A face you tagged can be removed again from its menu (**Remove this face tag**).

You can tag faces in photos the scan hasn't analyzed yet: your box and name stay when the scan gets there, and the same face isn't added a second time.
