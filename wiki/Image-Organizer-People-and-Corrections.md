# People and Corrections

The **People** page shows everyone RulZ found, as circles. **Named** people come first, then **Unnamed groups** waiting for a name.

![People page](images/image-organizer/people-dark.jpg)

A group needs the same face in at least two photos before it appears. People who show up only once stay unassigned (you can still tag them by hand, see [[Photo Viewer|Image-Organizer-Photo-Viewer]]).

## Name someone
Click a circle to open the person, then click their name (or **Rename**) and type a name. If you type a name you've already used, RulZ asks whether they are the same person and offers to **merge** the two. Clear the name and save to make them unnamed again.

## Work with several people at once
Tick the small circle on any tile (or `Ctrl`+click, or `Shift`+click for a range) to select several. While something is selected, a plain click adds or removes a tile. `Ctrl+A` selects all and `Esc` clears the selection. A bar appears with:

| Button | What it does |
| --- | --- |
| **Merge** | These groups are all the same person; combine them (select at least two). If names differ, you pick which to keep. |
| **Hide / Unhide** | Remove people you don't care about from the page (tick **Show hidden people** to see them). Their photos still show on **Photos**, and you can still search for them. |
| **Ungroup** | Dissolve wrong groups. Their faces become unassigned, their names are removed, and they won't be regrouped together automatically. |

Right-click a person for **Open**, **Rename...** (or **Add a name...**), **Merge with...** (pick the other person from a list; it asks before merging and says which name is kept; `Ctrl+Z` undoes a merge, see [[Undo|Image-Organizer-Undo]]), **Show photos in timeline** (named people only), the [[exports|Image-Organizer-Exports-and-Sidecars]], **Hide / Unhide** and **Ungroup...**. With several people selected, right-click offers **Merge *n* people** (for example *Merge 3 people*) and **Hide / unhide**.

## A person's page
![A person's photos](images/image-organizer/person-photos.jpg)

The buttons at the top are **Rename**, **Merge with...**, **Export** (a training set, a family tree for named people, or XMP sidecars; see [[Exports and Sidecars|Image-Organizer-Exports-and-Sidecars]]), **Hide / Unhide** and a **More** menu with **Show in timeline** and **Ungroup this person...**. The back arrow (or clicking **People** in the sidebar again) returns to all people.

It has these tabs:

- **Photos**: every photo they're in, by month.
- **Timeline**: their photos by year. Opening a photo from here marks their face in the viewer.
- **Faces**: one tile per face. Use this to fix mistakes. Click a face to open its photo with that face highlighted.
- **Review suggestions**: unassigned faces that look like this person, with a match percentage. The tab shows how many there are once you've opened it.

### Select photos of a person
On the **Photos** and **Timeline** tabs, tick the circle on a photo (or `Ctrl`+click, `Shift`+click for a range, or `Ctrl+A`). A bar offers **Copy to folder...**, **Favourite**, **Add to album...** and **Delete...**, which moves them to the Recycle Bin ([[how that works|Image-Organizer-Library-and-Scanning#move-photos-to-the-recycle-bin]]). Right-click a photo for the same choices plus **Show in folder** and **Copy path**. You can also drag the selected photos into another app.

### Often with
Once a person has a name, their page shows a row of the people who share the most photos with them, with how many. Click one to search for the photos with both of them.

### Fixing wrong faces
Open the **Faces** tab, select the faces that don't belong, and choose (right-clicking a face offers the same choices plus **Open photo**):

![Faces tab with a face selected](images/image-organizer/person-faces.jpg)

| Button | Use it when |
| --- | --- |
| **Not {name}** (**Not this person** for an unnamed group) | This is a different person or a stranger. The face becomes unassigned and will **never** be put back with this person automatically. |
| **Move to...** | You know who it really is. Pick them, or type a new name. |
| **Use as profile photo** | Choose the picture shown on the circle (select exactly one face). |
| **Not a face** | It's a poster, a statue or a false detection. It's hidden everywhere. |

### Reviewing suggestions
![Review suggestions](images/image-organizer/person-suggestions.jpg)

Select the right faces and click **Yes, it's {name}** (**Yes, same person** for an unnamed group), or select wrong ones and click **No, not them**. A "No" is remembered so the same face isn't suggested again.

## Your corrections are permanent
- Faces you assign by hand are **never moved** by automatic grouping.
- A face you say is *not* someone is never auto-assigned to them again, even if you say so while a scan is grouping faces.
- Dissolving a group does not make the same group re-form.
- Editing a photo in another program (or rating it in Explorer) keeps your corrections on its faces; see [Library and Scanning](Image-Organizer-Library-and-Scanning).
- Changing the grouping sensitivity or regrouping only rebuilds **unnamed** groups that you haven't merged or hidden. To split a merged group again, use **Undo** right away, or **Ungroup** it.

## Tips
- Name the biggest groups first; later photos of the same person then join them automatically.
- If one person is split into several groups, select them and **Merge**.
- Faces of children, side views and sunglasses are grouped less reliably. Expect to do a few more corrections there.
