# People and Corrections

The **People** page shows everyone RulZ found, as circles. **Named** people come first, then **Unnamed groups** waiting for a name.

![People page](images/image-organizer/people-dark.jpg)

A group needs the same face in at least two photos before it appears. People who show up only once stay unassigned. You can name them under [Unsorted faces](#unsorted-faces), or tag them by hand (see [[Photo Viewer|Image-Organizer-Photo-Viewer]]).

## Name someone
Click a circle to open the person, then click their name (or **Rename**) and type a name. If you type a name you've already used, RulZ asks whether they are the same person and offers to **merge** the two. Clear the name and save to make them unnamed again. Their birthday is removed too.

## Same person?
When two people look alike, a **Same person?** card appears above the People page. It shows both, with a few faces each. Click a side to open that person.

| Button | What it does |
| --- | --- |
| **Yes, merge** | Combines the two right away. A named group stays; of two unnamed ones, the one with more photos. If they have different names, RulZ asks which name to keep. |
| **No** | Remembers that they are two different people. |
| **Skip** | Asks nothing about these two until RulZ restarts. |

The next question shows at once. The close button hides the card until RulZ restarts. `Ctrl+Z` undoes a **Yes** or a **No**, and the question comes back (see [[Undo|Image-Organizer-Undo]]).

RulZ does not ask about hidden people. It also doesn't ask about two who appear together in two or more different photos, or at the same time in a video.

After a **No**, grouping does not put the two back together, also after **Apply and regroup**. If you change your mind, **Merge** them yourself.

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

The buttons at the top are **Rename**, **Merge with...**, **Export** (a training set, a family tree for named people, or XMP sidecars; see [[Exports and Sidecars|Image-Organizer-Exports-and-Sidecars]]), **Hide / Unhide** and a **More** menu with **Show in timeline**, **Birthday...**, **Split...** and **Ungroup this person...**. The back arrow (or clicking **People** in the sidebar again) returns to all people.

It has these tabs:

- **Photos**: every photo they're in, by month.
- **Timeline**: their photos by year, with their age if they have a [birthday](#birthdays-and-ages). Opening a photo from here marks their face in the viewer.
- **Faces**: one tile per face. Use this to fix mistakes. Click a face to open its photo with that face highlighted. It also has **Split...** and the choice of order.
- **Review suggestions**: unassigned faces that look like this person, with a match percentage. The tab shows how many there are once you've opened it.

### Select photos of a person
On the **Photos** and **Timeline** tabs, tick the circle on a photo (or `Ctrl`+click, `Shift`+click for a range, or `Ctrl+A`). A bar offers **Copy to folder...**, **Favourite**, **Add to album...**, [[Change date...|Image-Organizer-Photo-Viewer#change-the-date]] and **Delete...**, which moves them to the Recycle Bin ([[how that works|Image-Organizer-Library-and-Scanning#move-photos-to-the-recycle-bin]]). Right-click a photo for the same choices plus **Show in folder** and **Copy path**. You can also drag the selected photos into another app.

### Birthdays and ages
On the page of a named person, open **More** and choose **Birthday...**. Pick the day, month and year. The day, or the day and month, can stay **Unknown**. **Remove birthday** takes it away. `Ctrl+Z` undoes it.

- The page shows it beside the photo count, such as **Born May 14, 1990**.
- The viewer shows the age beside each person: **Age 3**, **Age 3 or 4**, **8 months old** or **Newborn**. Two ages show when a date is not fully known.
- The **Timeline** tab says the age for each year, such as **age 28 or 29**.
- A photo counts only if it has a date you gave or a date inside the file. The date of the file on your disk says nothing about an age.
- When photos are dated before the person was born, the page says so, for example **3 photos are dated before Emma was born.** Click **Show** to see them, and **Show all** to go back. Either a date or a name is wrong. [[Change date...|Image-Organizer-Photo-Viewer#change-the-date]] fixes the date.
- Someone born on 29 February has their birthday on 1 March in other years.
- Search by age, such as `Emma age 3`; see [[Search and Filters|Image-Organizer-Search-and-Filters#ages]].

**Merging.** If the people you merge have different birthdays, RulZ asks **Which birthday is right?** You can also pick **No birthday**. **Cancel** changes nothing. If only one has a birthday, the merged person keeps it. `1990` and `May 14, 1990` fit together, so the full date is kept.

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
| **Not a face** | It's a poster, a statue or a false detection. It's hidden everywhere. You can take it back under [Unsorted faces](#unsorted-faces). |

#### Find the wrong faces first
At the top of the **Faces** tab, choose **Least alike first**. The faces that look least like the rest of this person come first, with a percentage: the lower it is, the less alike. Photos and videos are listed apart.

A low number is only a hint. A side view or sunglasses can also score low. The faces stay where they are while you take wrong ones out. **Newest first** is the usual order.

### Split a person
Use this when one group holds two or more people. Click **Split...** on the **Faces** tab or in the **More** menu.

- RulZ puts faces that look alike into groups, one card for each. **Show all** opens a long group.
- **Coarser** makes fewer, larger groups. **Finer** makes more, smaller ones.
- On the group that is someone else, click **Move to a new person...** (you can leave the name empty) or **Move to...**.
- What you don't move stays. Faces under **Not sure** stay too.
- After a move, RulZ groups the rest again. The back arrow returns to the person.

If RulZ finds no two groups that look different, it says so. Try **Finer**, or pick the wrong faces on the **Faces** tab.

RulZ remembers that the two are different people, so grouping does not join them again. `Ctrl+Z` undoes a move.

### Reviewing suggestions
![Review suggestions](images/image-organizer/person-suggestions.jpg)

Select the right faces and click **Yes, it's {name}** (**Yes, same person** for an unnamed group), or select wrong ones and click **No, not them**. A "No" is remembered so the same face isn't suggested again.

## Unsorted faces
These are the faces that aren't anyone's yet. Click **Unsorted faces** at the top of the People page. The button shows how many there are.

Faces that look alike are listed together. Those that look like no other come last, under **One of a kind**. A batch is only a suggestion, so look before you name it.

- Click a face to open its photo. Tick the circle (or `Ctrl`+click, or `Shift`+click for a range) to select.
- **Select batch** adds the rest of the faces in the batch.
- **Name or move...** says who the selected faces are. You can pick a person or type a new name.
- **Not a face** hides false detections.
- **Faces in videos** and **Small faces** are off at first. Switch them on to see those too.
- While a scan runs, the page says **Faces changed.** Click **Refresh** when you want to look again.

The **Not faces** view lists everything marked "not a face". Select the ones that are faces after all and click **This is a face**. Such a face has no person. Grouping may place it again, and an earlier name does not come back.

## Names from other photo programs
Since 2.11.0, **Library**, **Other photo programs**, **Import names...** takes over face names that Lightroom, digiKam, Windows Live Photo Gallery or Picasa stored with your photos. The files are only read.

- Only faces that RulZ found get a name, and you choose the names in a list first.
- Faces you named or marked "not a face" are not changed.
- Only the matching faces get the name. The rest of an unnamed group stays in its group. The **Same person?** card may ask about it, or you can name or merge it yourself.
- **Ctrl+Z** undoes the whole import.

See [[Exports and Sidecars|Image-Organizer-Exports-and-Sidecars#import-names]] for which files are read and what is left out.

## Your corrections are permanent
- Faces you assign by hand are **never moved** by automatic grouping.
- A face you say is *not* someone is never auto-assigned to them again, even if you say so while a scan is grouping faces.
- Dissolving a group does not make the same group re-form.
- Two people you said are different (**No**, or a **Split**) are not grouped together again. If you later merge them yourself, or move faces between them, your newer choice counts.
- Editing a photo in another program (or rating it in Explorer) keeps your corrections on its faces; see [Library and Scanning](Image-Organizer-Library-and-Scanning).
- Changing the grouping sensitivity or regrouping only rebuilds **unnamed** groups that you haven't merged, hidden or split. To split a merged group again, use **Undo** right away, or [Split](#split-a-person) it.

## Tips
- Name the biggest groups first; later photos of the same person then join them automatically.
- If one person is split into several groups, select them and **Merge**, or answer the **Same person?** card.
- Faces of children, side views and sunglasses are grouped less reliably. Expect to do a few more corrections there.
