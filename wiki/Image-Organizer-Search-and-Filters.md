# Search and Filters

The search box on the **Photos** page understands people, expressions, head direction, body pose, dates, ages, places, favourites and albums. Type, or click the **Filters** chips.

![Search box and filters](images/image-organizer/search-filters.jpg)

## The Photos page
- Every photo, newest first, grouped by month (by [[your date|Image-Organizer-Photo-Viewer#change-the-date]] if you gave one, else the camera's date taken, or the file date if there is none).
- `Ctrl` + mouse wheel makes the tiles bigger or smaller.
- Click a photo to open it in the [[Photo Viewer|Image-Organizer-Photo-Viewer]]. Right-click it for more choices.
- To select several, tick the circle on a tile, `Ctrl`+click, `Shift`+click for a range, or press `Ctrl+A`. A bar with buttons appears. `Esc` clears the selection.
- The bin button in that bar (or right-click, **Move to Recycle Bin...**) removes the selected photos after asking. See [[Library and Scanning|Image-Organizer-Library-and-Scanning#move-photos-to-the-recycle-bin]].
- Drag a photo out of the window into Explorer, a chat or an editor to copy it there. If it is one of several selected photos, they all go.
- The **AI** button next to **Filters** opens a menu: **Look for something...**, **Tag photos with AI...** and **AI settings...** (which jumps to the AI card on the Library page).

<details>
<summary>Everything in the right-click menu and the selection bar</summary>

| Choice | Right-click menu | Selection bar |
| --- | --- | --- |
| Open | yes | |
| Show in folder | yes | yes |
| Open with default app | yes | |
| Copy path | yes | yes, **Copy paths** (one file path per line) |
| [[Copy to folder...|Image-Organizer-Library-and-Scanning#copy-or-move-photos-to-a-folder]] | yes | yes |
| [Send to Image Preparer](Settings-and-Launcher-Updates#send-to) (with the launcher installed) | | yes |
| [[Write XMP sidecars|Image-Organizer-Exports-and-Sidecars#xmp-sidecars]] | yes | yes |
| [[Add to favourites|Image-Organizer-Favourites-and-Albums]] | yes | yes, **Favourite** |
| [[Add to album...|Image-Organizer-Favourites-and-Albums]] | yes | yes |
| [[Change date...|Image-Organizer-Photo-Viewer#change-the-date]] | yes | yes |
| [[Look for...|Image-Organizer-AI-Tagging-and-Search#look-for-something]] | yes, **Look for something in this photo...** | yes |
| [[Tag with AI|Image-Organizer-AI-Tagging-and-Search#tag-photos-with-ai]] | yes | yes |
| [[Move to Recycle Bin...|Image-Organizer-Library-and-Scanning#move-photos-to-the-recycle-bin]] | yes | yes, the bin button |

</details>

## How the search box works

Words in one group describe one person (`Peggy smiling`); separate people with a comma (`Mom, Dad`).

<details>
<summary>More details</summary>

- **Words in the same group describe one person.** `Peggy Whitson smiling` means *Peggy, and she is smiling*.
- **Separate groups with a comma** (or `and`, `+`, `&`, `;`). `Mom, Dad` means photos with both.
- Names can be partial: `pegg` finds Peggy Whitson. As you type, matching names are suggested.
- Leave out the name to mean anyone: `smiling` finds photos where anybody smiles.
- Only names you gave on the People page are searched (hidden people included). If no one has that name, the page says so.
- A group that is exactly someone's name always means that person, even if the name is also a search word (someone you named `Happy`).
- With [[AI tagging and search|Image-Organizer-AI-Tagging-and-Search]] set up, other words (`red sweater`, `car`) also find AI tags and Look for results.
- Forgot the commas? `mom dad smiling` still works when each word matches a name: it is read as `mom smiling, dad smiling`.

| You type | You get |
| --- | --- |
| `Mom` | Photos of Mom |
| `Mom, Dad` | Photos with Mom and Dad |
| `smiling` | Photos where anyone is smiling |
| `Mom smiling, Dad` | Mom smiling, with Dad somewhere in the photo |
| `Dad facing left` | Dad's head turned toward the left side of the photo |
| `standing` | Anyone standing |
| `Mom sitting, Dad standing` | Mom seated and Dad standing in the same photo |
| `2019`, `2010-2014` (also `2010 to 2014`) | Photos taken in that year, or in those years (both ends included) |
| `june`, `June 2019` | Photos taken in that month of any year, or in that month of that year |
| `on this day` | Photos taken on today's date in earlier years |
| `Mom 2010-2014` | Mom, in photos from those years |
| `Mom age 3` | Photos where Mom was 3 |
| `favourites` | Photos you marked with the heart |
| `album:Wedding`, `album:"Grandma's 90th"` | The photos in that album (use quotes when the name has more than one word) |
| `Mom, album:Wedding, favourites` | Mom, in the Wedding album, and a favourite |
| `Paris`, `France`, `Paris, Texas` | Photos taken there |
| `Mom smiling in Paris 2019` | Mom, smiling, in Paris, in 2019 |
| `place:Florence` | The place, even if a person or an AI tag has that name |
| `videos`, `videos of Mom` | Only videos, or only the videos with Mom |

![Searching a name and an expression](images/image-organizer/search-text.jpg)

</details>

## Dates
- A month works with a range of years too: `june 2018-2019`.
- A year (`2019`) or a range of years (`2010-2014`, or `2010 to 2014`) finds photos taken in those years. Years from 1800 to 2099 count, and both ends of a range are included.
- A month (`june`) finds that month in any year, and `June 2019` finds that month of that year. Write months in full or with three letters (`jun`).
- `on this day` finds photos taken on today's date in earlier years. A photo taken on 29 February is found on 28 February in years without one.
- Dates can be part of a person's group: `Mom 2010-2014` means Mom, in photos from those years.
- Dates use your local time. A date you gave counts first, then the date taken, then the file date.
- A photo of which you only know the year is found by the year, not by a month or `on this day`. A photo with only a month and year is found by both, not by `on this day`.
- Dates need a date on the photo. Dates before 1970 are read from the photo's date taken, which is an approximation for time zones back then.

The Photos page can also show an **On this day** card when the search box is empty; see [[Favourites and Albums|Image-Organizer-Favourites-and-Albums#on-this-day]].

## Ages
Give a named person a [[birthday|Image-Organizer-People-and-Corrections#birthdays-and-ages]], then search by age.

| You type | You get |
| --- | --- |
| `Mom age 3` | Photos where Mom was 3 |
| `Mom aged 3 to 5`, `Mom age 0-2` | Photos where Mom was in that range (ages 0 to 130) |
| `Mom smiling age 3` | Mom smiling at 3 |
| `age 3` | Anyone with a birthday, at 3 |
| `Mom age 3 videos` | Only the videos |

- Ages come from the birthday and the date of the photo. A photo with only the date of the file on your disk has no age.
- If the birthday or the date is only known by the year, the photo is found by every age it can be.
- Two people with the same name each count by their own birthday.
- A person without a birthday finds nothing, and RulZ says so.

## Favourites and albums
`favourites` is a comma-separated term of its own: `Mom, favourites` means Mom, in photos you marked with the heart. `album:Name` finds the photos in an album, and needs quotes when the name has more than one word (`album:"Grandma's 90th"`). How to mark favourites and make albums is on [[Favourites and Albums|Image-Organizer-Favourites-and-Albums]].

## Places
A town, state or country finds the photos taken there, alone or together with people, expressions and dates. `place:Name` always means the place, and needs quotes when the name has more than one word (`place:"New York"`). See [[Places|Image-Organizer-Places]].

## Videos
A search finds photos and videos together. Add the word `videos` to find only videos: `Mom videos 2019`. See [[Videos|Image-Organizer-Videos]].

## When a word could mean two things
RulZ reads a group in this order:

1. text in quotes
2. a person's full name
3. ages, such as `age 3` (a Look for search with exactly the same words comes first)
4. dates
5. `favourites` and `album:`
6. a person with that whole word in their name
7. places
8. AI tags and Look for searches
9. part of a name

In a group with no place you have photos from, AI tags and Look for searches come before a person's single word. So:

- Someone named June is found by `june`, because a full name comes before dates.
- `June 2019` means the year 2019 and keeps June as the name.
- Someone named Florence is found by `florence`, and a line under the search box says so. `place:Florence` finds the city.
- An AI tag called `2019` is only reached with quotes: `"2019"`.

## Expression
`smiling` (also happy, grinning), `neutral` (serious), `not smiling`, `surprised`, `sad`, `angry`, `disgusted`, `scared`, `smirking`.

## Head direction
`facing camera` (also facing forward), `facing left`, `facing right`, `looking up`, `looking down`, `side profile`, `head tilted`.

"Left" and "right" are as you see them in the photo.

## Body pose
`standing`, `sitting` (seated), `lying down`, `arms raised` (hands up).

## Filters
Click **Filters** to show a row of chips for each group. Click a chip to turn it on, click it again to turn it off. One Expression, Direction or Pose chip per row is active at a time, and the button shows how many filters are on. Chips apply to the people in your search box, or to **anyone** if the box is empty. **Clear filters** resets them.

| Row | Chips |
| --- | --- |
| Expression | Smiling, Neutral, Surprised, Sad, Angry, Scared |
| Direction | Facing camera, Facing left, Facing right, Looking up, Looking down, Side profile, Head tilted |
| Pose | Standing, Sitting, Lying down, Arms raised |
| People | No people, and **Leave out person...** |

`disgusted`, `smirking` and `not smiling` have no chip; type them in the search box.

### People
**No people** shows only photos (and videos) in which RulZ found no face. It works with dates, places, albums, favourites and AI tags: search `Paris 2019` and turn it on for your Paris photos without anyone in them.

- People are found by their faces, so someone seen from behind or far away can still be in a photo.
- Photos still waiting to be scanned, and files that couldn't be read, don't show. Videos show once their faces were looked for.
- Something wrongly taken for a face hides its photo; mark it "not a face" in the viewer to get the photo back.

**Leave out person...** hides photos by who is in them. Click it and pick someone; do it again to leave out more people. Every photo that shows any of them is hidden, whoever else is in it.

- It works together with the search box and the other chips. For photos of Dad without Mom, search `Dad` and leave out Mom.
- With an empty search box you see your whole library without those people.
- Click a person's chip to show their photos again, or **Clear filters** to reset everything. The choice is not kept when you close the app.
- Videos count too, if the person was found in them.
- You can also pick someone you haven't named yet. If that group is later merged into another person or dissolved, it is no longer left out.
- RulZ can only leave out a face it found and matched to the person. If someone still shows up, [[correct the face|Image-Organizer-People-and-Corrections]] and the photo goes.

## How accurate is it?
Expression, direction and pose are **estimated by the computer** and will not always be right.

- A smirk may be read as a smile, and some faces read "neutral" when you'd call them a slight smile.
- Left and right are fairly reliable; up and down are less so.
- **Standing and sitting need the person's legs (an ankle) in the photo.** Head-and-shoulders and waist-up shots get no standing or sitting; **lying down** and **arms raised** only need the upper body (shoulders and hips). A person is only covered if their face was found, and in photos with many faces only the 12 largest get a pose. People floating in weightlessness or leaning on furniture can confuse it.
- In crowded group photos where bodies overlap, a pose can be wrong.

If a search misses something, try fewer words or a chip. You can always see what RulZ decided for a face in the [[Photo Viewer|Image-Organizer-Photo-Viewer]].
