# Videos

Since 2.0.0, RulZ Image Organizer also shows the videos in your library folders and finds the people in them. There is nothing to set up: the next scan adds them.

Everything runs on your own PC's processor. Nothing is sent anywhere, and your video files are not changed.

## Where you see them
- Videos are on the **Photos** page between your photos, each with a picture, a play mark and its length. `.mp4`, `.mov`, `.mkv`, `.avi`, `.webm`, `.mts` and the other usual types count.
- The date is the one saved in the file, or the file date if there is none. [[Change date...|Image-Organizer-Photo-Viewer#change-the-date]] works for videos too.
- Favourites, albums, dates, [[Places|Image-Organizer-Places]] and **Copy to folder...** work as they do for photos.
- On a person's page, a face from a video has a play mark. Click it to open the video at that moment.

## Play a video
Click a video to open it. It shows its picture first and never starts by itself. Under it are play and pause, a position bar, the time, mute and volume. If you opened it from a person, the bar marks where that person is on screen.

| Key | Action |
| --- | --- |
| `Space` | Play or pause (on a photo: next photo) |
| `←` / `→`, `Page Up` / `Page Down` | Previous or next photo or video |
| `,` and `.` | 5 seconds back or forward |
| `M` | Mute or unmute |
| `F11` | Full screen and back |
| `Esc` | Close the viewer |

If a video can't be played, RulZ says why and offers **Open with default app**.

A [[slideshow|Image-Organizer-Photo-Viewer#slideshow]] skips videos unless you switch **Videos** on. Zoom in the viewer is for photos only.

## People in videos
RulZ looks at one picture every 2 seconds and groups the faces with the people it knows from your photos.

- The info panel has a row for each time someone is on screen, such as **Mom 0:12 – 0:48**. Click it to go to that moment, paused, with the face marked.
- The **more** button on a row, or a right-click, corrects who it is. See [[People and Corrections|Image-Organizer-People-and-Corrections]].
- Someone who is only in videos gets an entry on the **People** page when they are in two different videos, or on screen for 30 seconds or more in one.
- A face found in a video doesn't change how your photos are grouped, unless you confirmed who it is.
- **Tag a face** is for photos only.

## How long it takes
Finding the people is slow the first time. It starts after your photos are done, with the shortest videos first.

| Video | Time it took on a desktop PC |
| --- | --- |
| 1080p, 10 minutes | About 1 minute |
| 4K from a phone, 10 minutes | About 5 minutes |

Many faces or a slower PC take longer. You can click **Pause**, or close the app: the scan carries on later in the same video.

To turn it off, untick **Library ▸ Videos ▸ Find people in videos**. Videos are still listed and played.

## Search
The word `videos` finds only videos. Without it, a search finds photos and videos together.

| You type | You get |
| --- | --- |
| `videos` | All your videos |
| `videos of Mom`, `Mom in videos` | Videos with Mom |
| `Mom videos 2019` | Videos with Mom from 2019 |

## What leaves videos out
- [[Duplicates|Image-Organizer-Duplicates]], [[AI tagging and Look for|Image-Organizer-AI-Tagging-and-Search]], [[Write XMP sidecars and Export training set|Image-Organizer-Exports-and-Sidecars]], and **Send to Image Preparer** work on photos only.
- The short clip an iPhone keeps beside each Live Photo is skipped, so you don't see every picture twice.

## Going back to 1.14.0
Version 1.14.0 doesn't know videos. If you open your library in it, the videos leave the library, along with the names you gave people in them and their places in albums and favourites. Your video files and everything about your photos stay. Scanning again in 2.0.0 lists the videos again, without those names.
