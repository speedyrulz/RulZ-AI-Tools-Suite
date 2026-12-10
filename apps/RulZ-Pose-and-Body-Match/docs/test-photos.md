# Public test photos

Thirteen photos from Wikimedia Commons, used for local engine runs until the owner's own test
set exists. The files are **not in the repo**: they sit in the git-ignored folder
`testdata/public/`. They were downloaded on 2026-12-06 in two groups, each with the owner's yes:
six first, then seven more that add views the first six lack.

- All thirteen are marked "Public domain" on Commons, as works of US federal agencies. That mark
  was read from the Commons API for each file. The licence text on the file page was read for
  one file only (see the second group).
- They show real people, most of them named in the captions. They are used only on this PC to
  test the pose engines, and are not copied anywhere else.
- Each was looked at before use: one main person, whole body in the frame, except where a table
  says otherwise.

## First group: six photos

All six are marked on Commons as works of US military photographers.

| Local file in `testdata/public/` | File on Commons | Shows | Bytes | SHA-256 |
| --- | --- | --- | --- | --- |
| `dawn-burrell-before-the-jump.jpg` | `Dawn Burrell before the jump.JPEG` | Standing, facing the camera, hands on hips; several other people in the frame | 2,175,141 | `eceba204a727b88322e62b000541be32ebec0f791ba61128947f69f8d68e2d59` |
| `dawn-burrell-in-flight.jpg` | `Dawn Burrell in flight.jpg` | Long jumper in the air, seen from the side, heading toward the right edge | 2,188,100 | `5fec804b9b98f76ea874a9d74aa15665ff07cb1787c6d82e9007ec024b857b9c` |
| `2cr-dragoon-week-8426788.jpg` | `2CR Dragoon Week 2024- PT Competition (8426788).jpg` | Facing the camera, arms overhead holding a plate, one knee down; two people behind | 12,279,027 | `ff28f38ea1c41ef9344b1f106a10eca703acc689d26d110d50b98b580c51ad58` |
| `airman-murph-812432.jpg` | `Airman breaks Schriever 'The Murph' competition (812432).jpg` | Standing, facing the camera, seen from low down; two people behind | 1,145,117 | `d02065220d46e2cf93705b5ad4b6952fd7994356dad6618f784accfd92042805` |
| `airman-performing-lunge.jpg` | `Airman performing lunge.jpg` | Deep side lunge, body turned toward the right edge, arms forward; one person far behind | 335,578 | `72ffe6870d40468ccfc22b0a589ae748d1c5df782177eb4a3d5370b4b3570589` |
| `a-day-of-staying-fit.jpg` | `A day of staying fit 160909-F-RN654-179.jpg` | Kneeling on one knee, facing the camera, hands on hips | 726,439 | `f60d26093f871f34bbe9bc3f5de7daa047a36547185fc74e56b95cdab8ff325a` |

Source of each file: the original from `upload.wikimedia.org`. The file page is
`https://commons.wikimedia.org/wiki/File:` followed by the Commons name with spaces written as
underscores.

Authors as given on Commons, where read: TSGT Rick Sforza (before the jump); Robert Whitehead,
U.S. Air Force (in flight); U.S. Air Force photo by Senior Airman Myles Stepp (lunge); Airman
1st Class Gabrielle Spradling (staying fit). The 2CR photo carries the U.S. Army ID
240522-A-KL045-1244. The author line of the Murph photo was not read.

## Second group: seven photos

Added to cover a back view, side views, sitting and hidden hands. They were picked from the
previews on their Commons pages and looked at again after the download. Both engines ran on
them on 2026-12-06; the results are in `PLAN.md`, section 9, fifth run.

| Local file in `testdata/public/` | File on Commons | Shows | Bytes | SHA-256 |
| --- | --- | --- | --- | --- |
| `park-ranger-watching-the-tracks.jpg` | `Park Ranger watching the tracks on May 11th. (3598db4e-d43b-47a2-b1f1-5f6bb34a9e66).JPG` | Back view: standing, seen straight from behind, whole body; the hands are in front of the body and not visible | 6,435,626 | `ca975a6044d2d4f55eaaebf232c353010e02914fc825fb29efd6b968290745a7` |
| `interpretation-park-ranger-8720346857.jpg` | `Interpretation Park Ranger - NPS photo by Sabrina Diaz (8720346857).jpg` | Standing, close to a side view facing the left edge, head turned further away, backpack on, walking stick in the left hand; the far arm is hidden and the feet are under water | 4,730,205 | `5db932c4cea3ac6c6ed04042310017a50765f63fd695d1318a5bc72b75fbb253` |
| `446th-mcb-zagan-7562920.jpg` | `446th Movement Control Battalion Arrives in Zagan, Poland (7562920).jpg` | Standing at attention, turned strongly toward the left edge with the chest still partly visible, arms at the sides; a second, smaller person in the background | 8,058,756 | `d4bdaeff10730aa39d8cc327701c7688c4306f5dbb010e3177b9333f4e01724c` |
| `tomb-guard-memorial-day-53749859247.jpg` | `Arlington National Cemetery, Arlington, Virginia on May 27, 2024 for The 156th National Memorial Day Observance (53749859247).jpg` | Side view: walking toward the right edge, whole body, rifle on the shoulder | 8,799,433 | `3ea56b6635bc27fe999f7164552301121ea936936cd0b1a1854f96bdc7f2c174` |
| `space-delta-7-8723533.jpg` | `Space Delta 7 - Intelligence, Surveillance and Reconnaissance Group Photos (8723533).jpg` | Standing, facing the camera, feet apart, both hands hidden behind the back | 1,754,129 | `5c46dcf6ab48919abbcf5a754004b65ec7176546baf2b9ab7a48e680e6e52e51` |
| `physical-fitness-9259752.jpg` | `Physical fitness fuels fight, multiplies force (9259752).jpg` | Sitting on a bench, facing the camera, bent forward with the head down so the face is hidden; one person far behind | 11,804,002 | `de30748a339f49bf011fed2dbc19d7eaeb54a299409f0bc32477b0fb0ec76e77` |
| `chuck-foster-on-bench-53805339247.jpg` | `Dr Chuck Foster rest on American West Heritage Center bench (53805339247).jpg` | Sitting on a bench in side view, facing the right edge, leaning back, legs bent, one foot forward; the other foot is cut off by the bottom edge | 8,138,786 | `5c1a4b1215d019532360f60e05b5ba8ff15ebaba880fac91b5870733bfb9e3f5` |

Together 49,720,937 bytes. The source of each file is the original from `upload.wikimedia.org`,
as for the first group. Each file's byte count and SHA-1 were checked against the values the
Commons API gives, and each opens through the app's own image loader at the size Commons lists.

The descriptions of the second and third photo were corrected on 2026-12-06 after a closer
look, before any engine ran on them. The first version called them "seen from behind and to
the left" and a "plain side view", which overstated how far each body is turned.

Authors as given on Commons: NPS Photo (ranger at the tracks); NPS photo by Sabrina Diaz
(interpretation ranger); U.S. Army National Guard photo by Spc. Kevin Brown (446th); U.S. Army
photo by Elizabeth Fraser (tomb guard); U.S. Space Force photo by Senior Airman Justin Todd
(Space Delta 7); U.S. Air Force photo by Zelideth Rodriguez (physical fitness).

Two things to know about the last file, `chuck-foster-on-bench-53805339247.jpg`:

- **Licence.** Its file page says it was posted on the Flickr stream of the Bureau of Land
  Management Utah under the Public Domain Mark, and tags it as the work of a Bureau employee.
  The caption credits the photo to Thomas Cogdell. Whether that person works for the Bureau was
  not confirmed.
- **File type.** It is a JPEG with a second, small picture appended (Pillow reports the format
  as MPO). The app's loader reads the main picture, 4800 x 3200 pixels.

## How the set is used

- **Inputs:** all thirteen files.
- **References:** the same thirteen files plus a mirror image of each (flipped left to right,
  saved as JPEG at quality 95), in `testdata/public-refs/`. Twenty-six references.
- **Check on each photo and its mirror image:** for each input, its own copy and its mirror
  image should be the top two results. The mirror image should be found as a mirrored match,
  except for a pose that is nearly the same on both sides, where mirrored and not mirrored
  score alike and either answer is right. There are four such photos: the standing photo with
  hands on hips, the back view, the standing photo with the hands behind the back, and the
  sitting photo that faces the camera.
- **Check of front against back:** one photo is labelled as a back view (the ranger seen
  straight from behind) and six as facing the camera (before the jump, the 2CR photo, the
  Murph photo, staying fit, Space Delta 7, physical fitness). No back view should be in the
  top 10 of a camera-facing input, and no camera-facing photo in the top 10 of the back view.
  With 26 references that is a hard test for the back view: its top 10 has to hold eight
  references that are neither its own copies nor front views.

The picks are in `testdata/public-picks.json` and the labels in `testdata/public-labels.json`,
both git-ignored. What each photo of the second group shows by eye, and which of its joints are
hidden, was written down before any engine ran on it, in the git-ignored file
`_local/public-group2-expectations.json`. The first group was used alone, with twelve
references, in the runs before the fifth.

## What the set does not cover

- Crossed arms with the whole body in the frame. The search for the second group found none.
- A second back view, and a sitting pose seen from behind.
- A lying pose.
- A photo with a known facing angle.

Those have to come from the owner's own test set or a later search. The other candidates that
were looked at for the second group, and why each was left out, are in the git-ignored file
`_local/test-photo-candidates.json` on this PC.
