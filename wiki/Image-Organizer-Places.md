# Places

Since 1.14.0, RulZ Image Organizer can show and search your photos by where they were taken. Open **Places** in the sidebar, between **Albums** and **Library** (`Ctrl+4`).

RulZ reads the GPS position your phone or camera saved in the photo and finds the nearest town on your own PC. Nothing is sent anywhere, and your photo files are not changed. There is no map.

## The Places page

- Countries are listed from A to Z, with a tile for each town: its newest photo, its name and how many photos you have there.
- Click a tile to see that place's photos by month. There you can mark favourites, use **Add to album...** and **Copy to folder...**. Click **Places** in the sidebar again to go back.
- A photo more than 50 km from any town is under **Away from towns** in its country. One more than 250 km from any town is under **Far from any town**.
- The page also says how many photos have no location, and how many have not been read yet. A scan reads those: press `F5`, or wait for the next start.

In the [[Photo Viewer|Image-Organizer-Photo-Viewer]], the info panel names the place. Click it to open that place.

## Search by place

Type a town, state or country in the search box on the **Photos** page. Capitals and accents don't matter.

| You type | You get |
| --- | --- |
| `Paris`, `Texas`, `France` | Photos taken there |
| `Paris, Texas` | Photos from the town of Paris in Texas |
| `Mom in Paris`, `Mom smiling in Paris 2019` | Mom in Paris, and Mom smiling in Paris in 2019 |
| `usa`, `uk`, `holland` | A few usual country names work too |
| `place:Florence`, `place:"New York"` | Always the place, never a person or an AI tag. Use quotes when the name has more than one word |

- **People come first.** If someone in your library is called Florence, `Florence` finds that person, and a line under the search box says so. `place:Florence` finds the city.
- **Expression words stay expressions.** `surprise` means surprised faces. For the town in Arizona, type `place:Surprise`.
- **Bigger towns reach a little further in search.** A town of 100,000 people or more also finds photos taken just outside it. `Las Vegas` finds photos from the Strip, which the Places page lists under Paradise.
- Only places you have photos from count. Other words keep the meaning they had.
- In a very big library, a search made right after starting may show **Working out where your photos were taken...** for a moment. The result appears by itself.

## Why does a photo have no place?

- The camera or phone didn't save a position. Phones do that only while location is turned on for the camera.
- Messaging apps and websites usually remove the position from the photos they send.

## Limits

- The place is the nearest sizeable town, not an address. Towns under 15,000 people are left out, except capitals, so a photo from a village shows a bigger town nearby.
- Close to a border, the country can be the neighbouring one.
- Towns are known by their main name in the list: `Munich` works, `München` does not.

<sub>Place names: [GeoNames](https://www.geonames.org/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), reduced to capitals and towns with 15,000 people or more.</sub>
