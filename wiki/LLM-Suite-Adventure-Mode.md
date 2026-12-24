# Adventure Mode

**Adventure mode** (`Ctrl+8`, since 0.28.0) plays choose-your-own-adventure stories with the model you have loaded. The model writes a passage in the second person and offers a few choices; you pick one or type what you do, and the story goes on from there. Every step is kept, so you can go back and take another path at any time.

You can also play from your phone with [RulZ Writer for Android](Writer-Android-App) 0.2.0 or later.

## Starting an adventure

Press **New adventure** on the Adventure page and pick how to start:

- **Your own idea** (the default): fill in the form yourself, or let one of eight **Starter ideas** fill it with a ready-made opening you can then change.
- **From a Writing project**: use the world of a project from your [Writing](LLM-Suite-Writing-Mode) folder.

<details>
<summary>What the form asks, and what a project brings along</summary>

**The form**

- A title, a genre, the premise, your character and the tone.
- The passage length (short, medium or long) and how many choices each passage offers (2 to 4).
- The model and the temperature.

**A Writing project**

- Its title, chapter summaries and story-bible entries (characters first, then places, then the rest) are copied into the adventure as its world, up to about 12,000 characters.
- The copy is made once; later changes to the project don't reach the adventure, and the adventure never changes the project.

</details>

The model writes the opening as soon as the adventure is created.

## Playing

- **Choose**: press a choice, or its number key **1** to **4**. The next passage streams in, then its choices appear.
- **Do something else**: type what you do in the box under the choices and press **Enter**.
- **Go back**: **Go back here** on any earlier passage makes it the current one, and its choices become available again.
- **Paths you already took**: a choice you took before shows as visited, and pressing it goes to that path instead of writing a new one. **Shift+click** (or Shift and the number key) writes it again as a new path.
- **Other paths**: where a step has more than one passage, **Previous path** and **Next path** switch between them. The **Map** tab in the side panel shows the whole tree.
- **Endings**: the model can end the story. You can still play on from an ending by typing what you do.

### Changing passages

Point at a passage to see its buttons. **Try again** and **New choices** are on the passage you are at.

- **Try again** writes the latest passage again from the same choice, as another path; the old one stays. (Not on the opening: an adventure has one.)
- **New choices** keeps the passage and asks for a new set of choices.
- **Edit** changes a passage's text, its choices or its state by hand.
- **Delete branch** removes a passage and everything after it **for good** (desktop only).
- **Stop** stops the model. A passage that was already written is kept.

## Tracked state

After each passage the model notes what changed: items you picked up or lost, stats (such as health or gold) and facts (such as "met the ferryman"). The **State** tab in the side panel shows them, and the model is asked to stay consistent with them.

Each passage keeps its own state, so going back to an earlier passage also goes back to what you carried then. When you edit the state of an earlier passage, the change carries down to every passage after it on that branch.

## Export

**Export** saves the path you are on (from the opening to the current passage) as one Markdown story, with your choices in between. On the phone it opens the share sheet, or copies the story.

## Good to know

- Adventures are saved in the app's data folder, in `adventures\`, one file per adventure. **Delete** sends an adventure to the Recycle Bin.
- One model job runs at a time on the computer: an adventure passage, a phone [Writing](Writer-Android-App) run, or a chat waits until the other is done, and the app says why.
- Long stories are fitted to the model's context: older passages are left out (the opening is kept as long as possible), and the app tells you when that happens.
- Settings (genre, tone, length, choices, model, temperature) can be changed in the side panel's **Settings** tab at any time; they apply from the next passage.
- A model can have its own sampling, load settings and extra prompt for Adventure: see [Settings per mode](LLM-Suite-Loading-Models#settings-per-mode).
- If the desktop and the phone change the same passage at once, the second save is refused and you are asked to look again, never overwritten. Each device keeps its own place in the story.

## Status

New in 0.28.0, and not yet tried with a real model, in the running app or on a real phone.
