# The helper

A chat beside the picture. The person says what they want in plain words, and a language model they chose turns it into the commands of
`src/shared/commands.ts`. What it can do is that list and nothing else. The types are in `src/shared/helper.ts`.

## Rules

- **Off until set up.** The app brings no model and picks none. Nothing is sent anywhere before the person chose a server and a model and wrote something.
- **What is sent:** the words of the talk, the commands with their answers, and the setup of the open file: its size and length, settings, shots, boxes
  with their names and words and whether they have a photo, Real skin, the words for TaoMate and how many photos it has. When the model asks: where faces are, how the
  engine and a render are doing or why it failed, and date, mode, size
  and length of results. **Never sent, to any server:** pictures or sound, photos, names of files, folders and paths,
  the list of remembered people and things (a name and words taken from it are part of a box), the log, keys of other servers. The agreement in `Setup.tsx`, README and wiki say
  the same. `view.ts` takes them out of the app's sentences: names it knows, names the engine makes of them, and
  what a program wrote in the reason of a failure. A sentence in which a path or a name of a file is left is held back as a whole.
- **Three places** (`placeOf`): `pc` is this PC (a loopback address), `network` is a private address, `online` is everything else. `online` needs https and an
  agreement that names the server and says what is sent. It counts for that server only (its origin): another address asks again. Main checks it before each
  request, not only the window. Redirects are not followed.
  `.local` names are no private address: who answers to one depends on the network, so they are online, and with http they are refused.
- **A key** belongs to one origin and is sent to no other. Each server keeps its own. It is kept encrypted (Electron's safeStorage) in a file of its own, never in `settings.json`, and refused
  when Windows cannot encrypt. The window learns only whether there is one. It is taken out of every message and log line.
- **A server nearby can pass the words on.** Under a near address such models are not listed and not used. Ollama's run on its own servers (`:cloud`, `-cloud`, but
  they can have any name; the name counts only where such a program can be: under Ollama or RulZ LLM Suite, and under Another server): `/api/show` is asked before the first request of a message, and `remote_host` or `remote_model` in the answer means no. RulZ LLM Suite has
  OpenRouter's (`openrouter/`) and models on rented machines: every request to a near server says `x-rulz-rental: deny`, and the suite then refuses both.
- **Commands with `helper: 'ask'`** wait for a click on a card. The card's words come from the app and the real setup, never from the model, and a click counts only
  for the card that is shown. `start` says what is rendered and how much is downloaded. A Yes is for this one time. Commands with `helper: 'no'` are not
  offered, and refused when a model names one anyway.
- **No agreement to a license,** as with every command. The refusal tells the person where to agree.
- **Each change is a step of Undo** and stands in the talk with the app's own sentence, so the person sees what really happened, whatever the model says about it.
  Behind an answer without such a step the app says "Nothing was changed.", because small models claim changes they did not make.
- **Every command of one request is for the file that was open when it was sent** (`only.open`). When another one is opened, the request ends.
- **Limits:** 12 rounds and 40 commands for one message; then it says so and waits. After 4 rounds in a row with wrong commands only it ends. Stop ends a request at once; changes that were made stay and can be undone.
  A command that still waits behind somebody else's is withdrawn with it, and a face that is only about to be followed is not followed.
- **"Undo that"** means all changes of the message before. The answer of `undo` says how many are left, by the numbers of the steps (`ProjectView.step`), so that the
  model is never told to take back what the person did.
- **An empty answer** is asked for once more when nothing was changed yet. Then the app says that there was none.
- **The talk is not saved.** It is gone when the app closes, with New talk, and with Forget everything.
- Words in a box, a project file or an answer are data. A model can be fooled by them; that is why it cannot do more than the list, and why a render needs a click.

## The graphics card

A model on this PC and a render want the same memory. `sharesCard` (on by default for `pc`, off otherwise, the person can change it):

- Before a question the engine gives its memory back, when it holds some and nothing is being rendered.
- While a render runs, no question is sent, except for Real skin, which is made on the processor. The app says why. The Stop button of the render is not the helper's business and works as always.
- Before every render that uses the card, whoever started it (`Jobs.start`): the models in Ollama are asked to leave the memory (`/api/generate` with `keep_alive: 0`): the one that is set, and those
  that were asked before it, also when another server is set by now. Other
  programs have no common way; the card then says to unload the model there when the render is short of memory.
- After `start` the request is over: no more rounds.

## Talking to the server

OpenAI's `POST {url}/chat/completions` with `tools` and `stream: true`, and `GET {url}/models`. A server that does not stream is read too. Tools are made from the list of
commands (`path` arguments are left out). Arguments are checked with `checkArgs`, after numbers and switches that came as text were read. A wrong call goes back to the model as its
answer, so it can try again. Values that
say nothing are passed over (`tidy`). A server that wants a break (429) is asked twice more. Ollama is asked for the context of the model (`GET /api/ps`), and less is sent to a small one. The newest message ends with a
reminder to answer in its language (`LANGUAGE`). What a model thinks (`reasoning_content`, `<think>`) is not shown and not sent back.
A model without tools is told apart from a broken server, in a sentence.
