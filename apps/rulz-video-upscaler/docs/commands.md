# Commands from outside the window

`src/shared/commands.ts` lists every command with its values. The command line (`src/cli`) and the helper use the same list, so neither can do
something the other rules do not allow.

## Who does what

- **The window** owns the open project and its Undo steps. Commands with `side: 'window'` run there (`Store.perform`): main sends
  them over and waits for the answer. Before it answers, the window hands its project to main, so the next command sees the change.
- **Main** does the rest: files, faces, the render and the results. Before `start`, `save-project`, `open`, `close` and `quit` it lets the window hand over what still waits there.
- `frame` in the answer of `show` is the frame on the stage: `faces` without a frame looks there. `askedFrame` turns `frame` and `second` into a frame for both sides.
- For `box-photo` main keeps the photo first and then sends the window `{ "cmd": "box-photo", "args": { "box", "id", "name", "url" } }`, with the kept photo in the place of the path.
- One command at a time. The next one waits. `status`, `stop`, `results` do not wait for anybody, so a long `open` or `follow` can be watched.
- Every rule of the window counts here too: the checks before a render, the sizes, the limits. Nothing agrees to a license: a render that
  needs one is refused with a sentence, and the person agrees in the window.
- `start` without `download` has to know which models are here. After a start of the app nobody does, so it has WanGP loaded first and looks, which can take
  minutes. Meanwhile `status` says `starting`. `stop` counts then too: the render does not begin.
- `start` is fine only when the render has begun. One that was stopped or failed before the answer is a refusal.
- `release` does what the button on the Engine page does. Whoever needs the graphics card after a render asks for it, because the app otherwise
  keeps its models for some minutes, as set on the Engine page.
- After `quit` was answered, nothing begins any more, neither by a command nor by a click. Then the window closes as the person would close it, so what was
  typed last is kept.
- Nothing asks a question in a dialog during a command from outside: what would have to be asked is refused with that sentence.
  A project that is opened once more as it is already asks nothing, so a script can render the same project file again.
  With another setup in the app the same file needs `replace`, and Undo in the window brings back what was there.
- No command deletes a file, forgets a person or changes a setting.

## Several that belong together

A person or another program can come between two commands. So a command may carry `only` beside its values, and is refused when it does not hold any
more:

- `"only": {"open": 7}`: the file opened with this number (`turn` in the answer of `open`) is still the open one. Every opening has another number,
  also of the same file. Main looks at it, and the window once more, because another file can come while the command is on its way.
- `"only": {"stops": 2}`: nobody said `stop` since `status` answered with this number. Every `stop` counts, also one that found no render.

`start` looks at its file, its mode and the models again after every wait, right before the render begins.

A refusal can have a `why` beside its message. It is for whoever has more files to render: `stopped` (somebody stopped it), `app` (no file can be
rendered now, or somebody else opened another file) or `mode` (the models or a license for this mode are missing). Without it the reason is this
one file.

## Who uses it

Besides the command line, **RulZ Render** (`apps/rulz-studio/src/main/clipUpscale/client.ts`) talks to the pipe directly, to upscale the clips it made. It is
installed and updated on its own, so a change of the lines, of the answers it reads (`status`, `open`, `start`) or of `why` has to work with
the Render that is out already, or raises `version` in `command-line.json`.

## The command line

`rulz-upscale.cmd` starts `out/main/cli.js` with the app's own Electron as Node (`ELECTRON_RUN_AS_NODE`). It talks to the running app. When none
runs, it starts one with `--minimized` and waits for it.

- **Where:** a named pipe with a random name (`\\.\pipe\rulz-upscaler-<32 hex>`; on other systems a socket in the app's data folder). Name and
  key are in `command-line.json` in the app's data folder: `{ "version": 1, "pipe": "...", "key": "<64 hex>", "pid": 1234 }`. The file is made anew at
  every start, readable for this Windows account only, and deleted at the end. Another account or a web page does not get at the key.
- **Lines:** one JSON object per line, UTF-8, LF, at most 1 MB.
  - Ask: `{"id":1,"key":"...","cmd":"open","args":{"path":"C:\\clip.mp4"}}`
  - Answer: `{"id":1,"ok":true,"value":{...}}` or `{"id":1,"ok":false,"message":"A sentence."}`, with `"why"` when there is one
  - Several asks may be under way on one line; the answers come when they are ready, each with the `id` (a whole number) of its ask. Who leaves
    does not stop what was asked.
  - A wrong key gets one answer and the line is closed. A line that is no JSON, or too long, closes it too.
- Paths are full paths: the command line makes them so, and the app refuses any other.

Exit codes: 0 fine, 1 the app said no or a render failed, 2 the command was written wrong, 3 the app could not be reached, 130 Ctrl+C while waiting.

Made of the commands above, in `src/cli` only:

- `render FILE...` does `open`, `set`, `skin`, `start` and waits, for one file after the other. All of them carry
  `only`, so a file is never mixed up with another one. It goes on after one that failed. It ends the row when somebody said `stop`, the app was closed, or
  `why` is `app`; with `mode` only as long as no file is finished, because later ones can have another mode. `wait` and `start --wait` wait for a render and
  print its files; `wait` also for one that is about to begin.
- The waiting asks for `status` once a second. Ctrl+C ends only the waiting: the render goes on in the app.
- `stop`, `quit`, `release` and `wait` do not start an app that does not run. For `quit` and `release` that is fine, for the other two it is exit code 3.
- Results go to stdout, one path per line; progress and messages to stderr. With `--json` stdout has only lines of JSON, in plain ASCII.
  The plain paths are UTF-8, which `for /f` in cmd and Windows PowerShell do not read as such: whoever takes paths with letters like `ö` needs `--json`.

In development `node out/main/cli.js` does the same after a build. `RULZ_UPSCALER_APP` names another program or a source folder to start, and
`RULZ_UPSCALER_DATA` another data folder; an app started from here gets it as `--user-data-dir`.
