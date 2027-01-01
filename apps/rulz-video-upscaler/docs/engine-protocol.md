# The engine's protocol

The app starts one engine process and talks to it over its input and output: one JSON object per line, UTF-8, LF.
Everything the engine or WanGP prints goes to the error output, which the app keeps as the log.

```
<python> -I -u -X utf8 <engine>/service.py --work <folder>
         [--wangp <folder> --config <folder> --models <folder> --loras <folder> [--shared-models <folder>]... [--shared-loras <folder>]]
```

- `--work`: where kept parts, cut shots, small pictures and previews go. Made when missing. Its folder `wangp` is for a running render only and is
  emptied at every start.
- `--wangp`: WanGP's folder. Without it the engine can look at videos but not render.
- `--config`: the app's own folder for `wgp_config.json`. The engine writes that file.
- `--models`: where model files are looked for first and where missing ones are downloaded to. `--loras`: the same for LoRAs.
- `--shared-models`: more folders to find models in, for example those of a WanGP the person has. WanGP tidies up old model
  files when it starts; the engine keeps it from doing that in these folders.
- `--shared-loras`: the LoRA folder of a WanGP the person has. The engine links the LoRAs it needs from there into `--loras`
  (or copies them, from another drive), because WanGP also writes next to the LoRAs it uses.

The app chooses the graphics card with `CUDA_VISIBLE_DEVICES` (nvidia-smi's index, with `CUDA_DEVICE_ORDER=PCI_BUS_ID`).

The process ends when its input closes. Exit code 0, or 3 when the arguments are wrong.

## Lines from the engine

First line: `{"event":"hello","protocol":1,"pid":1234,"python":"3.11.14"}`

Answers carry the `id` of the command:

- `{"id":5,"ok":true,"result":{...}}`
- `{"id":5,"ok":false,"error":{"kind":"user","message":"Could not open clip.mp4."}}`

`kind` is `user` (a sentence for the person), `busy` (a render is running) or `bug` (unexpected; `message` is still a
sentence, the details are in the log).

Events without an `id`:

- `{"event":"job","job":{...}}` while a render runs, at most 5 per second, and at every change of `state`.
- `{"event":"engine","loaded":true,"held":true}` when WanGP was loaded, or when it holds or gives back graphics memory.
- `{"event":"follow","share":0.4}` while a `follow` runs, at most 5 per second.

## Commands

A command is `{"id":n,"cmd":"...", ...}`. Commands that look at a video run beside a render.

| Command | Fields | Result |
| --- | --- | --- |
| `open` | `path` | `source`, see below |
| `cuts` | `path` (a video) | `{"cuts":[0,120],"frames":240,"fps":24.0,"start":0.0,"seconds":10.0}`: first frame of every shot, always starting with 0, and the clock of the video, now that all of it was read. Kept, so asking again is quick |
| `thumbs` | `path`, `frames`, `width` | `{"files":[...]}`: one JPEG path per frame asked for, `null` where it could not be read |
| `preview` | `path` | `{"file":"..."}`: a small H.264 copy with the same pictures at the same times, for files the window cannot play |
| `skin` | `path`, `frame`, `shot`: `[first frame, frame after the last]`, `skin` as in a job, `width` of the finished picture, `face`: `[x,y]` or `null` | `{"before":"...","after":"...","width":900,"height":600,"faces":[{"x":0.5,"y":0.4,"width":0.1,"height":0.2}],"face":0,"frame":20}`: one face of that frame close up, as two PNG files. `faces` are shares of the picture; `face` in the command picks the one nearest to it, else the largest is shown |
| `follow` | `path`, `shot` as in `skin`, `frame`, `centre`: `[x,y]` in dots of the video, `size`: share of its width | `{"keys":{"12":[640,360]},"size":0.3,"from":0,"to":80,"fits":true,"ends":[null,"gone"]}`: places for a box so that it goes with the face that is in it on `frame`, as `keys` of a box in a job. `size` can be larger than asked, so that the face fits; `fits` is false when no box is large enough for it. `from`, `to`: where the face was followed. `ends`: why not to the start and to the end of the shot: `null` (it was), `gone` (hidden for more than 8 frames), `near` (somebody else may have taken its place). An error when no face is in the box |
| `faces` | `path`, `frame` (0 for a picture) | `{"faces":[{"x":640,"y":200,"size":96}]}`: every face on that frame, in dots of the source and from left to right, 16 at most. `x`, `y`: its middle, `size`: the width of the face itself. `[]`: none was found. An error when there is no such frame. Needs neither WanGP nor a graphics card, and nobody is recognized |
| `forget` | `path`, `only`: a command, optional | `{}`: nobody waits for the `cuts`, the `preview` and the `follow` of this file any more, or only for the one named. Those that run or wait are ended and answer with an error |
| `warm` | | `{"version":"24.11"}`: loads WanGP. Slow the first time |
| `models` | | loads WanGP, then `{"state":"missing|partial|ready","missing":[{"name":"...","bytes":n|null}],"hdr":[...],"taomate":[...]|null}`. `hdr`: what only an HDR render downloads, `taomate`: what TaoMate downloads, `null` when this WanGP has none that fits. Neither counts for `state` |
| `start` | `job` | `{"job":"<id>"}`; the rest comes as events |
| `stop` | | `{"stopping":true|false}` |
| `release` | | gives the graphics memory back: `{"held":false}`. `busy` while a render runs |
| `usage` | | `{"bytes":n}`: size of the kept parts and previews |
| `clear` | | removes them: `{"bytes":n}`. `busy` while a render runs |

### source

```json
{"path":"C:\\clips\\a.mp4","name":"a.mp4","kind":"video","width":1280,"height":720,"frames":240,"fps":24.0,
 "start":0.0,"seconds":10.0,"counted":false,"audio":true,"hdr":false,"playable":true,"bytes":1234567,
 "stamp":"a.mp4|1234567|1767100000"}
```

`kind` is `video` or `image` (then `frames` is 1). `playable` says whether the window can play the file itself.

`frames`, `fps`, `start` and `seconds` are the video's clock. A file is often wrong about them, so `open` goes by the first
pictures and `cuts` by all of them; `counted` tells whether that happened already. `start` is when the first frame is shown, in
seconds: the sound can start earlier. Frame *n* is the picture that is on the screen in the middle of its time, at
`start + (n + 0.5) / fps`. For a video whose frame rate changes, `fps` is its usual rate, and a picture that stands longer counts
as several frames. All commands, boxes and cuts count frames this way. The numbers of a video that was not counted yet are those
of its first look, so the app works them out anew when `cuts` answers with another clock.

### job (in `start`)

```json
{"source":"C:\\clips\\a.mp4","mode":"upscale","speed":"fast","size":"fullhd","how":"one","faithful":true,
 "cuts":[0,120],"skipped":[120],"output":"D:\\Videos\\RulZ Video Upscaler",
 "boxes":[{"id":"b1","name":"Face","text":"","photo":null,"size":0.2,"trust":1.0,"moves":true,
           "keys":{"0":[640,200],"96":[700,210]}}]}
```

- `mode`: `upscale` (the whole picture and the boxes), `objects` (only the boxes), `hdr` (the whole picture, no boxes), `taomate` (the whole picture with
  TaoMate, no boxes, videos only), `skin` (only Real skin on the faces, the size stays, no model is loaded).
- `skin`: `{"who":"woman-41","sharp":0.3,"strength":0.3,"pores":1.0,"lines":0.0,"freckles":0.0,"shine":1.0,"seed":0}`, numbers from 0 to 2: Real skin
  on the faces after the render, on up to 8 at a time. Left out: none. `hdr` ignores it.
- `taomate`: only with that mode: `{"photos":[{"photo":"D:\\...\\a.jpg","text":"Ana","shot":120|null}],"text":"","repaint":0.65}`. Up to 6 photos;
  `shot` is the first frame of the only shot a photo is for. `repaint`: how much is drawn anew, 0.2 to 0.9. `speed` does not count.
- `speed`: `fast` or `full`. `size`: `fullhd` or `2k`. `how`: `one` file, or `apart`: every shot as its own file.
- `faithful`: where the model's picture does not match the source, the source is kept, and the result's `note` says how much of the
  image that was, and of each box when it was much. Left out means no, and `hdr`, `taomate` and `skin` ignore it. Kept parts do not depend on it.
- `cuts`: first frame of every shot. `skipped`: the first frames of the shots to leave as they are.
- `boxes`: `size` is the box's width as a share of the picture's width (0.05 to 1), the box is always 16:9. `keys` are the
  centre of the box in pixels of the source, by frame of the source. `moves` false: the first key counts for the whole shot.
  `trust` (0.4 to 1): how closely the box keeps to the video, lower is freer. A box belongs to the shot that holds its first key;
  keys outside that shot are ignored. `photo` is a full path or null.

### job (in events)

```json
{"id":"3f2a","state":"running","stage":"The whole picture","detail":"Denoising 3/8","progress":0.42,"elapsed":130.2,
 "left":180.0,"part":{"n":1,"of":3},"shot":{"n":1,"of":2},"download":null,"kept":0,"result":null,"error":null}
```

- `state`: `starting`, `running`, `stopping`, then one of `done`, `stopped`, `error`.
- `progress` (0 to 1) covers the whole job and never goes back. `left`: seconds, `null` until there is enough to go by.
- `download`: `{"name":"...","done":bytes,"total":bytes|null,"speed":bytes per second}` while WanGP downloads a model file.
- `kept`: finished parts reused from an earlier render.
- `error`: a sentence.
- `result` (when `done`):

```json
{"files":["D:\\...\\a_fullhd.mp4"],"before":"C:\\clips\\a.mp4","kind":"video","width":1920,"height":1088,"hdr":false,
 "playable":true,"spots":[{"name":"Face","width":0.2,"points":[[0,0.5,0.28],[1,0.55,0.3]]}],"skin":false,"note":null}
```

`spots`: where each box is, as shares of the time and of the picture, for the compare view. `before` is what to compare the
first file with (with `apart`, the first shot's own clip). `skin`: a face got Real skin. `note`: one or more sentences, or null.
