# Qwen3-VL Image Tag Matching service

A local HTTP service that takes images plus the user's selected tags. For each image and each tag it returns a match
boolean, a confidence and a short evidence string. It implements the "Qwen3-VL Image Tag Matching — Build Spec".

- **It handles:** model calls, image preprocessing, prompting, output parsing and caching.
- **The app handles:** page scraping, the tag picker and on-page highlighting.

The Image Crawler uses this package as a library and does not start the service. You need the service only for other
programs and for the scripts under [Tests](#tests).

```
app/extension ──POST /classify──▶ image_detection (127.0.0.1:8090) ──▶ llama-server (127.0.0.1:8080) ──▶ Qwen3-VL-8B Q8_0 + F16 mmproj
                                        │
                                        └── SQLite cache  data/cache.sqlite3
```

## Requirements

Python 3.11+ with `fastapi starlette uvicorn h11 httpx pillow pydantic`. The app's install puts them in its `.venv`. To
install them there yourself, with pytest for the tests, from this folder (`image_detection`):

```powershell
..\.venv\Scripts\python.exe -m pip install -e ".[test]"
```

**HEIC photos (optional, advanced):** reading them needs the extra package `pillow-heif`, which is not installed by default:
`..\.venv\Scripts\python.exe -m pip install -e ".[heif]"`. Version 1.3.0 or newer is needed (older
ones have a known security problem).

## Running it

Run both commands from this folder (`image_detection`), each in its own window.

1. **Start llama-server** (it needs to stay running). While the Image Crawler runs, its model server is already on port
   8080, so skip this step.

   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\start_llama_server.ps1
   ```

2. **Start the service:**

   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\start_service.ps1
   ```

   It uses the app's `.venv` when there is one, else `python` on PATH. The same by hand, from the app folder:
   `.venv\Scripts\python.exe -m image_detection --port 8090`.

If you change `-Parallel` on llama-server, set `LLAMA_PARALLEL` to the same value.

| Option of `start_llama_server.ps1` | Default | |
|---|---|---|
| `-Gpu` | `0` | index as in `nvidia-smi` |
| `-Ctx` | `8192` | total context, shared by the slots; the spec has `16384` |
| `-Parallel` | `2` | slots |
| `-KvType` | `q8_0` | type of the KV cache; `f16` is the older, larger one |
| `-Port` | `8080` | |

<details>
<summary>Which llama-server and model it uses, and the flags</summary>

It takes the first of these it finds:

1. `$env:LLAMA_SERVER_EXE`
2. the llama.cpp build the launcher puts in the app's `llama.cpp\` folder
3. the newest CUDA 12 `llama-server.exe` bundled with LM Studio

It loads `image_detection\LLM\Qwen3-VL-8B-Instruct-abliterated.Q8_0\` with:

```
-ngl 99 -fa on --jinja -c 8192 --parallel 2 -ctk q8_0 -ctv q8_0
```

That is 4096 tokens a slot with a q8_0 KV cache; a request needs ~1.6k tokens. It takes about 1.8 GB less VRAM than the
spec's `-c 16384` with an f16 cache.

It also sets `LLAMA_ARG_IMAGE_MAX_TOKENS`, so llama-server reserves VRAM only for pictures up to `MAX_EDGE` (about
260 MB less on an RTX 3090), unless you set that variable or `LLAMA_ARG_IMAGE_MIN_TOKENS` yourself.

</details>

## API

### `POST /classify`

```json
{
  "images": [
    {"id": "img-1", "data_b64": "<base64 or data: URL>", "mime": "image/jpeg"},
    {"id": "img-2", "url": "https://example.com/photo.jpg"}
  ],
  "tags": [{"id": "man_blonde_hair", "rubric": "SUBJECT: ... REQUIRE: ... EXCLUDE: ... FALSE IF: ..."}],
  "threshold": 0.7
}
```

```json
{"results": {
  "img-1": {"status": "ok", "cached": false,
            "tags": {"man_blonde_hair": {"match": true, "confidence": 0.91, "evidence": "blond man at left"}}},
  "img-2": {"status": "error", "cached": false, "message": "fetch failed: HTTP 403"},
  "img-3": {"status": "skipped", "cached": false, "message": "short edge 50 px is below the minimum"}
}}
```

**HTTP 503 `{"error":"model server down"}`** means llama-server is unreachable or was stopped mid-run. The app should show
a "start the model" message.

| Field | Meaning |
|---|---|
| `match` | already thresholded (`model_match AND confidence >= threshold`) |
| `confidence` | the raw value, so a UI slider can re-threshold without another call |
| `cached` | `true` when every tag for that image came from the cache, meaning no model call was made |
| `status` | `ok`, `skipped` (short edge under 96 px, never sent to the model) or `error` (fetch, decode or model failure) |

- To get the raw model answer, send `threshold: 0`.
- A bad image never fails the batch.
- A single call takes at most 64 images. Tag ids must be snake_case (`[a-z0-9_]`, up to 64 characters) and unique.
- For body-detail tags such as `woman_long_fingers`, the UI should default the threshold to **0.8**. The model is
  overconfident on small regions.

### `POST /expand_tag`

`{"text": "men with blonde hair"}` → `{"id": "men_with_blonde_hair", "rubric": "SUBJECT: ... REQUIRE: ... EXCLUDE: ... FALSE IF: ..."}`

Results are cached per normalized tag text. Show the rubric to the user and let them edit it before saving it.

The service never stores app-side tags: the app sends `{id, rubric}` on every `/classify`.

**Adult rule (beyond the spec).** A tag about people is treated as adults only, unless its text names a child. It only
affects rubrics generated by `/expand_tag`; rubrics the app sends to `/classify` are never rewritten.

<details>
<summary>How the adult rule works</summary>

- **About people:** the tag uses words like woman, men, person, blondes or redheads, or the generated SUBJECT describes a
  person.
- **Child words:** boy, girl, child, kid, teen, teenager, toddler, baby, infant and minor, plus their plurals.

The rule is applied twice:

1. The expansion prompt asks the model to make SUBJECT an adult and to list "children or teenagers" under EXCLUDE. It also
   asks for at least three specific near-misses and gives the spec's `man_blonde_hair` rubric as a worked example.
2. `enforce_adult_subject()` in [rubrics.py](rubrics.py) then checks the model's output:
   - if SUBJECT doesn't say "adult", it adds "an adult, not a child or teenager";
   - if EXCLUDE doesn't mention children, it adds "children or teenagers".

Changing the rule or the prompt means bumping `EXPANSION_VERSION` in `service.py`, so cached rubrics written under the old
rule aren't reused.

</details>

### `GET /health`

`{"model": "Qwen3-VL-8B-Instruct-abliterated.Q8_0", "server": "up", "slots_free": 2, "servers": [{"url": "http://127.0.0.1:8080", "up": true}], "stats": {"model_calls": 63, "retries": 0, "failures": 0}}`

`servers` and `stats` go beyond the spec:

- `servers` lists each llama-server from `LLAMA_URLS` and whether it answers (`server` is `up` while any one does).
- `stats` counts model calls, JSON retries and failures since startup.

### Using it as a Python library

```python
from image_detection import DetectionService, ImageInput, Tag, REFERENCE_RUBRICS

svc = DetectionService()                       # reads the same env vars
res = await svc.classify([ImageInput("a", data_b64=b64)],
                         [Tag("man_blonde_hair", REFERENCE_RUBRICS["man_blonde_hair"])])
```

## How it works

Each image is prepared, looked up in the cache, and sent to the model only for the tags that are not cached yet.

<details>
<summary>The pipeline, stage by stage</summary>

**Input**

- Uses base64 bytes if given. Otherwise fetches the URL server-side (10 s timeout, browser User-Agent).
- A failed fetch errors that image only.

**Preprocess**

- Applies EXIF rotation and takes the first frame of animations.
- Scales 16-bit grayscale (and 32-bit) images to 8 bits.
- Skips the image if the short edge is under `MIN_SHORT_EDGE` (96 px).
- Shrinks the long edge to `MAX_EDGE` without ever upscaling.
- Re-encodes as JPEG (quality `JPEG_QUALITY`, 90), or PNG if there is real transparency.

**Identity**

- SHA-256 of the re-encoded bytes.

**Cache**

- SQLite `(image_hash, rubric_hash, model_id)` → result.
- Only `ok` answers are cached. Tags that the model left out of its answer ("missing") are not.
- Editing a rubric invalidates only that tag.

**Prompting**

- One image per call with up to `MAX_TAGS_PER_CALL` rubrics.
- Uses the verbatim system prompt from the spec. The user message lists the exact keys the answer must contain.
- Sends `temperature 0`, `max_tokens = 60 + 40×tags`, and a `json_schema` response_format so llama.cpp's grammar sampler
  enforces valid JSON.

**Parsing**

- Strips markdown fences and parses from the first `{` to the last `}`.
- A missing tag becomes `false/0/"missing"`.
- Unparseable output is retried once with "Return only the JSON object."; truncated output is retried with
  `max_tokens×2`.
- A second failure gives `status: error` and nothing is cached.

**Concurrency**

- `LLAMA_PARALLEL` model workers per llama-server, one per slot.
- Further work, including work from concurrent requests, queues.

</details>

## Configuration (environment variables)

| Variable | Default | Notes |
|---|---|---|
| `LLAMA_URL` | `http://127.0.0.1:8080` | llama-server base URL |
| `LLAMA_PARALLEL` | `2` | must equal llama-server `--parallel` |
| `LLAMA_URLS` | (unset) | several llama-servers, comma-separated (e.g. one per GPU); see below |
| `CONFIDENCE_FROM_LOGPROBS` | `1` | confidence = the model's probability of its true/false answer (from token log-probabilities) instead of the number it writes; `0` turns it off |
| `LLAMA_TIMEOUT_S` | `60` | per model request |
| `MAX_EDGE` | `1024` | 768 is about 40% faster but loses hand and hair detail. Use 1280 only for fine-detail tags. Changing it changes image hashes, so the cache misses. Set it for `start_llama_server.ps1` too and restart that: llama-server shrinks pictures bigger than the size it was started for. |
| `JPEG_QUALITY` | `90` | quality of the JPEG the model gets. Changing it changes image hashes, so the cache misses. |
| `MAX_TAGS_PER_CALL` | `8` | larger tag sets are split across calls on the same image |
| `MAX_TOKENS_BASE` / `MAX_TOKENS_PER_TAG` | `60` / `40` | |
| `MIN_SHORT_EDGE` | `96` | |
| `DEFAULT_THRESHOLD` | `0.7` | |
| `MAX_IMAGES_PER_CALL` | `64` | |
| `FETCH_TIMEOUT_S` / `FETCH_CONCURRENCY` | `10` / `8` | |
| `MAX_IMAGE_BYTES` | `41943040` (40 MB) | a larger image gives `status: error` |
| `CACHE_PATH` | `image_detection/data/cache.sqlite3` | inside the package folder, regardless of the working directory |
| `IMAGE_CACHE_MAX_ROWS` | `300000` | rows kept per cache table (about 84 MB per 100,000 images); the oldest are removed when the cache opens. `0` = no limit |
| `IMAGE_DETECTION_ALLOWED_HOSTS` | (unset) | host names the API answers to besides this PC's own (`127.0.0.1`, `localhost`, `::1`), comma-separated; `*` = any |
| `MODEL_ID` | read from llama-server `/props` | the GGUF filename, used in cache keys |

**Several llama-servers (`LLAMA_URLS`):**

- Work goes to the least busy one.
- A server that stops answering (or takes a request and doesn't answer within `LLAMA_TIMEOUT_S`) is skipped for 15 s
  while the others carry on. The image it held is tried on another.

**Requests the API refuses:** those from another website's page, always, and a POST that does not state its size
(`Content-Length`).

## Tests

Run these from this folder (`image_detection`). The unit tests use a fake llama-server and need no GPU:

```powershell
..\.venv\Scripts\python.exe -m pytest
```

`acceptance.py` and `eval_labeled.py` need the running service (port 8090) and the model; see [Running it](#running-it).

```powershell
..\.venv\Scripts\python.exe scripts\acceptance.py          # live checklist against the running service + model
..\.venv\Scripts\python.exe scripts\eval_labeled.py        # precision/recall per tag on tests\labeled\
..\.venv\Scripts\python.exe scripts\eval_labeled.py --yes F:\yes --no F:\no --text "women with blonde hair"   # folder mode
```

**Still open:** precision/recall per tag on 20 labeled images ⏳ **needs the image set**. Put the images in
`tests\labeled\`, copy `labels.example.json` to `labels.json`, list the positives, then run `eval_labeled.py`.

<details>
<summary>Measurements from 2026-10-29</summary>

Folder mode, "women with blonde hair", 10 yes / 10 no images:

| Rubric | Correct | Precision | Recall |
|---|---|---|---|
| Generated by `/expand_tag`, spec prompt only | 19/20 | 0.91 | 1.00 (it matched a blonde child) |
| `REFERENCE_RUBRICS["woman_blonde_hair"]` (hand-tightened) | 20/20 | 1.00 | 1.00 |
| Generated by `/expand_tag` with the adult rule (v2), "women with blonde hair" and "blonde women" | 20/20 each | 1.00 | 1.00 |

Spec checklist status (RTX 5060 Ti / 4060 Ti, 16 GB each; with the earlier `-c 16384` f16-cache flags, so the VRAM figure
is now lower):

| Check | Result |
|---|---|
| llama-server up, `/health` up, VRAM < 14 GB after warm-up | ✅ 12.3–13.2 GB |
| 50 consecutive classify calls pass the schema, zero retries | ✅ 50/50, 0 retries, ~1.9 s/image |
| Re-sent page fully cached; one new tag runs one call per image | ✅ |
| 50 px image returns `skipped`, never reaches the model | ✅ |
| One image with 8 tags under 60 s | ✅ 5.5 s |
| Stopping llama-server mid-run gives HTTP 503 | ✅ (killed mid-batch); recovers automatically when restarted |

The 50-call run uses generated shape images (red circle / blue square), so it tests the pipeline, not accuracy on people.
Accuracy on the real tags comes from the labeled set.

</details>

## Notes

- **Model:** the spec names the official `Qwen3VL-8B-Instruct-Q8_0.gguf`. This setup uses the *abliterated* Instruct
  variant in `image_detection\LLM\...` with its F16 mmproj: the same architecture and the same prompt format.
- **Switching models** never serves stale cache entries: `/health` reports the model's actual filename, which is also the
  cache `model_id`.
- **No SigLIP pre-filter** until the labeled eval has been measured (per the spec).
