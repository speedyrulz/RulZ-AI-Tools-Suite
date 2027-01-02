# Local API Server

The **Developer** page (Ctrl+4) runs an HTTP server that exposes your models to other programs through **OpenAI-compatible** and **Anthropic-compatible** APIs. Anything that can talk to those APIs (scripts, editors, other apps) can use the models in your library, with no cloud and no separate engine.

![The Developer page: server settings and model loading](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/llm-suite/screenshots/06-developer-api.png)

RulZ Coding Agent uses this server. Since **0.70.0** a note on the page points to where its model settings are: open a model on **My Models** and choose **Settings for: Coding** (see [Settings per mode](LLM-Suite-Loading-Models#settings-per-mode)).

## Quick start

1. Open the **Developer** page and choose a **Port**. The default is **1234**, which LM Studio also uses; if that is taken, the page tells you, and you can pick another one.
2. Click **Start server**. The status line shows the address, for example `127.0.0.1:1234`.
3. Point your program at `http://127.0.0.1:1234/v1`.

<details>
<summary>Example calls (curl and Python)</summary>

```
curl http://127.0.0.1:1234/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"YOUR-MODEL-NAME","messages":[{"role":"user","content":"Hello!"}],"stream":true}'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:1234/v1", api_key="not-needed")
r = client.chat.completions.create(model="YOUR-MODEL-NAME", messages=[{"role": "user", "content": "Hello!"}])
print(r.choices[0].message.content)
```

The page generates examples with a model from your library filled in, including the API key if you set one.

</details>

## Models

The `model` field is the name shown on **My Models** (the file name without `.gguf` or `.basalt`). The server also accepts the model's path in the library, its file name, or any part of the name that matches **exactly one** model.

If a name matches several models, use the full path (`GET /v1/models` shows each model's id).

### Load on request

A request for a model that isn't loaded loads it first, with that model's saved settings.

<details>
<summary>More details</summary>

- If a request names a model that **isn't loaded**, the server loads it with that model's saved settings and then answers.
- The request log shows a `load` state while that happens, and several simultaneous requests for the same model share one load.
- If loading fails, the client gets a clear error (`503`).
- A model that is already loaded or loading, whether you loaded it or another request did, is used as it is, even if its settings differ from the saved ones.

Loading for a request follows the app's **Unload the previous model when loading another** setting (**Settings → Models**, on by default). With it on, a request for a different model unloads whatever is loaded first, including models you loaded yourself, so clients that alternate between two models will keep reloading them.

To serve several models at once, turn that setting off (and make sure they fit in memory together).

</details>

### Idle unload

Models the server loaded are unloaded after 10 idle minutes (you can change it).

<details>
<summary>More details</summary>

- Models that **the server loaded** are unloaded after they have been idle for the **Unload after idle (minutes)** time (default 10; `0` means never).
- A model is busy while any request or chat uses it, including a long streamed reply and a chat waiting for you to approve a tool. The idle time counts from when the last one finished.
- The idle timer never unloads a model you loaded yourself from the app, and loading or ejecting a model by hand removes it from this tracking.
- The Developer page marks each loaded model as loaded by the **Server** or by the **App**.

</details>

### No model in the request

If a request has no `model` field, the server uses the first of these that applies:

1. the single loaded model, if there is exactly one,
2. the **Default model** from the page,
3. otherwise it returns an error.

### A model that won't fit

If a requested model fits in GPU memory only after unloading idle models, the server answers **409** with error code `model_wont_fit` (since 0.64.0, when **Unload the previous model when loading another** is off).

- The message names those models. Unload one with `POST /v1/models/{id}/unload` and try again.
- This includes a model on automatic GPU layers that used to load partly on the CPU.
- To have the server unload them itself, turn on **Let the API server unload idle models to make room** (Developer page, **Model loading**; off by default).
- Models in use are never unloaded.

### A model you don't have

Programs that ask for their own model name (Claude Code, say) get the loaded model (or your default model) instead.

<details>
<summary>More details</summary>

Some programs always ask for a model by their own name. Claude Code, for example, asks for `claude-sonnet-…`, and for a Haiku model for small background jobs.

With **Answer any model name** on (the default since 0.7.0, under **Model loading**), a request for a model that isn't in your library gets the same model as a request with no `model`: the single loaded model, otherwise the **Default model**. If several models are loaded and no default model is set, it still returns an error that says so.

The [request log](#request-log) shows "(asked for …)" next to the model when this happens, so a mistyped model name doesn't go unnoticed. Turn the switch off to get an error for any name you don't have.

</details>

### Model rules

Send the names other programs ask for to the local model you choose. *(0.100.0)*

<details>
<summary>More details</summary>

On the Developer page, add a rule with a name and the model that should answer. `*` stands for any text, and capitals don't matter. For example, `claude-haiku*` to a small model for Claude Code's background jobs, or `text-embedding-*` to an embedding model.

The server looks for a model in this order:

1. A model with exactly that name. A rule never replaces a model you have.
2. Your rules, from top to bottom. The first one that fits answers.
3. A part of a name that matches exactly one model.
4. The loaded or default model, if **Answer any model name** is on.

Each rule can load its model with the **Coding** or **Reverse engineering** load settings; a model that is already loaded is used as it is. With **Only if already loaded** ticked, the rule is skipped while its model isn't loaded. A skipped rule (its model is not loaded or is gone) leaves the name to the usual matching, which can pick a model loaded on a rental; send `X-RulZ-Rental: deny` to prevent that.

- Rules point to models on this PC only, never to OpenRouter or a rental, and can be changed only in the app.
- A load a rule asks for never unloads a model that is in use or reserved by another program. That request gets `503` and nothing is unloaded.
- With **Unload the previous model when loading another** on (the default), switching between two names still reloads a model each time, and an idle main model is unloaded. Turn it off to keep both, if they fit in memory together.
- Counting tokens never loads a model through a rule. Requests that change or unload a model don't follow rules.
- A request without a model name doesn't use rules.
- An embedding model may need `--embeddings` in its extra arguments.

The [request log](#request-log) shows the name that was asked for and the rule that answered.

</details>

## Endpoints

The OpenAI- and Anthropic-compatible endpoints the server answers, and what each one adds.

<details>
<summary>More details</summary>

| Endpoint | Notes |
| --- | --- |
| `GET /v1/models`, `GET /v1/models/{id}` | Your whole library, with extra fields: `path`, `arch`, `quantization`, `max_context_length`, `state` (`loaded` or `not-loaded`) and `loaded_context_length`. `/api/v0/models` returns the same list. |
| `POST /v1/chat/completions` | OpenAI chat, streaming or not. Tools and structured output work as in llama.cpp. |
| `POST /v1/completions` | OpenAI text completion. |
| `POST /v1/embeddings` | Embeddings, if the loaded model supports them. |
| `POST /v1/responses` | OpenAI Responses API. |
| `POST /v1/messages`, `POST /v1/messages/count_tokens` | Anthropic Messages API. PDF and Office files in a request are read for the model, on these and on the Chat Completions and Responses endpoints: see [Documents in requests](#documents-in-requests-0850). |
| `POST /tokenize`, `/detokenize`, `/apply-template`, `/infill`, `/reranking` | llama.cpp's own helper endpoints. `/completion`, `/completions`, `/embedding`, `/embeddings`, `/rerank`, `/v1/chat/completions/input_tokens` and `/v1/responses/input_tokens` are passed on to llama-server too. |
| `POST /v1/models/{id}/unload` | Unloads every running copy of that model, including one you loaded from the app, and replies with the model's entry plus `unloaded` (how many it stopped). (0.8.0+) |
| `GET` / `POST /v1/moe-cache` | Read, free or take back the GPU cache of loaded models. See [Free VRAM](#free-vram-0690). (0.69.0+) |
| `GET /v1/models/{id}/load-config`, `POST` the same | Read or change a model's saved load settings. See [below](#load-settings-from-other-apps). (0.3.5+) |
| `GET /props`, `/slots`, `/metrics`, `/lora-adapters` | llama.cpp status endpoints; pass `?model=` to say which model. |
| `GET` / `POST /v1/re/sessions/{id}` (0.13.0+), `GET /v1/re/overview`, `POST /v1/re/practice/{task}/prepare` and `/grade` (0.15.0+) | Reverse Engineering sessions and practice tasks for other apps. See [Sessions from other apps](LLM-Suite-Reverse-Engineering#sessions-from-other-apps). |
| `POST /v1/re/kit` (0.27.0+) | With `{"kitDir": "<folder>"}` (as `application/json`, a folder on this computer) changes the practice kit folder. |
| `GET /v1/re/skills` and `GET /v1/re/skills/{name}` (0.44.0+) | The RE skills' texts. |
| `GET` / `POST /v1/re/sets`, `GET /v1/re/sets/{id}` (0.49.0+) | Practice task sets for other apps: list them or generate one. |
| `GET` / `POST /v1/re/batches`, `GET /v1/re/batches/{id}`, `POST /v1/re/batches/{id}/stop` (0.49.0+) | Batch runs for other apps, such as RulZ LLM Trainer's Task scores: start a run of a model on this PC with or without LoRA adapters, read its score and every try's result, stop it. See [Batch runs from other apps](LLM-Suite-Reverse-Engineering#batch-runs-from-other-apps-0490). |
| `GET /health` | Returns `{"status":"ok","app":"RulZ LLM Suite"}`. |

Requests are forwarded to that model's `llama-server`, so behaviour, parameters and response formats are llama.cpp's. If a client disconnects mid-stream, generation stops.

**Reverse-engineering endpoints and web pages**

- Since 0.27.0 every reverse-engineering `POST` from a web page (a request with an `Origin` header) is refused. Since 0.95.11 the reverse-engineering `GET` requests are refused for web pages too.
- Since 0.95.11 web pages also can't change load settings (`POST …/load-config`), unload a model (`POST …/unload`) or change the MoE cache (`POST /v1/moe-cache`), even with CORS on. Chat, the model list and reading load settings stay open to them.
- Without an API key, the reverse-engineering `GET` requests are also refused under an internet-style host name (such as `pc.example.com`). Set a key to use them there.
- The skill, task set and batch run routes are refused for any web page: an `Origin` header, or a host name that is not this computer's.
- When the server listens on the network **without an API key**:
  - a `POST` to the task set or batch run routes is refused with `403`, from any program;
  - a `POST` to the kit, practice task and session routes is refused with `403` from another computer (0.115.0). Programs on this PC can still make them.

**Pictures, video and sound by web address**

- A web page or another computer can name them only at public web addresses (0.115.0). An address on this PC or the local network, or one that is not found, gets a `403` before a model is loaded.
- Send such a file itself, as a `data:` URL or base64. Programs on this PC are not limited.

**Limits and errors**

- A request body may be up to 64 MiB; a bigger one gets `413`.
- A body that isn't a JSON object, or a malformed URL, gets `400`. (0.15.1+ for the URL and for the app's own endpoints, such as load settings, RE sessions and practice tasks; before, a malformed URL could leave the request hanging.)

Anthropic example:

```
curl http://127.0.0.1:1234/v1/messages \
  -H "Content-Type: application/json" -H "anthropic-version: 2023-06-01" \
  -d '{"model":"YOUR-MODEL-NAME","max_tokens":256,"messages":[{"role":"user","content":"Hello!"}]}'
```

</details>

## Models that run on Basalt

Models that run on [Basalt](LLM-Suite-Basalt) (0.109.0+) answer on the same endpoints, and programs need no changes. Where Basalt takes a setting under another name or in another range, the app translates it. The [request log](#request-log) lists what had to be changed or left out.

<details>
<summary>What is different</summary>

- **Left out**, because Basalt has nothing like it: DRY, Mirostat, `top_n_sigma`, `adaptive_target`, `reasoning_budget_message` and adapter strengths per request.
- **XTC, typical sampling and dynamic temperature** look at the 64 likeliest tokens at most, so `top_k` becomes 64 when it is off or higher.
- **Avoided words** (`logit_bias`) work. A few models take them only when they are loaded for one request at a time; otherwise they are left out.
- **`n` above 1** gives one reply.
- **Missing endpoints** answer `404` with a sentence that says what to use: `/completion` and `/infill` (use `/v1/completions` or `/v1/chat/completions`), `/lora-adapters`, saving and restoring slots, and embeddings and reranking (load a GGUF model made for that).
- `/props`, `/slots`, `/metrics`, `/tokenize`, `/detokenize` and `/apply-template` work.
- **Pictures, videos and files** must be in the request itself, as a `data:` URL or base64 data. A file path or a web address answers `400`. To allow certain folders or sites, put `--image-dir` or `--image-url-host` into the model's extra Basalt arguments.
- **Thinking switched on by a request** works also when the model was loaded with thinking off. Without an effort level of its own it runs at `high`.
- **Room for the answer** is not added: Basalt always keeps room for it by itself, whatever is chosen on the Developer page.

</details>

## Documents in requests (0.85.0)

Another program can send a file along with its question, and the model gets the file's text. llama-server on its own leaves an Anthropic `document` out without saying so, and refuses the OpenAI kinds with an error.

```
curl http://127.0.0.1:1234/v1/messages \
  -H "Content-Type: application/json" -H "anthropic-version: 2023-06-01" \
  -d '{"model":"YOUR-MODEL-NAME","max_tokens":512,"messages":[{"role":"user","content":[
        {"type":"document","title":"report.pdf","source":{"type":"base64","media_type":"application/pdf","data":"<the file as base64>"}},
        {"type":"text","text":"What are the three main points?"}]}]}'
```

<details>
<summary>More details</summary>

**What can be sent**

| Request | The part | The file |
| --- | --- | --- |
| `/v1/messages`, `/v1/messages/count_tokens` | `{"type":"document","source":{…}}`, also inside a `tool_result` | `source` of type `base64` (`media_type` and `data`), `text` (`data` is the text) or `content` (text and image blocks). `title` and `context` are passed on to the model. |
| `/v1/chat/completions` | `{"type":"file","file":{"filename":…,"file_data":…}}` | `file_data` is a `data:` URL (`data:application/pdf;base64,…`) or plain base64. |
| `/v1/responses` | `{"type":"input_file","filename":…,"file_data":…}` | The same as for Chat Completions. |

**Which files are read**

- **PDF**: the text of every page, each under a `--- Page N ---` line. Add `"pages": "1-5,8"` to the part to read only those pages.
- **Scanned pages**: a page with little or no text is sent as its picture when the loaded model reads images (it has a vision projector). Otherwise the text says that the page has no readable text.
- **Picture limit**: at most 50 pictures per document are sent, and fewer when they take more than half a minute to read; the pages after that say so.
- **Word, PowerPoint, Excel** (`.docx`, `.pptx`, `.xlsx`): the text only.
  - A table row is its cells joined by ` | `, and slides and sheets each get a `[slide N]` or `[sheet name]` line.
  - A spreadsheet cell shows its stored value, so a date shows as a number.
  - Pictures, charts, comments and notes are left out.
  - The old `.doc`, `.xls` and `.ppt` formats are not read.
- **Text**: plain text, Markdown, CSV, JSON, XML, code and the like, as UTF-8 or UTF-16.

The model sees each file as `<document name="report.pdf" pages="12">` … `</document>` at the place the file had in the message.

**Limits**

- A PDF may have up to 600 pages. For a longer one, name the pages to read with `pages`.
- The whole request may be up to 64 MiB, and a file as base64 is a third larger than the file, so one file can be about 45 MB.
- Up to 64 documents per request.
- The file's text has to fit in the model's context length together with the rest of the request. Use `/v1/messages/count_tokens` to see how many tokens a file comes to.

**What is refused**

A file that cannot be read gets `400` with the reason, and nothing is sent to the model:

- a PDF with a password,
- a damaged file,
- a file type that is not read,
- a file given by a `file_id` or a link. The server keeps no files and downloads none, so send the file's bytes.

**Good to know**

- The same file always becomes the same text, and a file that was read is remembered for a while. A program that sends the file again with every message does not wait again, and the model does not re-read the conversation.
- The [request log](#request-log) shows what was read under **Before sending**, such as "1 document, 12 pages, 2 pictures read".
- Models at OpenRouter get the request as it was sent; the app reads documents only for models it runs itself, on this PC or on a rental.
- Reading is done on your PC, in the app. A large scanned PDF can take a few seconds.

</details>

## Fixes to requests (0.86.0)

The server makes four small changes to requests from other programs. None changes what was asked; each removes a way a request goes wrong on a local model.

<details>
<summary>More details</summary>

| Fix | What went wrong before | What the server does |
| --- | --- | --- |
| **Claude Code's first line** | Claude Code starts its system prompt with a line that is different for every conversation, so every new conversation made the model read the whole system prompt and tool list again, many thousands of tokens. | The part of that line that changes is replaced by zeros. Nothing else in the system prompt is touched. |
| **Tool order** | The same tools sent in another order change the start of the text too, with the same re-reading. | Tools are put in the order they were first sent in. New tools follow at the end. |
| **Effort levels** | A program asks for an effort level such as `medium` or `max`, the model's chat template does not have it, and llama-server answers `400`. Qwen4's template, for example, has only low, high and xhigh. | The nearest level the model has is sent (the higher of two equally near). This also applies to the app's own chat. |
| **Room for the answer** | A model that thinks can use a reply's whole token limit for thinking and end without an answer. Claude Code asks for 31,999 thinking tokens of a 32,000 token limit. | Thinking stops while part of the limit is left: a quarter of it, at least 512 tokens and at most half. |

- The first two fixes matter because the model server keeps what it has read only while the start of the text stays the same.
- The [request log](#request-log) shows each change under **Before sending**, such as "thinking limited to 24,000 of 32,000 tokens (31,999 asked)" or "effort "max" sent as "high"".
- **Room for the answer** can be turned off on the Developer page (**Leave room for the answer**), though not for [Basalt](#models-that-run-on-basalt) models. The other three are always on.
- A request keeps its own thinking budget when that already leaves room. A budget of `0` (thinking off) or `-1` (no limit) is the request's own choice and is left alone.
- A request with thinking turned off, without a token limit, or with a limit under 32 tokens is left alone too.
- A model loaded with a smaller **Thinking budget** keeps that budget.
- The fixes apply to models the app runs itself, on this PC or on a rental, on `/v1/messages`, `/v1/chat/completions` and `/v1/responses`. Models at OpenRouter get the request as it was sent.
- Effort levels need a llama.cpp build that reports them in `/props` (`chat_template_caps`). With an older build the level is sent as asked.

</details>

## Load settings from other apps

Other programs can read and change a model's saved load settings. RulZ Coding Agent uses this.

<details>
<summary>More details</summary>

Since **0.3.5**, other programs can read and change a model's saved load settings (the same defaults that **Save as this model's default settings** saves; see [Loading Models](LLM-Suite-Loading-Models)). RulZ Coding Agent's **Settings → Model settings** uses this.

```
curl http://127.0.0.1:1234/v1/models/YOUR-MODEL-NAME/load-config
```

The reply has:

| Field | What it is |
| --- | --- |
| `config` | The settings below. |
| `custom` | `false` while the model still uses **Settings → Default load settings**. |
| `max_context_length`, `state` | The model's longest context, and whether it is loaded. |
| `loaded_config`, `loaded_context_length` | Only while it is loaded: what it runs with. |
| `gpus` (0.3.7+) | Index, name, used and total MiB of each GPU. |
| `has_draft` (0.3.7+) | Whether the model has a draft head. |
| `estimate` (0.3.7+) | The same memory estimate as the load panel, including the per-GPU breakdown. |
| `default_draft` (0.3.9+) | What automatic uses: `name`, `kind`, `built_in`, or `null`. |
| `draft_choices` (0.3.9+) | The drafts that can be picked. Each has an `id` (`"builtin"` for the model's own MTP layers, otherwise the file's path relative to the models folder), `name`, `folder`, `kind` and `built_in`. |
| `moe_layers` (0.14.0+) | How many layers have experts that `cpuMoe` can move, or `null` for a model without experts or on Basalt. |
| `engine` (0.109.0+) | `basalt` for a model that runs on [Basalt](LLM-Suite-Basalt); missing for llama.cpp. |
| `adapter_choices` (0.18.0+) | The [LoRA adapters](LLM-Suite-Loading-Models#lora-adapters) that can be picked: `id`, `name`, size, base model, LoRA alpha and whether the base model's name matches. |

To change them, `POST` the fields you want; the rest stay as they are:

```
curl http://127.0.0.1:1234/v1/models/YOUR-MODEL-NAME/load-config -H "Content-Type: application/json" -d '{"config":{"contextLength":32768,"gpuLayers":"all","cacheTypeK":"q8_0","cacheTypeV":"q8_0"},"reload":true}'
```

| Field | Values |
| --- | --- |
| `contextLength` | 512 or more, or `null` for **Auto (fit)** |
| `gpuLayers` | `"auto"`, `"all"` or a number |
| `flashAttention` | `"auto"`, `"on"`, `"off"` |
| `cacheTypeK`, `cacheTypeV` | `f16`, `bf16`, `f32`, `q8_0`, `q5_1`, `q5_0`, `q4_1`, `q4_0`, `iq4_nl` |
| `parallel` | 1 to 64 |
| `cpuMoe` (0.14.0+) | `"off"`, `"all"` (every expert on the CPU), or a number N (the experts of the first N layers) |
| `moeCache` (0.69.0+) | `true` / `false`: the [automatic GPU cache](LLM-Suite-Loading-Models#automatic-gpu-cache-0690). Sending `cpuMoe` without it turns it off. |
| `moeCacheKeep` (0.88.0+) | `true` / `false`: with the automatic GPU cache, start it with the experts it held when the model was last unloaded. |
| `ngramSuffix` (0.69.0+) | `true` / `false`: [Faster repeated text](LLM-Suite-Loading-Models#faster-repeated-text-0690). For a [Basalt](#models-that-run-on-basalt) model (0.110.0+) it is Basalt's prompt lookup, on by default; a Basalt model without it refuses `true`. |
| `mmprojOnCpu` (0.10.0+) | `true` / `false`: **Keep vision projector on CPU** |
| `useDraft` | `true` / `false` |
| `thinking` | `"auto"`, `"on"`, `"off"` |
| `reasoningEffort` | `"default"`, `"minimal"`, `"low"`, `"medium"`, `"high"`, `"xhigh"`, `"max"` |
| `thinkingBudget` | 0 to 1,000,000 tokens, or `null` for no limit |
| `decensor` | `"off"`, `"auto"`, or `"file"`: the map file picked in the app. A client can't set its path. Needs a llama-server build with Decensor support. |
| `decensorStrength` | 0.1 to 2 |
| `splitMode` (0.3.7+) | `"auto"`, `"single"`, `"custom"`, or `"fill"` (0.83.0+): [fill one GPU first](LLM-Suite-Loading-Models#fill-one-gpu-first-0830) |
| `mainGpu` (0.3.7+) | GPU index used with `"single"`, and the GPU filled first with `"fill"` |
| `fillLimitGb` (0.83.0+) | the most VRAM in GB to use on that GPU with `"fill"`, 0.5 to 1024, or `null` for automatic |
| `tensorSplit` (0.3.7+) | proportions per GPU for `"custom"`, numbers and commas only, e.g. `"60,40"` |
| `draftTokens`, `draftMinTokens` (0.3.7+) | 1 to 64 and 0 to 64, or `null` for llama.cpp's default. `draftTokens` can also be `"auto"` (0.108.0+): 7 for a DFlash draft head, 2 for the others |
| `draftPMin` (0.3.7+) | 0 to 1, or `null` |
| `draftSampling` (0.3.7+) | `"auto"`, `"greedy"`, `"probabilistic"` |
| `draftGpu` (0.3.7+) | `"auto"`, `"gpu"`, `"cpu"` |
| `draftFile` (0.3.9+) | `null` for automatic, `"builtin"`, or the `id` of one of `draft_choices`. Anything else is refused, so a client can't point llama-server at an arbitrary file. |
| `draftCacheTypeK`, `draftCacheTypeV` (0.3.7+) | the KV cache types above |
| `sampling` (0.9.0+) | The model's [sampling defaults](LLM-Suite-Loading-Models#api-server-sampling), see the next table. Only the values you send change; `null` clears one. |
| `adapters` (0.18.0+) | A list of `{ "id", "scale" }`, with ids from `adapter_choices` and a strength from -4 to 4 (at most 16). `[]` removes them. Unknown or repeated ids are refused. |

For a [Basalt](LLM-Suite-Basalt) model only `contextLength`, `parallel`, `thinking`, `reasoningEffort`, `thinkingBudget`, `adapters` and the sampling (without DRY) can be changed here, plus `ngramSuffix` for a model with prompt lookup (0.110.0+) and `decensor` with `decensorStrength` for a model Basalt applies a control vector to (0.114.0+). Another field with a new value answers `400` and nothing is saved; sending it back unchanged is fine. Its GPU, KV cache format, drafter and image encoder are set in the app. `decensor` takes `"off"` and `"file"`, never `"auto"`: Basalt works no refusal map out itself, so the map file is chosen in the app.

The values of `sampling`:

| Value | Range |
| --- | --- |
| `temperature` | 0 to 5 |
| `topK` | 0 to 1000 |
| `topP`, `minP` | 0 to 1 |
| `repeatPenalty` | 0 to 5 |
| `presencePenalty` | -2 to 2 |
| `dryMultiplier`, `dryBase` | 0 to 5, 1 to 10 |
| `dryAllowedLength`, `dryPenaltyLastN` | 1 to 1000, -1 or more |
| `drySequenceBreakers` | a list of up to 64 strings of up to 64 characters |
| `xtcProbability`, `xtcThreshold` | 0 to 1 |
| `override` | `true` / `false` |

**Adapter strengths per request.** A chat-completions request may also carry llama.cpp's own `lora` field, `[{ "id": 0, "scale": 0.5 }]`, to set adapter strengths for that request only. Its ids are the adapters' positions in load order, starting at 0; adapters it leaves out run at strength 0.

**Good to know**

- If the model is loaded, it **restarts** with the new settings. Send `"reload": false` to only save them for next time. While it restarts, requests for it wait for the load as usual.
- `"dry_run": true` (0.3.7+) saves nothing and restarts nothing: the reply shows the changed settings with their memory estimate, so a form can show whether they fit while you edit.
- Bad values and any other fields are refused with `400`. File paths (chat template), tensor overrides and extra llama-server arguments can only be changed in the app, because the server may be reachable from your network.
- The API key setting applies here like everywhere else.

</details>

## Free VRAM (0.69.0)

Lets a script free the [GPU cache](LLM-Suite-Loading-Models#automatic-gpu-cache-0690) of loaded models before another job and take it back afterwards.

```
curl http://127.0.0.1:1234/v1/moe-cache -H "Content-Type: application/json" -d '{"action":"release"}'
curl http://127.0.0.1:1234/v1/moe-cache -H "Content-Type: application/json" -d '{"action":"restore"}'
```

<details>
<summary>More details</summary>

- Without `"model": "<id>"` it applies to every loaded model on this PC that has a cache. With none, the reply is `"ok": true` and an empty `models` list, so a script can always call it.
- **Check `ok`, not only the status.** The reply is `200` also when the memory could not be taken back because another program uses it; each model then has its own `ok` and `error`.
- `GET /v1/moe-cache` only reads: `state` (`active` or `released`), `configured_mib` and `reclaimed_mib` per model.
- A named model without a cache, on a rental or at OpenRouter gets `409`, an unknown one `404`. While a job such as a benchmark holds the models, the reply is `503`.
- The change happens between two steps of a running reply, so it can take a moment; the reply goes on.

</details>

## Settings per mode for other apps

Other apps can use a model's Coding and Reverse engineering settings.

<details>
<summary>More details</summary>

Since **0.35.0** other apps can use a model's [settings per mode](LLM-Suite-Loading-Models#settings-per-mode). Only **Coding** and **Reverse engineering** (`re`) are offered; the other modes' prompts stay in the app.

| Request | What it does |
| --- | --- |
| `GET /v1/models/{id}/modes` | Each mode's sampling, thinking and system prompt, and whether the loaded model runs with its load settings |
| `GET /v1/models/{id}/modes/{mode}/load-config` | The mode's load settings, in the same form as `load-config` |
| `POST` to the same address | Changes them (`{ "config": { ... } }`; `null` removes the mode's own). The model is only reloaded with `"reload": true` |
| `POST /v1/models/{id}/reload` with `{ "mode": "coding" }` | Loads the model again with the mode's settings |

A reload is refused (409, with the reason) while a chat, a benchmark, a batch run or another request uses the model, and for a model on a rental. Web pages can't use these requests.

Two request headers:

- `X-RulZ-Mode: coding` (or `re`), on `/v1/chat/completions` and `/props`: a model that is not loaded is loaded with that mode's settings. A loaded one is used as it is.
- `X-RulZ-Rental: deny`: the request is refused (409) instead of being answered by a model on a [rented computer](LLM-Suite-vast-ai) or at OpenRouter.

Every answer from a model names it in `X-RulZ-Model` and has `X-RulZ-Rental: 1` when it ran on a rental.

</details>

## OpenRouter models

**These cost money.** OpenRouter models you allow are listed too, but only used when a request names them exactly.

<details>
<summary>More details</summary>

A model ticked **Allow other apps** on the [OpenRouter page](LLM-Suite-OpenRouter) (0.36.0+) is listed as `openrouter/<name>` with `"cloud": {"provider": "openrouter", "free": false}`. It spends your money, so:

- It is used only when a request names exactly that id. **Answer any model name**, the default model and partial names never pick one.
- Naming one that is not available answers 403 with code `cloud_not_allowed`, and never another model.
- Only chat completions, token counting, `/tokenize`, `/apply-template` and `/props` work. Loading, unloading and load settings answer 409.
- Requests must be `application/json` and not come from a web page. When the server is reachable from other computers, its API key must be set.
- Answers have `X-RulZ-Cloud: 1`. Errors have a code: `cloud_limit` (402, the daily limit), `cloud_key`, `cloud_credits`, `cloud_rate`, `cloud_policy`, `cloud_request`, `cloud_error`.

</details>

## Command-line tool

Since 0.62.0 the app comes with `rulz-llm`, which drives the running app from a terminal, a script or a scheduled task.

- It needs **Node.js 20 or newer**.
- It talks only to the API server, so turn the server on on the Developer page first.
- The installer puts `rulz-llm.cmd` in the app's `resources\cli` folder; add that folder to your PATH.

| Command | What it does |
| --- | --- |
| `rulz-llm list` | The models the server offers, and which are loaded. |
| `rulz-llm status` | Whether the server answers, and which models are loaded. |
| `rulz-llm load <model> [--mode chat\|coding\|re]` | Loads a model (with a mode's load settings) and waits until it is ready. |
| `rulz-llm load <model> --ctx N --gpu-layers N` | Saves these load settings for the model, then loads it with them. |
| `rulz-llm unload <model>` or `--all` | Unloads one model, or every model loaded on this PC (rentals and OpenRouter models are skipped). |
| `rulz-llm chat <model>` | Piped text gets one streamed reply; without a pipe it is an interactive chat (`/clear`, `/exit`). `--show-thinking` shows the model's thinking. |

<details>
<summary>Port, API key, JSON output and exit codes</summary>

- **Port and API key** come from the app's settings. `--port`, `--host` and `--api-key` (or the `RULZ_LLM_API_KEY` environment variable, which is safer than the flag) override them. The saved key is only sent to this PC.
- **`--json`** gives machine-readable output (every command except `chat`).
- **`--ctx` and `--gpu-layers`** can't be combined with `--mode coding` or `--mode re`. `--gpu-layers` is refused for a Basalt model.
- **Windows PowerShell 5.1**: piped text that is not plain English needs UTF-8 output encoding (`$OutputEncoding = [Console]::OutputEncoding = [Text.Encoding]::UTF8`).

| Exit code | Meaning |
| --- | --- |
| 0 | Done |
| 1 | A mistake in the command, or the app's settings could not be read |
| 2 | The app's server could not be reached, or (0.95.11) the other computer did not answer |
| 3 | The server refused or failed |

</details>

## Using Claude Code with your local models

Claude Code can send its requests to LLM Suite instead of Anthropic. How to set it up depends on which Claude Code you use.

<details>
<summary>More details</summary>

- **Command line (`claude` in a terminal) or the VS Code extension:** follow the steps under "Command line and VS Code".
- **The Claude desktop app's Code tab:** use its own setting, below. It ignores `ANTHROPIC_BASE_URL` in settings files and in Windows environment variables, so the folder and `.bat` methods don't affect it.

**Claude desktop app**

1. Choose **Help → Troubleshooting → Enable Developer Mode**.
2. Then open **Developer → Configure Third-Party Inference** and enter `http://127.0.0.1:1234`.

This switches the **whole app**, not one folder, so turn it off again in the same place to go back to Claude. While it's on, cloud sessions and Remote Control aren't available. See Claude Code's [gateway docs](https://code.claude.com/docs/en/llm-gateway-connect.md).

**Command line and VS Code**

1. In LLM Suite, load the model you want, or pick a **Default model** on the Developer page, and start the server. Turning on **Start the server when the app starts** saves remembering.
2. Choose a model that is good at using tools (a coding or agent model), and load it with a large context. 64k tokens or more is a sensible floor, because Claude Code's instructions and tools alone are tens of thousands of tokens.
3. Tell Claude Code where the server is. To keep your normal Claude models too, do this only where you want local models, using one of these:
   - **A separate command.** Save this as `claude-local.bat` and run `claude-local` instead of `claude`. The settings last only for that window.
     ```bat
     @echo off
     set ANTHROPIC_BASE_URL=http://127.0.0.1:1234
     set ANTHROPIC_AUTH_TOKEN=your-api-key-or-anything
     claude %*
     ```
   - **A local-only project folder.** Put this in that folder's `.claude\settings.local.json`. Sessions opened in that folder use LLM Suite, and every other folder uses Claude.
     ```json
     { "env": { "ANTHROPIC_BASE_URL": "http://127.0.0.1:1234", "ANTHROPIC_AUTH_TOKEN": "your-api-key-or-anything" } }
     ```
   In VS Code, put the two variables in the `claudeCode.environmentVariables` setting instead. Put the same `env` block in `C:\Users\<you>\.claude\settings.json` only if you want **every** Claude Code session to use your local models.

**Good to know**

- Inside Claude Code, `/status` shows which address it is using.
- To switch to a different local model, load it in LLM Suite; Claude Code uses whatever is there.
- Claude Code sends all its requests to one address, so you can't send only the Haiku jobs to LLM Suite and the rest to Anthropic. You can give the Haiku jobs their own small local model with a [model rule](#model-rules).
- Expect a local model to be slower and less capable than Claude at long, multi-step work.
- Claude Code sends its own temperature with every request. To use the model's recommended settings instead, set its [sampling defaults](LLM-Suite-Loading-Models#api-server-sampling) and turn on **Override what programs send**.

**What the server does for Claude Code**

- **System messages (0.9.1+).** Claude Code also sends part of its instructions as a system message partway through the conversation, which some chat templates (Qwen 3.5's, for example) refuse with *System message must be at the beginning*. The server moves those messages into the request's system prompt on `/v1/messages`, so those models work too.
- **Request fixes (0.86.0+).** The server keeps Claude Code from making the model read everything again for each new conversation, leaves room for the answer after thinking, and sends an effort level the model does not have as the nearest one it has. See [Fixes to requests](#fixes-to-requests-0860).

</details>

## Access and security

By default only this computer can connect. You can open it to your network and require an API key.

**If you choose Local network, set an API key.** Anyone who can reach the port could otherwise use your GPU and your models.

With CORS on (the default) and no API key, a web page open in your browser could also chat with your models through the server. Set a key, or turn CORS off if no browser app needs it.

<details>
<summary>More details</summary>

| Setting | Meaning |
| --- | --- |
| **Reachable from** | **This computer only** (default) binds to `127.0.0.1`. **Local network** binds to all interfaces so other devices can connect. Windows Firewall may ask to allow it. |
| **API key** | Empty means no authentication. If set, requests must send it as `Authorization: Bearer <key>` or `x-api-key: <key>`, or they get `401`. **Generate** makes a random one, and asks first when there is a key already: programs with the old key stop working. |
| **Allow browser apps (CORS)** | Lets web pages on any origin call the API. On by default. |
| **Start the server when the app starts** | Off by default. |

Changing the port (**Apply port**) or **Reachable from** while the server runs restarts it, so the change applies at once.

</details>

## Request log

The right-hand panel (**Requests**) lists each request with its time, status, endpoint, model, generated tokens, tokens per second and duration. Click one for details:

- **Before sending** (0.85.0): what the app changed in the request before the model got it, such as reading a [document](#documents-in-requests-0850) or one of the [fixes](#fixes-to-requests-0860).
- **Tokens** and **Draft** (0.93.0): the prompt tokens the model took from its cache and, when it drafted (a draft model or MTP), how many drafted tokens it accepted.
- **Server's id** (0.93.0): a NInfer model's own request id.

The log keeps the last 300 requests, lives in memory only, and is cleared when the app closes; the eraser button clears it now.
