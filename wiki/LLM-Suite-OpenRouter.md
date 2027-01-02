# OpenRouter

Use models that run at [OpenRouter](https://openrouter.ai) next to your own (0.36.0+). They work in Chat with MCP tools, Writing, Adventure, Reverse Engineering and batch practice, and from other apps if you allow it. Open the page with **Ctrl+0**.

Text, images and tool results of chats with these models go to OpenRouter and to the provider that answers. Models on this PC and on [vast.ai](LLM-Suite-vast-ai) rentals never send anything there.

> **Not yet tried with a real key.** It was tested with a stand-in for OpenRouter and with OpenRouter's public model list. Start with a small daily limit, set a credit limit on the key at OpenRouter too, and [open an issue](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/issues) if something goes wrong.

## Set it up

1. Create a key at [openrouter.ai/keys](https://openrouter.ai/keys) and set a credit limit on it.
2. Paste it under **Account** and press **Save**. The app checks it with OpenRouter first.
3. Under **Add models**, search OpenRouter's list and press **Add**. The list can be read without a key.
4. Press **Use**, or choose the model in the model picker (**Ctrl+L**) and press **Connect**. Nothing is loaded on this PC, and your loaded models stay loaded.

A cloud model is only used when you choose it. Closing your local model does not switch the window to one.

<details>
<summary>The key, the account card and the model list</summary>

**The key**

- It is kept encrypted for your Windows account. It is never read from an environment variable or another file, and only sent to openrouter.ai.
- **Forget saved** removes the key from this app and disconnects the OpenRouter models. It asks first.

**The Account card**

- Once a key is saved, it shows whether OpenRouter accepted it, the **Limit left on the key**, what was **Used today on the key** and the **Free requests left today**.
- **Check the key** reads them again.

**Your models**

- **Disconnect** ends the connection.
- **Remove** takes the model off your list (nothing is deleted at OpenRouter).

**Add models**

- The **Free**, **Images** and **Tools** buttons narrow the list. Prices are dollars per million tokens (input / output).
- **Refresh** reads OpenRouter's list again.
- A long list shows the first 100 matches; refine the search to see the rest.

</details>

## Spending

A daily limit ($1.00 to start with): a request that could pass it is refused. The page shows what you've spent today and on earlier days.

<details>
<summary>More details</summary>

| Setting | What it does |
| --- | --- |
| **Daily limit** | $1.00 to start with. Change it (at least $0.01) or switch it off. The day is this PC's calendar day. |
| **Spent today** | What OpenRouter charged, in total and by model, with the last days below. The top bar shows today's total. |
| **Reserved** | The most that requests still running could cost. |

**How the limit works**

1. Before each request the app books the most it could cost (its text, the longest allowed reply, and the dearest price the model lists) and refuses it when that would pass the limit.
2. Afterwards the booking is replaced by what OpenRouter charged.
3. If that is not known, because a reply was cut off, the app asks OpenRouter; with no answer it counts the whole booking.

**Good to know**

- The size of the text is an estimate, so one request can end slightly above the limit.
- A request that may already have been billed is never sent again by itself.
- If the spending record cannot be read or written, requests are refused instead of going out uncounted.
  - A record or saved key that another program held locked is read again the next time it is needed (0.115.0).
  - A damaged record is left as it is, and requests stay refused until you fix or remove `cloud-spend.json` and restart the app. For a damaged key, paste the key again.
- A few very dear models cannot answer within $1 at all. Lower the model's reply limit, or raise the daily limit.

</details>

## Per model

Each OpenRouter model's context and reply limits, and whether other apps (the API server, RulZ Coding Agent, the phone apps) may use it and spend money on it.

<details>
<summary>More details</summary>

| Setting | Default | What it does |
| --- | --- | --- |
| **Context limit** | 32,768 tokens | What the app believes the context is. Chat and Writing fill the context they are given, so a bigger one makes every message dearer. |
| **Reply limit** | 8,192 tokens | The most one reply may write, thinking included. |
| **Allow other apps** | Off | The [API server](LLM-Suite-Local-API-Server#openrouter-models), [RulZ Coding Agent](Coding-Agent) and the phone apps may use the model and spend money on it. |

- Sampling settings a model does not take are greyed out. Load settings, adapters, memory estimates and benchmarks do not apply.
- Router models, batch variants and models that answer with images or sound are not in the list, because their cost cannot be limited beforehand.

</details>

## Sampling settings

Temperature and the rest work as for local models; what a model doesn't support is greyed out.

<details>
<summary>More details</summary>

Temperature, top P and the rest can be set where they are set for local models. What the model does not take is greyed out with **Not supported by this model**; some models take no temperature at all.

| Where | What it changes |
| --- | --- |
| Model picker (**Ctrl+L**), **Settings for** and **Own sampling** (0.36.1+) | The model's sampling in one mode. Saved with **Connect** or **Use this model**. Chats that already have messages keep their own. |
| **My Models**, the model's details | The same, and the system prompt per mode. |
| The right-hand panel in Chat | The open chat. |
| The project panel in Writing, and an adventure's settings | That project, or the adventure's temperature. |

- DRY, XTC, Avoid words and adapters never apply to OpenRouter models.
- The app sends its own values where the model takes them, not the provider's defaults. Set repeat penalty to 1 and top K and min P to 0 to leave those three out.

</details>

## Privacy

Requests only go to providers that say they do not keep or train on prompts. **Allow providers that may keep or train on prompts** lifts that; some free models need it.

## Practice and Reverse Engineering

- A run on an OpenRouter model uses OpenRouter only, with 1 to 4 tasks at once (1 to start with).
- Tools are limited as on a rental: static analysis in the task's own folder, with a private REA per task (a stdio REA server is needed).
- When the limit, the key, the credits or a rate limit refuses a request, the run ends with that reason. The tasks not done can be run later with the play button.
- Recorded sessions carry the model's id (`openrouter/...`). Practice results of an OpenRouter model and of a local model with a similar name are counted apart.

## Adventure

**Loaded model** in an adventure's settings never means an OpenRouter model. Choose one there to use it.
