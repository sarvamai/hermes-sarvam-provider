# Sarvam AI provider for Hermes Agent

Use [Sarvam AI](https://www.sarvam.ai) models in [Hermes Agent](https://github.com/NousResearch/hermes-agent).

Sarvam's Chat Completions API (`https://api.sarvam.ai/v2`) is OpenAI-compatible and serves Sarvam-105B, Sarvam's flagship model for reasoning, coding and agentic work in English and Indian languages, alongside open models hosted in India: DeepSeek V4.1 Flash, GLM 5.3, GLM 5.3 Flash, Gemma 4 and Qwen 3.8 27B. All of them call tools.

## Install

```bash
hermes plugins install "https://github.com/sarvamai/hermes-sarvam-provider.git#model-providers/sarvam"
```

Install it by its Git URL as above. The catalog name `sarvam-provider` currently installs a community plugin that Sarvam AI doesn't maintain.

## Set up

1. Create an API key at [indus.sarvam.ai/key-management](https://indus.sarvam.ai/key-management).
2. Set it with `hermes config set SARVAM_API_KEY <your key>`, or enter it when `hermes model` asks.
3. Pick **Sarvam AI** in `hermes model`, or run `hermes --provider sarvam -m sarvam-105b`.

## Models

| Model | Context | Images | Reasoning levels |
|---|---|---|---|
| `sarvam-105b` (default) | 128K | No | `low` · `medium` · `high`, can be turned off |
| `deepseekv4.1-flash-1017` | 1M | Yes | `low` · `high` · `max`, can be turned off |
| `deepseekv4.1-flash-1214` | 1M | Yes | `low` · `high` · `max`, can be turned off |
| `glm5.3` | 1M | No | `low` · `high` · `max`, always on, defaults to `high` |
| `glm5.3-flash` | 1M | Yes | `low` · `high` · `max`, always on, defaults to `high` |
| `gemma4` | 256K | Yes | `low` · `high` · `max`, off by default |
| `qwen38-27b` | 256K | Yes | on or off |

The picker lists the chat models your key can use from `GET /v2/models`, so new Sarvam models show up without a plugin update. Models Hermes can't run are left out: embedding and decision models, models under Hermes's 64K context minimum (`sarvam-105b-conversations`, a voice-agent model), and Provisioned Throughput models, which need access for your organisation. Any model id can still be typed in. `SARVAM_BASE_URL` overrides the API address.

**Reasoning.** Hermes' `/reasoning` levels are sent as Sarvam's `reasoning_effort`, mapped to a level each model accepts: GLM 5.3 answers 400 to `medium` and `none`, so `medium` becomes `high`, and unset sends `high` so `glm5.3`'s `max` server default does not run out of the output cap. Turning reasoning off on a model that can't (GLM 5.3) sends its lowest level, `low`. Other models keep their own default when no level is set. The levels come from the live model list when it's available.

**Output length.** On V2, a request without `max_tokens` may generate up to the context limit, so the plugin sends each model's default output limit from Sarvam's model list (16K for `sarvam-105b`, 32K for DeepSeek and GLM, 8K for Gemma 4). A model that lists no default, such as `qwen38-27b`, gets a quarter of its context window, at most 32K. Reasoning tokens count toward this limit, so with a high reasoning level a very long answer or tool call can stop early with `finish_reason: length`; lower the reasoning level if that happens.

## What it does

The plugin registers one model provider (`sarvam`) and nothing else: no tools, hooks, middleware, commands or background work.

**Data flow:**
- Chat requests (prompts, conversation history, tool schemas and results, attached images) go to `https://api.sarvam.ai/v2`, or to `SARVAM_BASE_URL` if set, through Hermes's own client.
- The key is `SARVAM_API_KEY`, which Hermes reads, and usage is billed to your Sarvam account.
- Requests carry Hermes' attribution headers (`HTTP-Referer`, `X-Title: Hermes Agent`) and Hermes' `User-Agent` (`HermesAgent/<version>`).
- Conversation requests to Gemma 4 also carry a SHA-256 hash of your Hermes session ID (`x-session-affinity`), so turns in one conversation can reuse cached context.
- The plugin's only network call of its own is `GET /v2/models` with your key, through Hermes' redirect-safe opener, cached for ten minutes per key (one minute after a failure).
- Nothing is stored on disk, and there is no telemetry.

Docs: [docs.sarvam.ai](https://docs.sarvam.ai/api/token-factory/chat-completions)

## Development

Requires Hermes Agent 0.23.0 or newer. From a Hermes Agent checkout:

```bash
python -m pytest /path/to/hermes-sarvam-provider/tests
hermes plugins validate /path/to/hermes-sarvam-provider/model-providers/sarvam --install-deps
```

The tests copy the plugin into a throwaway `HERMES_HOME`, so your own Hermes setup is untouched.

## License

MIT
