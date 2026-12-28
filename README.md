# ai-api-unified 4.33.0

[![CI](https://github.com/davecthomas/ai-api-unified/actions/workflows/ci.yml/badge.svg)](https://github.com/davecthomas/ai-api-unified/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/ai-api-unified.svg)](https://pypi.org/project/ai-api-unified/)
[![Python](https://img.shields.io/pypi/pyversions/ai-api-unified.svg)](https://pypi.org/project/ai-api-unified/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

`ai-api-unified` is a unified Python library for AI completions, embeddings, image generation, video generation, and voice. Application code targets stable base interfaces and factory entry points while environment configuration selects the concrete providers at runtime.

Because every provider sits behind the same interface, the library can also
keep your application running when a provider cannot: configure a
[fallback chain](#model-fallback) and a request that fails because a model is
overloaded, rate limited, or out of quota is retried on the next model you
listed, on the same provider or a different one, with no change to the
calling code.

Every log event the library emits can also carry your own data, such as a
customer ID, user ID, or project ID. Set it once for a request or for a
single call. Each provider call, its cost, and any error then carry those
IDs, so you can filter logs and total spend by customer, user, or project.
See [Request-scoped context and tags](#request-scoped-context-and-tags).

**Production status.** This library is in production use, serving live traffic
across several systems. It is published on PyPI on a regular release cadence,
follows [semantic versioning](https://semver.org/), and every release is gated
on the full mocked regression suite. Breaking changes land only in a major
version, and each release is recorded in [CHANGELOG.md](CHANGELOG.md).

Author: Dave Thomas  
Install name: `ai-api-unified`  
Import path: `ai_api_unified`  
Python: `>=3.11,<3.15`  
License: MIT

The current package architecture is registry-backed and lazy-loaded:

- provider SDKs are optional extras, not base dependencies
- providers are resolved only when a factory selects them
- package `__init__` modules export stable interfaces only
- missing provider selectors are configuration errors, not implicit fallbacks

## Supported models

More than 100 models from 11 model makers (OpenAI, Anthropic, Google,
Amazon, DeepSeek, Alibaba Qwen, Z.ai, Voyage AI, ElevenLabs, Microsoft, and
TypeSafe)
behind one interface, plus any server that speaks the OpenAI API. Switching
models is a configuration change: set the capability's engine and model in
`models.json` (for example `completions.engine` and `completions.model`).

<!-- supported-models:start -->
| Capability | Provider | Engine (`<section>.engine`) | Models |
| --- | --- | --- | --- |
| Completions | OpenAI | `openai`, `openai-responses` | `gpt-6.3-astra`, `gpt-6.2-astra`, `gpt-6.2-sol`, `gpt-6.1-sol`, `gpt-6.1-terra`, `gpt-6-astra`, `gpt-6-sol`, `gpt-6-luna`, `gpt-5.6-sol`, `gpt-5.6-terra`, `gpt-5.6-luna` (default), `gpt-5.5`, `gpt-5.4`, `gpt-5.4-mini`, `gpt-5.4-nano` ⚠ until 2027-04-01, `gpt-5.2`, `gpt-4.1` ⚠ until 2027-01-14, `gpt-4.1-mini` ⚠ until 2027-01-14, `gpt-4o` ⚠ until 2027-01-14, `gpt-4o-mini` ⚠ until 2027-01-14 |
| Completions | Anthropic | `claude` | `claude-opus-5-6`, `claude-sonnet-5-6`, `claude-fable-5-2`, `claude-opus-5-5`, `claude-sonnet-5-5`, `claude-haiku-5-5`, `claude-fable-5-1`, `claude-fable-5`, `claude-opus-5` (default), `claude-sonnet-5`, `claude-opus-4-8`, `claude-opus-4-7`, `claude-opus-4-6`, `claude-sonnet-4-6`, `claude-haiku-4-5` |
| Completions | Google | `google-gemini` | `gemini-4-carbon`, `gemini-4-neon`, `gemini-4-hydrogen`, `gemini-4-argon` ⚠ until 2026-12-15, `gemini-3.8-flash` (default), `gemini-3.7-flash` ⚠, `gemini-3.6-flash`, `gemini-3.5-flash` ⚠, `gemini-3.5-flash-lite`, `gemini-3.1-flash-lite` ⚠ until 2027-05-07, `gemini-3.1-pro-preview`, `gemini-2.5-pro` ⚠ until 2026-12-01, `gemini-2.5-flash` ⚠ until 2026-12-01, `gemini-2.5-flash-lite` |
| Completions | Amazon Bedrock: Amazon Nova | `bedrock`, `nova` | `us.amazon.nova-2-lite-v1:0`, `amazon.nova-micro-v1:0`, `amazon.nova-lite-v1:0` (default), `amazon.nova-pro-v1:0` |
| Completions | Amazon Bedrock: Amazon Ergo | `bedrock` | `us.amazon.ergo-1.0`, `global.amazon.ergo-1.0` |
| Completions | Amazon Bedrock: Anthropic Claude | `bedrock`, `anthropic` | `us.anthropic.claude-fable-5-2`, `us.anthropic.claude-fable-5-1`, `us.anthropic.claude-opus-5-6`, `us.anthropic.claude-sonnet-5-6`, `us.anthropic.claude-opus-5-5`, `us.anthropic.claude-sonnet-5-5`, `us.anthropic.claude-haiku-5-5`, `us.anthropic.claude-opus-5`, `us.anthropic.claude-sonnet-5` |
| Completions | Amazon Bedrock: DeepSeek | `bedrock` | `deepseek.v3.2`, `us.deepseek.r1-v1:0` ⚠ until 2027-03-30 |
| Completions | Amazon Bedrock: Qwen (Alibaba) | `bedrock` | `qwen.qwen3-next-80b-a3b`, `qwen.qwen3-235b-a22b-2507-v1:0`, `qwen.qwen3-coder-next`, `qwen.qwen3-32b-v1:0` |
| Completions | Amazon Bedrock: GLM (Z.ai) | `bedrock` | `us.zai.glm-5.4`, `global.zai.glm-5.4`, `us.zai.glm-5.3`, `global.zai.glm-5.3`, `zai.glm-5`, `zai.glm-4.7` ⚠ until 2027-03-30, `zai.glm-4.7-flash` ⚠ until 2027-03-30 |
| Completions | Any OpenAI-compatible server (vLLM, Ollama, LiteLLM, ...) | `openai-compatible` | any model the server hosts (`completions.model`) |
| Completions | Azure OpenAI | `azure-openai` | any deployment on the resource (`completions.model` is the deployment name) |
| Embeddings | OpenAI | `openai` | `text-embedding-3-small` (default), `text-embedding-3-large`, `text-embedding-ada-002` |
| Embeddings | Google | `google-gemini` | `gemini-embedding-001` (default), `gemini-embedding-2` (multimodal) |
| Embeddings | Voyage AI | `voyage` | `voyage-4-large`, `voyage-4`, `voyage-4-lite`, `voyage-code-4`, `voyage-3.5`, `voyage-3.5-lite`, `voyage-3-lite`, `voyage-3` (default), `voyage-3-large`, `voyage-code-3`, `voyage-finance-2`, `voyage-law-2` |
| Embeddings | Amazon Bedrock: Titan | `titan` | `amazon.titan-embed-text-v2:0` (default), `amazon.titan-embed-text-v1` |
| Classification | OpenAI Decisions API | `openai-decisions` | `gpt-6-luna` (default) |
| Classification | Google Gemini Decisions API | `google-gemini-decisions` | `gemini-decision-1` (default) |
| Classification | TypeSafe Jev | `jev` | `jev-latest` (default), `jev-1.14.0`, `jev-1.13.0` |
| Classification | Any completions engine with structured output | `openai`, `openai-responses`, `openai-compatible`, `claude`, `google-gemini`, `bedrock`, `anthropic` | the engine's completions models above; on Bedrock, only Claude, Ergo, DeepSeek V3.2, Qwen, and GLM |
| Images | OpenAI | `openai` | `gpt-image-2.6-sunburst`, `gpt-image-2.6-flare`, `gpt-image-2.5-sunburst` (default), `gpt-image-2.5-flare`, `gpt-image-2` ⚠ until 2027-02-10 |
| Images | Google | `google-gemini` | `gemini-nano-banana-3`, `gemini-nano-banana-2.1` (default), `gemini-3.1-flash-image` ⚠, `gemini-3.1-flash-lite-image`, `gemini-3-pro-image`, `gemini-2.5-flash-image` ⚠ until 2027-03-15 |
| Images | Amazon Bedrock: Nova Canvas | `nova-canvas`, `bedrock`, `nova` | none: `amazon.nova-canvas-v1:0` retired 2026-09-30 |
| Video | Google | `google-gemini` | `gemini-omni-1.2-flash` (default); with Vertex AI only: `veo-3.1-generate-001`, `veo-3.1-fast-generate-001`, `veo-3.1-lite-generate-001` |
| Video | Amazon Bedrock: Nova Reel | `nova-reel`, `bedrock`, `nova` | none: `amazon.nova-reel-v1:1` retired 2026-09-30 |
| Video | OpenAI | `openai` | none: `sora-2` and `sora-2-pro` retired 2026-09-24 |
| Text to speech | OpenAI | `openai` | `gpt-realtime-2.1-mini` (default), `gpt-realtime-2.1`, `tts-1-hd` ⚠ until 2027-01-06, `tts-1` ⚠ until 2027-01-06, `gpt-4o-mini-tts` ⚠ until 2027-01-06 |
| Text to speech | Google | `google` | `gemini-3.8-flash-tts` (default), `gemini-3.8-flash-lite-tts`, `gemini-2.5-pro-tts` ⚠ until 2027-06-15, `gemini-2.5-flash-tts` ⚠ until 2027-06-15, `gemini-3.1-flash-tts-preview` ⚠ until 2026-12-18 |
| Text to speech | ElevenLabs | `elevenlabs` | `eleven_multilingual_v2` (default), `eleven_v3`, `eleven_flash_v2_5` |
| Text to speech | Microsoft Azure | `azure` | `neural`, `neural_hd`, `openai_neural`, `openai_hd` voice families |
| Speech to text | OpenAI | `openai` | `gpt-transcribe` |
| Speech to text | Google | `google` | `gemini-3.5-flash-lite` (default), `cloud-speech-to-text` |
| Speech to text | ElevenLabs | `elevenlabs` | `scribe_v2` (default), `scribe_v1` ⚠ |
| Speech to speech | Amazon Bedrock: Nova Sonic | `nova-sonic` | `amazon.nova-2-5-sonic` (default), `amazon.nova-2-sonic-v1:0` |
| Speech to speech | OpenAI | `openai-realtime` | `gpt-realtime-2.1` (default), `gpt-realtime-2.1-mini`, `gpt-realtime-1.5`, `gpt-realtime-2` ⚠ until 2027-06-01, `gpt-realtime` ⚠ until 2027-01-20 |
<!-- supported-models:end -->

(default) marks the model an engine uses when no model is configured. ⚠
marks a deprecated model that still works until the date shown. Bedrock
models run on AWS under your AWS account; AWS serves Qwen3 235B only in
us-east-2 and us-west-2. The list matches each provider's live model list as
of 2026-12-14 (Bedrock: the AWS model cards), and each model has a price
in the [cost registry](#model-pricing).

Some completions models can search the web, run code, or use other tools
of their provider; see
[Built-in tools](#built-in-tools-from-4150) for
which ones.

## Overview

Use this library when you want one consistent interface across multiple AI providers without binding application code to a single SDK. The library currently covers:

- text completions
- embeddings
- image generation
- video generation
- text-to-speech and selected speech-to-text flows

Across those capabilities the library gives you:

- one interface per capability, so swapping providers is a configuration change
- automatic [model fallback](#model-fallback) for completions, so an outage,
  rate limit, or exhausted quota on one model is served by the next
- cost tracking, prompt caching, PII redaction, and observability middleware
  that work the same way on every engine

The public entry points are the stable base interfaces and factories:

- `AIFactory.get_ai_completions_client()`
- `AIFactory.get_ai_embedding_client()`
- `AIFactory.get_ai_images_client()`
- `AIFactory.get_ai_video_client()`
- `AIFactory.get_ai_voice_client()` (or `AIVoiceFactory.create()`)

## Capabilities

| Capability  | Stable interface    | Engines                                                                                                                       | Required extra(s)                                    |
| ----------- | ------------------- | ----------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------- |
| Completions | `AIBaseCompletions` | `openai`, `openai-responses`, `openai-compatible`, `azure-openai`, `claude`, `google-gemini`, Bedrock-routed aliases such as `nova`, `anthropic`, `llama`, `mistral`, `cohere`, `ai21`, `rerank` | `openai`, `anthropic`, `google_gemini`, `bedrock`    |
| Embeddings  | `AIBaseEmbeddings`  | `openai`, `titan`, `google-gemini`, `voyage`                                                                                  | `openai`, `bedrock`, `google_gemini`, `voyage`       |
| Classification | `AIBaseClassifier` | `openai-decisions`, `google-gemini-decisions`, `jev`, and `openai`, `openai-responses`, `openai-compatible`, `claude`, `google-gemini`, `bedrock`, `anthropic` through structured output | `openai`, `anthropic`, `google_gemini`, `bedrock`, `typesafe` |
| Images      | `AIBaseImages`      | `openai`, `google-gemini`, `nova-canvas` and Bedrock image aliases                                                            | `openai`, `google_gemini`, `bedrock`                 |
| Videos      | `AIBaseVideos`      | `openai`, `google-gemini`, `nova-reel` and Bedrock video aliases                                                              | `openai`, `google_gemini`, `bedrock`                 |
| Voice TTS   | `AIVoiceBase`       | `openai`, `google`, `azure`, `elevenlabs`                                                                                     | `openai`, `google_gemini`, `azure_tts`, `elevenlabs` |
| Voice STT   | `AIVoiceBase`       | provider-specific support such as Google and ElevenLabs                                                                       | `google_gemini`, `elevenlabs`                        |
| Speech to speech | `AIBaseSpeechToSpeech` | `nova-sonic` (Amazon Nova Sonic on Bedrock), `openai-realtime` (OpenAI Realtime)                                  | `bedrock_speech` (Python 3.12+), `openai_speech`     |

Default model guidance in the checked-in OSS env files:

- Anthropic completions: `claude-opus-5`
- Google completions: `gemini-3.8-flash`
- Google embeddings: `gemini-embedding-001` (text-only) or `gemini-embedding-2` (multimodal)
- Google images: `gemini-nano-banana-2.1`
- Google videos: `gemini-omni-1.2-flash`
- Google voice: `gemini-3.8-flash-tts`

## Installation

### Python Requirements

This package requires Python `>=3.11,<3.15`.

#### Python 3.14 (from 4.20.0)

Every extra installs on Python 3.14 from prebuilt wheels, and CI runs the
mocked suite on 3.11 through 3.14. Dependency risks on 3.14:

- **Older pins.** On 3.14 the library needs numpy 2.3.2, Pillow 11.3.0,
  PyYAML 6.0.3, and spaCy 3.8.16 or later, so every install uses 3.14
  wheels. spaCy 3.8.14, 3.8.15, and 3.8.20 shipped none, and the library
  excludes 3.8.20. A project that pins one of them lower cannot install on
  3.14.
- **Audio (`voice`, `azure_tts`, `elevenlabs`).** pydub, which decodes
  audio, has had no release since 0.25.1 in March 2021, and it needs the
  `audioop` module that Python 3.13 removed. These extras install `audioop-lts` in its place. If pydub stops
  working on a later Python, these extras stop with it.
- **`adk`.** google-adk caps websockets below 16, the first release with
  compiled 3.14 support. websockets 15 installs as pure Python on 3.14: it
  works, without its C speedups.
- **PII redaction.** The spaCy language models install separately, as on
  other versions, and load on 3.14.
- **Free-threaded Python (3.14t).** CI does not test it. spaCy and thinc
  (PII redaction) and grpcio (Google speech in `google_gemini`) publish no
  free-threaded wheels.

### Install as a Dependency

Base package only:

```bash
poetry add ai-api-unified
```

Install with one or more provider extras:

```bash
poetry add 'ai-api-unified[google_gemini]'
poetry add 'ai-api-unified[openai]'
poetry add 'ai-api-unified[anthropic]'
poetry add 'ai-api-unified[bedrock,google_gemini]'
poetry add 'ai-api-unified[google_gemini,video_frames]'
poetry add 'ai-api-unified[openai,video_frames]'
poetry add 'ai-api-unified[google_gemini,voice]'   # Google voice/TTS/STT
poetry add 'ai-api-unified[openai,voice]'          # OpenAI voice
```

Audio dependencies (pydub and, on Python 3.13+, audioop-lts) ship in the
`voice` extra as of 2.16.0, so text-only installs such as
`ai-api-unified[anthropic]` carry no audio packages and importing the library
never triggers pydub's warnings. The `azure_tts` and `elevenlabs` extras
include the audio dependencies; Google and OpenAI voice pair their provider
extra with `voice`. Using a voice feature without the audio dependencies
raises `AiProviderDependencyUnavailableError` naming the extra to install.

The `google_gemini` extra states no protobuf range of its own as of 2.26.1.
Releases through 2.26.0 capped it below 5.0, which made the extra uninstallable
in any application already on protobuf 5 or later. protobuf is still required
here, but only transitively: `google-api-core`, `google-cloud-speech`,
`google-cloud-texttospeech` and `proto-plus` all depend on it, and they enforce
their own ranges. This library never imports protobuf, so any range it declared
could only conflict with theirs. Installs are verified against protobuf 4.25.8,
5.29.5, 6.33.6 and 7.36.1.

### Install in a Local Clone

Base install:

```bash
poetry install
```

Common local development installs:

```bash
poetry install --with dev
poetry install --extras "google_gemini"
poetry install --extras "openai"
poetry install --extras "google_gemini" --extras "video_frames" --with dev
poetry install --extras "openai" --extras "video_frames" --with dev
poetry install --all-extras --with dev
```

### Optional Extras

| Extra                            | Installs                                                               |
| -------------------------------- | ---------------------------------------------------------------------- |
| `openai`                         | OpenAI completions, embeddings, images, and voice                      |
| `anthropic`                      | Anthropic Claude completions via the native Anthropic API (`claude` engine) |
| `azure_openai`                   | Azure OpenAI completions (`azure-openai` engine): the OpenAI SDK and `azure-identity` for Entra ID |
| `google_gemini`                  | Google Gemini completions, embeddings, images, and Google voice        |
| `bedrock`                        | AWS Bedrock completions, Titan embeddings, Bedrock image providers, and Bedrock video providers |
| `voyage`                         | Voyage AI embeddings (the `voyage` embeddings engine; `VOYAGE_API_KEY`) |
| `bedrock_speech`                 | Nova Sonic speech-to-speech (`nova-sonic` engine): AWS's async Bedrock SDK, `aws-sdk-bedrock-runtime` over the CRT HTTP client. Python 3.12+ |
| `openai_speech`                  | OpenAI Realtime speech-to-speech (`openai-realtime` engine): the OpenAI SDK and `websockets` |
| `adk`                            | Google ADK model class (`ai_api_unified.adk.UnifiedLlm`): `google-adk` 2.10.0 or later; pair with the provider extras your agents use |
| `video_frames`                   | Optional frame extraction helpers backed by ImageIO + Pillow           |
| `azure_tts`                      | Azure Cognitive Services TTS (includes the `voice` audio deps)         |
| `elevenlabs`                     | ElevenLabs TTS and STT (includes the `voice` audio deps)               |
| `voice`                          | Shared audio processing (pydub; audioop-lts on Python 3.13+) for voice/TTS/STT; pair with a provider extra, e.g. `[google_gemini,voice]` or `[openai,voice]` |
| `middleware-pii-redaction`       | Presidio + spaCy + `usaddress`; install the required spaCy model separately |
| `middleware-pii-redaction-small` | Compatibility alias for PII redaction deps; pair with separate `en_core_web_sm` install |
| `middleware-pii-redaction-large` | Compatibility alias for PII redaction deps; pair with separate `en_core_web_lg` install |
| `similarity_score`               | NumPy-based similarity helpers                                         |
| `dev`                            | Optional dev dependencies from `[project.optional-dependencies]`       |

### Environment File and models.json

Two files: `.env` holds secrets only; `models.json` holds everything else
(model selections, provider settings, middleware). Copy
[`env_template`](env_template) to `.env` and fill in the keys for the
providers you use, and copy [`models_sample.json`](models_sample.json) to
`models.json` and keep the sections you need. The sample defaults to Google
with API-key auth (`providers.google.auth_method`):

```dotenv
GOOGLE_GEMINI_API_KEY=...
```

```json
{
  "completions": {"engine": "google-gemini", "model": "gemini-3.8-flash", "thinking": "medium"},
  "embeddings":  {"engine": "google-gemini", "model": "gemini-embedding-001"},
  "images":      {"engine": "google-gemini", "model": "gemini-nano-banana-2.1"},
  "videos":      {"engine": "google-gemini", "model": "gemini-omni-1.2-flash"},
  "voice":       {"engine": "google", "model": "gemini-3.8-flash-tts"}
}
```

Leave `embeddings.dimensions` at `0` unless you deliberately want a
provider-specific size. The library preserves provider defaults. A `.env`
from before `models.json` still works: each selection key it carries
overrides the file and logs a deprecation warning; `scripts/migrate2json.py`
moves them (see Configuration).

### Smoke Test

```bash
python -c "import ai_api_unified; print(ai_api_unified.__version__)"
```

## Quickstart

The examples below assume the Google API-key-first OSS defaults shown above. The same APIs work with OpenAI, Bedrock, Azure, or ElevenLabs by changing env selectors and installing the matching extras.

### Completions

```python
from ai_api_unified import AIFactory, AIBaseCompletions

client: AIBaseCompletions = AIFactory.get_ai_completions_client()
response: str = client.send_prompt("Say hello in one short sentence.")
print(response)
```

### Completions with the full result

`send_prompt_with_result` sends the same prompt and returns an
`AIPromptResult`: the text, plus which provider and model answered, the
router tier and how it was chosen, the thinking level, the tokens used, and
what the call cost. `send_prompt` is unchanged and still returns a string.

```python
result = client.send_prompt_with_result("Say hello in one short sentence.")
result.text                                # the response
result.provider, result.provider_engine    # "anthropic", "claude"
result.model_name                          # "claude-opus-5"
result.route_tier, result.route_method     # "hard", "classifier" (None off a router)
result.route_confidence                    # the classifier's confidence in that pick, if reported
result.thinking                            # requested and applied level
result.usage.input_tokens, result.usage.output_tokens
result.total_usd                           # Decimal, classifier and failed attempts included
result.cost                                # the full AIRequestCostReport for this call
result.request_id, result.config_id        # correlate with logs and cost events
```

Every field describes this call alone, even inside a caller's
`request_cost_scope()` or when several calls run at once on one client.
`asend_prompt_with_result` is the async twin.

Conversation turns and structured results carry the same fields:
`AITurnResult` and `AIStructuredOutputResult` from `send_conversation`,
`send_structured_output`, and their async twins have `provider`,
`provider_engine`, `model_name`, `route_tier`, `route_method`,
`route_confidence`, `model_pin`, `thinking`, `usage`, and `cost` (the call's `AIRequestCostReport`, so
`turn.cost.total_usd` is what the turn cost).

### Completions with automatic fallback

Add one list and the same client keeps serving when the primary model
cannot. The chain below runs Claude first, then OpenAI, then Gemini:

```json
"completions": {
  "engine": "claude",
  "model": "claude-opus-5",
  "fallbacks": ["openai:gpt-5.6-luna", "google-gemini:gemini-3.8-flash"]
}
```

```python
from ai_api_unified import AIFactory

client = AIFactory.get_ai_completions_client()   # an AiFallbackCompletions
response: str = client.send_prompt("Say hello in one short sentence.")
print(response, "served by", client.last_route.label)
```

Nothing else changes: `send_prompt`, `send_conversation`,
`send_structured_output`, streaming, and the async variants all work as
before. See [Model fallback](#model-fallback) for what triggers a failover,
what does not, and how to see which model answered.

### Async everywhere

Every call that reaches a provider has an async form. Where the SDK has an async client
(prompts, structured output, conversations, embeddings, classifiers), the
`a`-prefixed method uses it. Everywhere else the async twin runs the
blocking call on a worker thread in the caller's context, so request cost
scopes, observability tags, pins, and fallback behave exactly as in the
sync call:

| Sync | Async |
| --- | --- |
| `send_prompt_streaming` | `asend_prompt_streaming` (an async iterator) |
| `count_tokens`, `strict_schema_prompt`, `preview_route` | `acount_tokens`, `astrict_schema_prompt`, `apreview_route` |
| `submit_batch`, `get_batch`, `get_batch_results`, `cancel_batch`, `run_batch` | `asubmit_batch`, `aget_batch`, `aget_batch_results`, `acancel_batch`, `arun_batch` |
| `generate_embeddings_multimodal` | `agenerate_embeddings_multimodal` |
| `generate_images`, `generate_image_files` | `agenerate_images`, `agenerate_image_files` |
| `generate_video`, `submit_video_generation`, `get_video_generation_job`, `wait_for_video_generation`, `download_video_result` | `agenerate_video`, `asubmit_video_generation`, `aget_video_generation_job`, `await_for_video_generation`, `adownload_video_result` |
| `stream_audio_chunks`, `stream_dialogue_chunks` | `astream_audio_chunks`, `astream_dialogue_chunks` (async iterators) |
| `dialogue_to_voice`, `text_to_voice`, `stream_audio`, `speech_to_text`, `speech_to_text_from_file`, `text_to_voice_with_emotion_prompt` | the same names with an `a` prefix |

```python
async for chunk in client.asend_prompt_streaming("Tell me a short story."):
    print(chunk, end="", flush=True)
```

`asend_prompt_streaming` runs the whole stream on one worker thread and
hands chunks to the event loop as they arrive; breaking out of the loop
closes the stream after its current chunk.

### Streaming Completions

Every completions client exposes a `capabilities` descriptor with a
`supports_streaming` flag set per model. Models without streaming support raise
`AiProviderCapabilityUnsupportedError` from `send_prompt_streaming`. OpenAI,
Anthropic, Google Gemini, and Bedrock chat models all stream:

```python
from ai_api_unified import AIFactory

client = AIFactory.get_ai_completions_client()

if client.capabilities.supports_streaming:
    for chunk in client.send_prompt_streaming("Tell me a short story."):
        print(chunk, end="", flush=True)
```

With PII redaction set to `input_only`, the library redacts the prompt
before the stream opens. When redaction covers output, streaming raises
`AiProviderConfigurationError`, because the library cannot redact safely
across chunk boundaries; use `send_prompt` there.

### Token Counting

Providers whose capabilities include `supports_token_counting` can return a
provider-counted input token total without running inference. Bedrock supports
this via its `CountTokens` operation for Nova and Claude (not for the DeepSeek,
Qwen, and GLM models it hosts), and the native Anthropic API via its
`count_tokens` endpoint; other providers raise
`AiProviderCapabilityUnsupportedError`.

```python
client = AIFactory.get_ai_completions_client(completions_engine="claude")

if client.capabilities.supports_token_counting:
    print(client.count_tokens("How many tokens is this prompt?"))
```

### OpenAI Responses engine

OpenAI exposes two completions engines. The default `openai` engine uses Chat
Completions; the `openai-responses` engine (`completions.engine: "openai-responses"`)
uses the Responses API, OpenAI's successor to Chat Completions. Both implement
`send_prompt`, `strict_schema_prompt`, and
`send_prompt_streaming`. The Responses engine is text-only for now; use the
`openai` engine for image inputs.

### OpenAI-compatible servers

The `openai-compatible` engine drives any server that speaks the OpenAI Chat
Completions protocol (vLLM, Ollama, LiteLLM, hosted vendors with an
OpenAI-compatible endpoint) through the `openai` extra. It supports the same
surface as the `openai` engine: `send_prompt`, streaming,
`send_conversation` with tools, `send_structured_output`,
`strict_schema_prompt`, and the async variants.

```json
"completions": {"engine": "openai-compatible", "model": "Qwen/Qwen3-32B"},
"providers": {
  "openai_compatible": {
    "base_url": "http://localhost:8000/v1",
    "structured_output": "json_schema",
    "context_window": 131072
  }
}
```

```dotenv
OPENAI_COMPATIBLE_API_KEY=...   # optional for local servers
```

`base_url` is required and must be https:// unless it targets a loopback
host; `structured_output` (`json_schema` or `json_object`) and
`context_window` (a client-side context guard) are optional. Requests
send `max_tokens` rather than OpenAI's `max_completion_tokens`, which most
compatible servers do not accept. Set `structured_output`
to `json_object` for servers that guarantee valid JSON but do not enforce a
schema; the schema is then placed in the system prompt. The generic engine
has no pricing, reports no organization identity, and labels observability
events `openai-compatible`.

Vendor engines subclass `AiOpenAICompatibleCompletions` and set class
attributes (API key and base-URL settings, default endpoint, model
catalog, context windows, image and reasoning models, structured-output
mode, and the pricing-registry label) instead of reading them from the
environment.

### Azure OpenAI

The `azure-openai` engine calls an Azure OpenAI resource through Azure's v1
API, with the plain OpenAI client. Chat completions, tools, structured
output, streaming, and async all work. `completions.model` is the
deployment name.

```json
"completions": {"engine": "azure-openai", "model": "prod-gpt"},
"providers": {
  "azure_openai": {
    "endpoint": "https://my-resource.openai.azure.com",
    "deployments": {"prod-gpt": "gpt-6.1-sol"}
  }
}
```

| Setting | Meaning |
| --- | --- |
| `endpoint` (`AZURE_OPENAI_ENDPOINT`) | The resource URL. `/openai/v1/` is appended. https is required, except for a loopback host such as a local test proxy. |
| `AZURE_OPENAI_API_KEY` | The key, for key auth (the default). |
| `auth` (`AZURE_OPENAI_AUTH`) | `api_key`, or `entra_id` for `DefaultAzureCredential` (needs the `azure_openai` extra). The SDK asks for a fresh token before each request. |
| `token_scope` (`AZURE_OPENAI_TOKEN_SCOPE`) | The Entra ID scope; default `https://cognitiveservices.azure.com/.default`. |
| `deployments` | Deployment name to the OpenAI model it runs. Also accepted as `AZURE_OPENAI_DEPLOYMENTS=prod-gpt=gpt-6.1-sol,batch=gpt-6-luna`. |

- **Pricing.** A deployment is priced as its mapped model, at the
  `azure_openai` registry price when there is one and OpenAI's list price
  otherwise. Its lifecycle warnings follow that model. An unmapped
  deployment runs unpriced, and the engine logs a warning once.
- **Request shape.** Token limits go in `max_completion_tokens`, and no
  `reasoning_effort` is sent, because a deployment may not be a reasoning
  model.
- **Model check.** Azure cannot list a resource's deployments, so the
  configured-model check reports `unverifiable`. A missing endpoint or key
  is `unreachable`.
- **Per-call keys.** Pass `api_keys={"azure_openai": "<key>"}` with a
  `credential_id`. `providers.azure_openai.credential_ref` names where an
  application keeps the key. Entra ID stays process-wide.
- **Observability.** Cost events name the vendor `azure_openai`, and
  OpenTelemetry spans use the provider name `azure.ai.openai`.
- **Not supported yet:** the Responses API, embeddings, and images on
  Azure.

### Anthropic Claude engines

Claude models are reachable through two completions engines:

- `claude` — the native Anthropic API (api.anthropic.com) via the official
  `anthropic` SDK. Requires the `anthropic` extra and `ANTHROPIC_API_KEY`.
- `anthropic` — Claude on Amazon Bedrock via the Converse API. Requires the
  `bedrock` extra and AWS credentials.

The two engines expose the same core caller-facing API (`send_prompt`,
`strict_schema_prompt`, `send_prompt_streaming`, `count_tokens`) plus the
capability-gated conversation/structured-output surface (see the support
matrix above); switching between them is a configuration change. The `claude`
engine additionally implements the async variants and batch completions. Use
`claude` for the current model lineup on Anthropic's own endpoint; use
`anthropic` when your Claude access is provisioned through AWS.

```json
"completions": {"engine": "claude", "model": "claude-opus-5"}
```

```dotenv
ANTHROPIC_API_KEY=...
```

Models cataloged for the `claude` engine (alias model IDs):
`claude-opus-5-6`, `claude-sonnet-5-6`,
`claude-fable-5-2`, `claude-opus-5-5`, `claude-sonnet-5-5`,
`claude-haiku-5-5`, `claude-fable-5-1`, `claude-fable-5`, `claude-opus-5`
(default), `claude-sonnet-5`, `claude-opus-4-8`, `claude-opus-4-7`,
`claude-opus-4-6`, `claude-sonnet-4-6`, and `claude-haiku-4-5`. Capabilities per model include the context window (1M
tokens except `claude-haiku-4-5` at 200K), streaming, provider-side token
counting, image inputs, and registry pricing. Structured output uses the Messages API JSON-schema response format,
so `strict_schema_prompt` works on every cataloged model. On
`claude-fable-5`, `claude-fable-5-1`, `claude-fable-5-2`,
`claude-opus-5-5`, `claude-opus-5-6`, and `claude-sonnet-5-6`, whose thinking
is always on and counts against `max_tokens`, pass a `max_response_tokens`
well above the 2048 default so the budget covers thinking plus the JSON body.
`claude-fable-5-1`, `claude-fable-5-2`, `claude-opus-5-5`, `claude-opus-5-6`,
`claude-sonnet-5-5`, and `claude-sonnet-5-6` reject a forced tool choice, named or
`AI_TOOL_CHOICE_ANY`, so
`send_conversation(..., tool_choice=...)` raises `ValueError` on those models
before any request is sent; leave `tool_choice` unset and name the tool in
the prompt. Image attachments are capped at Anthropic's 5MB
per-image limit.

### Send prompt options

`send_prompt` accepts three optional parameters. Omitting them leaves prior
behavior unchanged.

```python
from ai_api_unified import AIFactory

client = AIFactory.get_ai_completions_client()
text = client.send_prompt(
    "Generate a workflow document from this instruction: ...",
    system_prompt="You write workflow documents.",
    max_response_tokens=9000,
    request_timeout_seconds=30.0,
)
```

All three parameters map to native provider fields on the `claude`,
`openai`, `openai-responses`, `openai-compatible`, and `google-gemini`
engines. Bedrock-routed
engines map `system_prompt` and `max_response_tokens`. boto3 has no per-call
timeout, so a `request_timeout_seconds` call runs on a runtime client built
with that botocore `read_timeout`, kept for reuse (up to eight distinct
timeouts). An engine built with a caller-supplied `bedrock_client` cannot be
rebuilt that way and raises `AiProviderCapabilityUnsupportedError` for the
parameter. See the support matrix below.

#### Feature support by engine

| Feature | `claude` | `openai` | `openai-responses` | `openai-compatible` | `google-gemini` | Bedrock-routed |
|---|---|---|---|---|---|---|
| `send_prompt` extended params | yes | yes | yes | yes | yes | yes (timeout through a per-timeout client) |
| `send_structured_output` | yes | yes | yes | yes (`json_schema` or `json_object` mode) | yes | per-model: Claude 4.5 and Opus 4.6, DeepSeek V3.2, Qwen3, GLM |
| `send_conversation` tool loop | yes | yes | yes | yes | yes | Nova, Claude, DeepSeek V3.2, Qwen3, GLM (not DeepSeek R1) |
| Async variants (`asend_*`) | yes | yes | yes | yes | yes | yes (the boto3 call runs on a worker thread) |
| `retry_policy` / `AiProviderRequestError` | yes | yes | yes | yes | yes | yes (engine loop; SDK retries via `AWS_MAX_ATTEMPTS`) |

Unsupported combinations raise the typed `AiProviderCapabilityUnsupportedError`
and each engine's `client.capabilities` flags report support at runtime.

### Thinking levels

How much a model thinks before answering is one provider-neutral setting,
`AIThinkingLevel`, with six values: `off`, `minimal`, `low`, `medium`,
`high`, `max`. Configuration and application code use the level; each
engine applies it through its provider's own control, and no code or config
names a provider field. The default is `medium`.

```python
from ai_api_unified import AIFactory, AIThinkingLevel

client = AIFactory.get_ai_completions_client(thinking="high")   # or "thinking": "high" in models.json
client.thinking_level = AIThinkingLevel.LOW                      # change the default for later calls

text = client.send_prompt("...", other_params=params_with(thinking=AIThinkingLevel.MAX))
turn = client.send_conversation(system, messages, provider_options={"thinking_level": "off"})
result = client.send_structured_output(prompt, response_model=Summary,
                                       provider_options={"thinking_level": "low"})

turn.thinking.requested, turn.thinking.applied, turn.thinking.exact   # AIThinkingResolution
client.last_thinking                                                   # for send_prompt and friends
```

Precedence: the call (`other_params.thinking` on the text methods; the
reserved `thinking_level` key in `provider_options` on `send_conversation`
and `send_structured_output`, stripped before the options reach the
provider), then the client (`thinking_level`, set by the `thinking=`
factory argument), then `completions.thinking` in `models.json`, then
`medium`. The level has no `.env` key: it is a model selection, and those
live in the file. The factory applies one level to the primary,
its fallbacks, and every router tier, so a request that fails over keeps its
level.

`client.capabilities.thinking` lists the standard levels the model honors
exactly (`None` when the model has no thinking control). A requested level
outside that list resolves to the nearest one the model supports, and a tie
goes to the lower level, since lower thinking is cheaper and the caller
asked for no more. The library records both levels: on `result.thinking` and
`client.last_thinking` (`requested`, `applied`, `exact`, and a `reason`
such as `unsupported_level`, `no_thinking_control`, `forced_tool_choice`,
`assistant_prefill`, or `max_tokens_too_small`), on every completions
observability event (`thinking_requested`, `thinking_applied`,
`thinking_exact`), and in an `ai_thinking_event` log line when they differ.

How each engine applies a level:

| Engine | Models | `off` | `minimal` | `low` / `medium` / `high` / `max` |
|---|---|---|---|---|
| `claude`, Bedrock Claude | Fable 5 / 5.1 / 5.2, Opus 5.5 / 5.6, Sonnet 5.6 (always on) | nearest: `low` | nearest: `low` | `output_config.effort` |
| `claude`, Bedrock Claude | Opus 5, Haiku 5.5, Sonnet 5, Opus 4.6 to 4.8, Sonnet 4.6 | `thinking.type: disabled` | nearest: `off` | `thinking.type: adaptive` + `output_config.effort` |
| `claude`, Bedrock Claude | Sonnet 5.5 | `thinking.type: between_tools` | nearest: `off` | `thinking.type: adaptive` + `output_config.effort` |
| `claude`, Bedrock Claude | Haiku 4.5, Sonnet 4.5, Opus 4.5, Opus 4.1, Sonnet 4, Opus 4, 3.7 Sonnet | omit `thinking` | nearest: `off` | `thinking.budget_tokens` 1024 / 4096 / 16384 / 32768, capped at `max_tokens` less 1024 kept for the answer |
| `claude`, Bedrock Claude | Claude 3 Opus and Haiku, 3.5 Sonnet and Haiku | no control | no control | no control |
| `openai`, `openai-responses` | GPT-5.1 and later, GPT-6 | `reasoning_effort: none` (nearest: `low` on GPT-6 Astra, GPT-6.1 Sol, GPT-6.2, and GPT-6.3) | nearest | `low` / `medium` / `high` / `xhigh` |
| `openai`, `openai-responses` | GPT-5, GPT-5 mini, nano, pro, codex, and dated snapshots | nearest: `minimal` | `minimal` | `low` / `medium` / `high` / nearest: `high` |
| `openai`, `openai-responses` | o-series | nearest: `low` | nearest: `low` | `low` / `medium` / `high` / nearest: `high` |
| `openai` | GPT-4.1, GPT-4o, uncataloged | no control | no control | no control |
| `openai-compatible` | `thinking_control: reasoning_effort` | nearest: `low` | nearest: `low` | `reasoning_effort` `low` / `medium` / `high` / nearest: `high` |
| `openai-compatible` | `thinking_control: enable_thinking` (vLLM, SGLang) | `enable_thinking: false` | nearest: `off` | `enable_thinking: true`, recorded as `medium` |
| `openai-compatible` | `thinking_control` unset or `none` | no control | no control | no control |
| `google-gemini` | Gemini 4 Neon, Gemini 4 Hydrogen | nearest: `low` | nearest: `low` | `LOW` / `MEDIUM` / `HIGH` / `XHIGH` (nearest: `HIGH` when the installed `google-genai` has no `XHIGH`) |
| `google-gemini` | Other Gemini 4, Gemini 3.7 Flash, Gemini 3.8 Flash | nearest: `low` | nearest: `low` | `LOW` / `MEDIUM` / `HIGH` / nearest: `HIGH` |
| `google-gemini` | Earlier Gemini 3 Flash models | nearest: `minimal` | `thinking_level: MINIMAL` | `LOW` / `MEDIUM` / `HIGH` / nearest: `HIGH` |
| `google-gemini` | Gemini 3 Pro | nearest: `low` | nearest: `low` | `LOW` / nearest / `HIGH` / nearest: `HIGH` |
| `google-gemini` | Gemini 2.5 Flash, Flash Lite | `thinking_budget: 0` | nearest: `off` | `thinking_budget` 1024 / 8192 / 16384 / 24576 |
| `google-gemini` | Gemini 2.5 Pro | nearest: `low` | nearest: `low` | `thinking_budget` 1024 / 8192 / 16384 / 32768 |
| Bedrock | Nova 2 Lite, Nova 2 Pro | `reasoningConfig.type: disabled` | nearest: `off` | `maxReasoningEffort` `low` / `medium` / `high` / nearest: `high`; `high` drops temperature, topP, topK, and the output limit |
| Bedrock | Nova 1, DeepSeek, Qwen, GLM | no control | no control | no control |

On Bedrock the Claude and Nova 2 fields travel under
`additionalModelRequestFields`. AWS documents no thinking control for the
DeepSeek, Qwen, and GLM models it hosts, so those record no control.

Nova 2 accepts no output limit at `high`: the library leaves out
`max_response_tokens` and logs a warning if you set it. An answer can then run
to 128K tokens and take minutes. The library waits up to 60 minutes for it,
unless you set `request_timeout_seconds` or pass your own `bedrock_client`. Use
`medium` to keep a limit on length and cost.

An OpenAI-compatible server's thinking control cannot be discovered, so
`providers.openai_compatible.thinking_control` declares it:
`reasoning_effort` for servers that accept the OpenAI field,
`enable_thinking` for vLLM and SGLang chat templates (Qwen3 and similar,
sent as `extra_body.chat_template_kwargs`), or `none` (the default).

A provider's own thinking field in `provider_options` (`thinking` or
`output_config.effort` on Claude, `reasoning_effort` on OpenAI chat,
`reasoning` on Responses, `thinking_config` on Gemini, and the thinking
fields under `additionalModelRequestFields` on Bedrock) is still accepted
and decides that call: the layer adds no thinking field of its own, records
the call with `applied` empty and reason `provider_option`, and logs one
WARNING per client and field naming the neutral `thinking_level` option.
Use the neutral option instead; the record then shows the level applied.

The router's classifier, and any structured-output classifier that builds
its own client, classifies with thinking `off`, since a classification is
one short label: set `classifier.thinking` in `models.json`, or pass
`thinking=` to `AiStructuredOutputClassifier`, to change it. An always-on
model applies its nearest level, which is recorded. A classifier handed an
existing client keeps that client's level unless `thinking=` is passed.

A batch request takes an optional `thinking` level per item
(`AIBatchRequestItem.thinking`, default the client's level). Each item gets
the same mapping as a single call, and the submitted `AIBatchJob.thinking`
records each request's resolution by `custom_id`.

Three
request shapes turn thinking off on models that allow it, with the reason
recorded: a forced `tool_choice` (Claude rejects the pair), an assistant
prefill (Bedrock's `strict_schema_prompt` on pre-4.6 Claude), and a
`max_tokens` with no room for the 1024-token minimum budget after 1024
tokens are kept for the answer. Bedrock's `send_prompt` and streaming
defaults of 256 tokens rise to 4096 on budget-era Claude models when the
caller sets no cap, so the configured level is applied.

The tables follow each provider's documentation as of October 2026 and the
live test (`poetry run pytest -m nonmock tests/test_thinking_levels_nonmock.py -q`)
exercises the configured models. When a model rejects a value the table
lists, the provider returns its own 400; correct the table entry.

### Structured output extraction (send_structured_output)

`send_structured_output` is the single-shot extraction call: prose in, a parsed
JSON object out. It accepts either an `AIStructuredPrompt` subclass
(`response_model`) or a raw JSON Schema (`response_schema`) — for example a
hand-written schema with `anyOf` variants per node type. Engines declare
support via `capabilities.supports_structured_output`. Provider mappings:
`claude` uses the Messages API JSON-schema response format (and streams and
accumulates internally above its non-streaming budget); `openai` and
`openai-responses` use the `json_schema` response format in schema-guided
mode; `openai-compatible` uses `json_schema`, or `json_object` with the
schema in the system prompt; `google-gemini` uses `response_json_schema`;
Bedrock uses Converse `outputConfig` on Claude 4.5, Opus 4.6, and every
Claude 5 model, and on Ergo, DeepSeek V3.2, Qwen3, and GLM.

```python
result = client.send_structured_output(
    "Compile this prose into a workflow graph: ...",
    response_schema=GRAPH_SCHEMA,          # raw JSON Schema owned by the caller
    system_prompt="You are a workflow compiler.",
    max_response_tokens=32_000,            # up to the model context limit
    request_timeout_seconds=120.0,
)
if result.finish_reason == "complete":
    graph = result.data                     # parsed dict
elif result.finish_reason == "length":
    ...                                     # truncated: retry with a larger budget
elif result.finish_reason == "refusal":
    ...                                     # model declined: abort
print(result.usage.input_tokens, result.usage.output_tokens)
```

Every result carries a normalized `finish_reason`
(`complete | length | tool_use | refusal`, one enum across engines) and token
usage, so truncation and refusal are distinguishable in code. `data` is `None`
on `length` and `refusal`. Multi-turn correction is supported through
`messages`: replay a prior model output plus feedback as extra
`{role, content}` turns, and `prompt` may then be omitted.

```python
result = client.send_structured_output(
    "The kind 'bogus' is invalid; use 'task' or 'gate'.",
    response_schema=GRAPH_SCHEMA,
    messages=[
        {"role": "user", "content": original_prompt},
        {"role": "assistant", "content": previous_bad_output},
    ],
)
```

Budgets above the engine's non-streaming request limit are handled inside the
engine (the `claude` engine streams and accumulates); the caller sees one
blocking call either way. `provider_options` is a per-engine escape hatch
merged into the underlying request; the `claude` engine honors the reserved key
`retry_policy` and merges every other key verbatim into the Messages request.

Claude rejects some JSON Schema keywords, on its own API and on Bedrock. For
Claude, the library moves these into the field's `description`:

- number bounds and `multipleOf`
- `maxItems`, `uniqueItems`, `contains`, `prefixItems`, and any `minItems`
  above 1
- property counts and `propertyNames`
- `not` and `discriminator`
- string formats Claude does not list
- on Bedrock, `minLength` and `maxLength`

`oneOf` becomes `anyOf`. Claude reads the moved limits but can miss them. With
`response_model`, an answer that breaks one raises
`StructuredOutputValidationError`. With `response_schema`, check the answer
yourself.

AWS adds its own limits to [structured output on
Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/structured-output.html),
and rejects a request that breaks one:

- At most 12 optional fields, counting nested objects. A field with a default
  is optional, and so is the `prompt` field every `AIStructuredPrompt` has.
- At most 16 fields that allow more than one type, such as `str | None`.
- No schema that refers to itself.

Claude Opus 5.6 and Sonnet 5.6 have no limit on optional fields or on fields
with more than one type.

The first call with a new schema can take about 90 seconds while AWS prepares
it. AWS then keeps it for 24 hours. The library waits up to 150 seconds, unless
you set `request_timeout_seconds` or pass your own `bedrock_client`. AWS
advises at least 120 seconds for either.

### Tool-use conversations (send_conversation)

`send_conversation` sends one conversation turn and returns the model's turn;
the caller owns the tool loop. Engines declare support via
`capabilities.supports_tool_use`.

```python
from ai_api_unified import AI_TOOL_CHOICE_ANY, AITool

tools = [
    AITool(
        name="lookup_ticket",
        description="Fetch a ticket by id.",
        input_schema={
            "type": "object",
            "properties": {"ticket_id": {"type": "string"}},
            "required": ["ticket_id"],
        },
        strict=True,               # schema-exact tool inputs where supported
    )
]

messages = [{"role": "user", "content": "Summarize ticket VL-123."}]
for _ in range(MAX_ITERATIONS):
    turn = client.send_conversation(
        "You are a support agent.",
        messages,
        tools=tools,
        # tool_choice="lookup_ticket",   # force a named tool for this turn
        # tool_choice=AI_TOOL_CHOICE_ANY,   # or require one, without naming it
        max_response_tokens=4096,
        request_timeout_seconds=60.0,
    )
    if turn.finish_reason != "tool_use":
        break
    client.extend_messages_with_turn(messages, turn)   # engine-shaped replay
    for tool_call in turn.tool_calls:
        output = execute_tool(tool_call.name, tool_call.input)   # caller-side (e.g. MCP)
        messages.append(
            client.build_tool_result_message(
                tool_call_id=tool_call.id, result=output, is_error=False
            )
        )
```

Each `AITurnResult` carries `text`, `tool_calls` (`id`, `name`, `input`), the
normalized `finish_reason`, `usage` for that turn, and `raw_content` —
engine-specific content replayable as the next assistant turn. Because the
assistant-turn wire shape differs per engine, `extend_messages_with_turn`
appends it for you and `build_tool_result_message` produces the engine's
tool-result shape, so the loop above runs unchanged on `claude`, `openai`,
`openai-responses`, `openai-compatible`, `google-gemini`, and tool-capable
Bedrock models (Nova, Claude, DeepSeek V3.2, Qwen3, and GLM). On Gemini, tool calls carry no provider ids, so
`AIToolCall.id` is the function name.

For a tool the provider defines, such as web search, see
[Built-in tools](#built-in-tools-from-4150).

### Images, PDFs, and files in conversations (from 4.1.0)

A user message's `content` may be a list of text and media parts. Build a
media part with `media_part`:

```python
from ai_api_unified import media_part

messages = [{"role": "user", "content": [
    {"type": "text", "text": "Does this contract renew automatically?"},
    media_part(pdf_bytes, "application/pdf", filename="contract.pdf"),
    media_part(png_bytes, "image/png"),
]}]
turn = client.send_conversation(system_prompt, messages, tools=tools)
```

- **Accepted:** PNG, JPEG, GIF, and WebP images; PDF; and text files
  (`text/*`, JSON, XML), which are sent as text headed with the file name.
- **Every engine** translates the list into its own shape: `claude` and
  Bedrock as image and document blocks, `openai` (and OpenAI-compatible,
  Azure) as `image_url` and `file` parts, `openai-responses` as
  `input_image` and `input_file`, `google-gemini` as inline data. The same
  history runs on every engine, so a fallback chain can move it and a router
  can route it. `send_structured_output` and `send_conversation_streaming`
  take it too.
- **Limits:** media goes on user messages only. Each part and each message
  is capped at 20 MB. Providers are stricter per item, and each engine
  refuses an item over its own limit before sending it: `claude` 5 MB per
  image measured as base64 (about 3.75 MB of bytes), Bedrock 3.75 MB per
  image and 4.5 MB per document. `google-gemini` does not take GIF. A list
  of text parts alone stays as it is, since it is also Claude's and Chat
  Completions' own shape; a blank text part beside media is dropped.
- **Checks on the data** (from 4.2.0): image and PDF bytes must start as
  their type does, so data base64-encoded twice is refused with a clear
  error. `image/jpg` is read as `image/jpeg`, and line-wrapped base64 is
  accepted.
- **Text-only models** (from 4.2.0): a model whose capabilities say
  `accepts_conversation_images=False` (an OpenAI-compatible vendor model
  outside its image list, Bedrock's DeepSeek, Qwen, and GLM) refuses image
  parts, and a fallback chain skips it for a history carrying images.
- **Bedrock** names a PDF from its file name (letters, digits, spaces,
  hyphens, parentheses, and brackets), and adds a short text block when a
  message carries a document and no text, which Converse requires.
- **Guardrails** read attached text files like the caller's own text. They
  cannot read images or PDFs. A conversation with media is not cached.

### Streaming a conversation turn (send_conversation_streaming)

`send_conversation_streaming` takes `send_conversation`'s arguments and
yields events as the model writes: `event.text` and `event.thinking` pieces,
then one last event whose `event.turn` is the finished `AITurnResult`. Run
the tool loop from that turn as above. `asend_conversation_streaming` is the
async twin.

```python
for event in client.send_conversation_streaming("You are a support agent.", messages, tools=tools):
    if event.text:
        show(event.text)                 # the answer, as it arrives
    elif event.turn is not None:
        turn = event.turn                # tool calls, raw_content, usage, cost
```

Every engine streams the answer as the model writes it (from 4.16.0; earlier
versions did so only on `claude`). The finished turn equals the one
`send_conversation` returns. A tool call arrives whole, on that turn.

- A fallback chain or router moves to another model only before the first
  event. A failure after that reaches you.
- A stream that ends early raises `AiProviderRequestError`. So does a turn
  that stopped in the middle of a tool call, for example at
  `max_response_tokens`, because the tool would run on incomplete input.
- `request_timeout_seconds` limits the wait for each piece, not the whole
  answer.
- On Bedrock, streamed turns need the `bedrock:InvokeModelWithResponseStream`
  permission. `send_conversation` needs only `bedrock:InvokeModel`.
- If an OpenAI-compatible server refuses the `stream_options` field, pass
  `provider_options={"stream_options": None}`. The turn may then report no
  token counts.
- Streamed turns skip the response cache and the output guardrail checks, and
  refuse a model pin (`provider_options["model"]`).

`AITurnResult.thinking_text` holds the model's reasoning, on blocking and
streamed turns. Claude Opus 4.7 and later, Sonnet 5 and 5.5, Haiku 5.5,
Fable, Mythos, Gemini, and the OpenAI Responses API return it only when
asked: pass `provider_options={"include_thinking": True}`. Older Claude
models, Bedrock, and OpenAI-compatible servers return it whenever the model
reasons. A Responses reasoning summary needs a verified OpenAI organization.

### Google ADK agents (from 4.18.0)

Google ADK talks to a model through a model class. `UnifiedLlm` is one. Give
it to an agent, and every model call the agent makes goes through
ai-api-unified.

```python
from google.adk.agents import LlmAgent
from ai_api_unified.adk import UnifiedLlm

agent = LlmAgent(
    name="helper",
    model=UnifiedLlm(),
    instruction="You answer weather questions.",
    tools=[get_weather],
)
```

Install it with `pip install 'ai-api-unified[adk]'` and the provider extras
your models need. It needs google-adk 2.10.0 or later.

- `UnifiedLlm()` builds its client the way
  `AIFactory.get_ai_completions_client()` does: from models.json and `.env`,
  with the router and fallback chain. Pass `client=` to share one client
  across agents. Pass `factory_options=` (the factory's arguments, such as
  `config=`) to give one agent its own models.
- `UnifiedLlm` builds its client on a worker thread on the first call, so
  the event loop keeps serving other requests while provider SDKs load.
  Each instance builds its own client once. ADK keeps one model per agent,
  so an agent built at startup pays this on its first turn only.
- `model="ai-api-unified/claude:claude-sonnet-4-5"` pins every call to one
  model. A pinned agent answers in one piece when ADK asks for a stream.
- Importing `ai_api_unified.adk` registers the class with ADK, so an agent
  can also name it as a string: `LlmAgent(model="ai-api-unified")`, or the
  pinned form above.
- `provider_options={"retry_policy": "none"}` turns off the provider SDK's
  retries, for an agent whose runtime retries on its own.
- Tool calls, streaming (`RunConfig(streaming_mode=StreamingMode.SSE)`),
  temperature, the output token limit, the timeout, and output schemas all
  reach the model.
- `tool_config` limits the tools the model sees. Mode `NONE` sends no
  function tools, and `allowed_function_names` sends only the tools it names.
- `thinking_config` sets the library's thinking level. A `thinking_budget`
  becomes the lowest level whose Gemini 2.5 budget covers it (1024 tokens is
  low, 8192 medium, 16384 high, more is max), and 0 turns thinking off.
  `include_thoughts=False` turns off thinking text even when `UnifiedLlm`'s
  `provider_options` turn it on.
- Gemini's Google Search, URL context, code execution, and Maps tools become
  the library's built-in tools. Search passes on `time_range_filter` and
  `exclude_domains`, and Maps passes on `enable_widget`, under Gemini's
  names. `UnifiedLlm` refuses any other option. It also refuses an agent
  with an output schema and only built-in tools, because structured output
  takes no tools.
- The class keeps nothing between calls. ADK stores each turn's provider
  data in the session, on the turn's first text or tool-call part. A new
  `UnifiedLlm` on another server reads it from there and continues the
  conversation. Keep sessions in a store every server reads, such as ADK's
  database or SQLite session service.
- `UnifiedLlm` sends turns that another model class wrote as text, tool
  calls and results included. That covers sessions that began before an
  agent moved to `UnifiedLlm`.
- When every model the client may use has failed, the call raises
  `AiProviderRequestError`. Its `fallback_reason` says why.
- `UnifiedLlm` refuses a file given by URI (`file_data`). Attach its bytes as
  inline data.
- With PII redaction on, the library redacts the agent's instruction,
  messages, and tool results before each call. When redaction also covers
  output, `UnifiedLlm` answers in one response, since the library cannot
  redact a stream. See [PII Redaction](#pii-redaction).

### Built-in tools (from 4.15.0)

A built-in tool is a tool the provider defines, such as web search or a code
sandbox. You name it on the call and write no schema for it. The provider
runs most of them while the model writes, and the turn comes back finished.
Four of them run on your side: the model asks, and your code does the work.

| Kind | What the model can do | Runs on | `claude` | `openai-responses` | `google-gemini` | `bedrock` |
| --- | --- | --- | --- | --- | --- | --- |
| `web_search` | Search the web and cite the pages it used | Provider | Yes | Yes | Yes | Nova 2 |
| `web_fetch` | Read the page at a URL | Provider | Yes | | Yes | |
| `code_execution` | Write code and run it in a sandbox | Provider | Yes | Yes | Yes | Nova 2 |
| `file_search` | Search files you stored with the provider | Provider | | Yes | Yes | |
| `image_generation` | Make or edit an image | Provider | | Yes | | |
| `maps` | Look up places | Provider | | | Yes | |
| `mcp` | Call the tools of a remote MCP server | Provider | Yes | Yes | | |
| `tool_search` | Find your own tools that you marked `defer_loading` | Provider | Yes | Yes | | |
| `advisor` | Ask a stronger model for advice | Provider | Yes | | | |
| `shell` | Ask you to run a shell command | Your code | Yes | Yes | | Claude 4 and later |
| `text_editor` | Ask you to view or edit a file | Your code | Yes | | | Claude 4 and later |
| `apply_patch` | Ask you to create, change, or delete a file | Your code | | Yes | | |
| `memory` | Ask you to read or write its memory files | Your code | Yes | | | Claude 4 and later |

Pass `builtin_tools` on a conversation call:

```python
turn = client.send_conversation(
    "You answer briefly.",
    [{"role": "user", "content": "What is the newest release of requests on PyPI?"}],
    builtin_tools=["web_search"],
)
print(turn.text)
print(turn.builtin_tool_uses)       # {"web_search": 1}
for source in turn.sources:         # the pages the answer cites
    print(source.url, source.title)
```

`builtin_tools` is a separate argument from `tools`, which holds the tools
you define. `send_conversation`, `asend_conversation`,
`send_conversation_streaming`, and `asend_conversation_streaming` all take
it.

On a one-shot prompt, set it in the prompt parameters:

```python
from ai_api_unified import AICompletionsPromptParamsBase

result = client.send_prompt_with_result(
    "What is the newest release of requests on PyPI?",
    other_params=AICompletionsPromptParamsBase(builtin_tools=["web_search"]),
)
print(result.text, result.builtin_tool_uses, result.sources)
```

`send_prompt`, `asend_prompt`, `send_prompt_streaming`,
`send_prompt_with_result`, and `asend_prompt_with_result` read it from
`other_params`. A prompt has no turn for your code to answer, so it refuses a
tool that would ask your code to do something.

The library runs such a prompt as a one-turn conversation. The shared prompt
parameters apply: `system_prompt`, `thinking`, `prompt_cache`, and attached
media. A parameter only one engine's class has, such as Gemini's `top_p` or
OpenAI's `detail_hints`, raises `AiProviderCapabilityUnsupportedError` when
you set it. Use `send_conversation` for those calls, which takes
`temperature` and `provider_options`.

#### Options

An entry is a kind name, an `AIBuiltinToolKind`, an `AIBuiltinTool`, or a
dict with an `AIBuiltinTool`'s fields:

```python
from ai_api_unified import AIBuiltinTool

builtin_tools = [
    AIBuiltinTool(kind="web_search", max_uses=3, allowed_domains=["pypi.org"]),
    AIBuiltinTool(kind="file_search", options={"vector_store_ids": ["vs_123"]}),
    "code_execution",
]
```

| Field | Meaning |
| --- | --- |
| `max_uses` | The most times the tool may run on this call. At least 1. |
| `allowed_domains` | The tool uses only these domains. |
| `blocked_domains` | The tool never uses these domains. |
| `options` | Any other setting, by the name in the tool's spec. |

A domain is a host name with no scheme: `pypi.org`, never
`https://pypi.org`. A list holds up to 100 domains. Set `allowed_domains` or
`blocked_domains`, never both. An empty `allowed_domains`, or an empty
`allowed_tools` on `mcp`, raises `ValueError`, on a native tool too: leave the option out to allow
everything, or leave the tool out to allow nothing. On `claude`, `mcp` also
takes Anthropic's `default_config` and `configs` in place of `allowed_tools`,
never with it. List each kind once, except `mcp`, which takes one entry per
server.

#### What a model offers

Read the catalog from the client. It holds what the configured model has and
[your lists](#allow-and-deny-lists-for-built-in-tools) allow:

```python
for kind, spec in client.capabilities.builtin_tool_specs.items():
    print(kind, spec.runs_on.value, spec.description)
    for option in spec.options:
        print("  ", option.name, option.type, option.required, option.description)
```

`runs_on` is `provider` or `caller`. `with_own_tools` says whether the kind
can share a turn with your own `tools`. `beta` marks a tool the provider
calls a beta. `client.capabilities.builtin_tools` holds the kinds alone, as a
tuple of `AIBuiltinToolKind`. Build a tool picker from the specs, so a later
kind shows up without a code change.

Before it sends a request, the library raises
`AiProviderCapabilityUnsupportedError` for a kind the model lacks, a missing
required option, or a typed field the provider has no setting for. The
message names the problem and the kinds the model has. An entry that breaks a
rule under Options raises `ValueError`.

| Engine | Options by kind (required in bold) |
| --- | --- |
| `claude` | `web_search`, `web_fetch`: `max_uses`, domain lists. `mcp`: **`server_label`**, **`server_url`**, `authorization`, `allowed_tools`. `tool_search`: `variant` (`bm25`, `regex`). `advisor`: **`model`**, `max_uses`, `max_tokens`, `caching`. `text_editor`: `max_characters`. |
| `openai-responses` | `web_search`: `max_uses`, domain lists, `search_context_size`, `user_location`. `file_search`: **`vector_store_ids`**, `max_uses`, `max_num_results`, `filters`. `code_execution`: `container`. `mcp`: **`server_label`**, **`server_url`**, `authorization`, `allowed_tools`, `require_approval`. `image_generation`: `size`, `quality`, `output_format`, `background`. `shell`: `environment`. |
| `google-gemini` | `web_search`: `time_range_filter`. `maps`: `latitude`, `longitude`, `language_code`, `enable_widget`. `file_search`: **`file_search_store_names`**, `top_k`, `metadata_filter`. |
| `bedrock` | `text_editor`: `max_characters`. |

Per provider:

- **Claude.** Every model has these tools, on Anthropic's API. Web fetch reads
  only a URL that is already in the conversation: in a user message, a tool
  result, or an earlier search or fetch result. An organization admin can turn
  web search off in the Claude Console, and the API then rejects the request.
  To pick another version of a tool, set its `type`:
  `AIBuiltinTool(kind="web_search", options={"type": "web_search_20260318"})`.
  The advisor model must be at least as capable as the model
  that asks it, and the API rejects a weaker one. Once a conversation has used
  `tool_search`, keep offering it on later turns.
- **OpenAI.** The tools are on the Responses API, so use the
  `openai-responses` engine. Web search, file search, code execution, and MCP
  are on every model. `apply_patch` needs GPT-5.1 or later, `shell` and
  `image_generation` GPT-5.2, and `tool_search` GPT-5.4. OpenAI takes one
  limit for all built-in tools on a call, so the library sends the lowest
  `max_uses` as `max_tool_calls`. `provider_options` can lower
  that limit and never raise it. `shell` runs at OpenAI, and needs no answer
  from you, with `options={"environment": {"type": "container_auto"}}`.
  Code that raises an error still reports `ok` as true, with no output.
- **Gemini.** Built-in tools cannot share a turn with your own `tools`.
  `web_search`, `web_fetch`, and `code_execution` can share a call. `maps` and
  `file_search` each need a call of their own. A search source URL is a Google
  redirect link, and its title is the site's domain.
- **Amazon Nova.** The caller's IAM identity needs `bedrock:InvokeTool` on the
  system tool, for example
  `arn:aws:bedrock::<account>:system-tool/amazon.nova_grounding`. AWS runs
  the web search in US regions only, so it needs a US inference profile
  (`us.amazon.nova-2-lite-v1:0`). A source has a URL and no title. Nova can spend
  the whole token limit on reasoning and return no text. The library allows 4,096
  tokens on these calls by default, and a search can need more, so raise
  `max_response_tokens` if an answer comes back empty.
- **Claude on Bedrock.** AWS runs none of Claude's tools, so web search and the
  other tools that run at the provider need the `claude` engine. Offer a tool
  again on every later turn of a conversation that used it.

The `openai`, `azure-openai`, and `openai-compatible` engines have no built-in
tools, and neither does a `claude` or `openai-responses` client pointed at
another host.

#### Tools your code runs

`shell`, `text_editor`, `apply_patch`, and `memory` arrive in
`turn.tool_calls` like your own tools, with `builtin_tool` set to the kind.
Run the work, then answer with `build_tool_result_message`:

```python
messages = [{"role": "user", "content": "How many Python files are here?"}]
while True:
    turn = client.send_conversation("You are careful.", messages, builtin_tools=["shell"])
    client.extend_messages_with_turn(messages, turn)
    if not turn.tool_calls:
        break
    for call in turn.tool_calls:
        result = run_in_sandbox(call.input)     # your code: {"stdout": ..., "stderr": ..., "exit_code": ...}
        messages.append(client.build_tool_result_message(tool_call_id=call.id, result=result))
print(turn.text)
```

The input differs by provider. Claude's `shell` sends `command`, and
OpenAI's sends a `commands` list. The model decides what to run, so run it in
a sandbox.

#### Many tools: defer_loading

With hundreds of tools, their definitions fill the context. Mark them
`defer_loading` and offer `tool_search`. The model sees a tool's definition
only after it searches for it:

```python
tools = [AITool(name=..., description=..., input_schema=..., defer_loading=True), ...]
turn = client.send_conversation(system, messages, tools=tools, builtin_tools=["tool_search"])
```

#### A provider tool with no kind

`AIBuiltinTool.native_tool` offers any other tool by its provider name. The
keywords become the tool's fields, unchanged:

```python
AIBuiltinTool.native_tool("computer_20251124", name="computer",
                          display_width_px=1280, display_height_px=800,
                          betas=["computer-use-2025-11-24"])
```

`capabilities.supports_native_builtin_tools` says whether the engine takes
one. The provider checks the fields and which models take the tool: this
example runs on `claude-opus-4-8`, and `claude-haiku-5-5` rejects it.

#### What comes back

`AITurnResult` and `AIPromptResult` report what the provider ran:

- `builtin_tool_uses` maps a kind name to the number of times it ran, for
  example `{"web_search": 2}`. A kind you offered that the model did not use
  is absent. A use that failed, such as a search past `max_uses` or a page
  that could not be fetched, is not counted.
- `sources` lists the pages the answer cites as `AISource(url, title)`, each
  page once, in the order first cited. `title` can be `None`.
- `builtin_tool_calls` lists each use in order, failed ones included. An
  `AIBuiltinToolCall` has `kind`, `ok`, `input` (the query, the code),
  `output` (the text that came back), and `files`.

An `AIBuiltinToolFile` is an image or a file the tool made. It has `data` (the
bytes) and `mime_type`, or a `file_id` to download from the provider. A
generated image comes as bytes:

```python
turn = client.send_conversation(
    "You draw.", [{"role": "user", "content": "Draw a red circle."}],
    builtin_tools=["image_generation"],
)
image = turn.builtin_tool_calls[0].files[0]
Path("circle.png").write_bytes(image.data)
```

Plots that code shows on OpenAI and Gemini come as bytes too. A file that code
writes on OpenAI comes as a `file_id` and a `container_id`. On Claude it comes as
a `file_id`, and `client.client.files.download(file_id)` reads it.

The provider's tool blocks stay in `raw_content`, so
`extend_messages_with_turn` replays the turn on the next call. A streamed
conversation reports these fields on the last event's turn.

A streamed prompt reports them on the stream itself, once it has ended:

```python
stream = client.send_prompt_streaming(
    "What is the latest stable version of Python?",
    other_params=AICompletionsPromptParamsBase(builtin_tools=["web_search"]),
)
for piece in stream:
    print(piece, end="", flush=True)
for source in stream.sources:
    print(source.url, source.title)
```

`asend_prompt_streaming` returns a stream with the same fields. They stay empty
if you stop reading early.

#### Allow and deny lists for built-in tools

`completions.builtin_tools` in `models.json` decides which tools calls may
offer:

```json
"completions": {
  "builtin_tools": {
    "allow": ["web_search", "web_fetch", "claude:code_execution"],
    "deny": ["bedrock", "mcp"]
  }
}
```

It works like the [model lists](#allow-and-deny-lists). Deny wins over
allow. With no list, calls may offer every tool, and `"deny": ["*"]` allows
none.

| Entry | Matches |
| --- | --- |
| `claude:web_search` | One kind on one engine |
| `web_search` | That kind on every engine |
| `bedrock` or `bedrock:*` | Every tool on that engine |
| `openai-responses:code_*` | Kinds that match the pattern |
| `claude:computer_*` | Provider tools with no kind, by provider name |
| `claude:web_search_20260318` | One version of a tool, by provider name |

The engines are `claude`, `openai-responses` (or `openai`), `google-gemini`,
and `bedrock`, which covers every Bedrock model family. An unknown engine
fails when the file loads. A name that matches no kind logs a warning.

A denied tool is missing from `client.capabilities`. A call that offers one
raises `AiBuiltinToolDeniedError` before any request, with `engine`, `kind`,
and `reason`, and a fallback chain does not retry it on another model. A
client built with `config=` follows that document's lists. The
lists check a tool by its kind and by its provider name: denying
`web_search` also denies `native_tool("web_search_20260318")`, and denying
`claude:web_search_20260318` also denies `web_search` with that `type` option.

The [model lists](#allow-and-deny-lists) also cover a model that a tool runs. An
`advisor` whose `model` they deny raises `AiModelDeniedError`.

To require a tool on every route, add `builtin_tool:<kind>` to
[`completions.require.capabilities`](#startup-requirements).

#### Long tool runs on Claude

Anthropic can pause a long tool run and ask for the turn back. The library
sends it back, up to 5 times, and returns one turn with every block, the
summed usage, and the summed uses. Each resume is its own provider call,
with its own cost line item and observability event. They share a `turn_id`
and one cost report.

A turn that is still paused after 5 resumes has `finish_reason` `"paused"`
(`AIFinishReason.PAUSED`). To continue it, append the turn with
`extend_messages_with_turn` and call `send_conversation` again with no new
user message. The turn goes on in the sandbox it was using, with its files.
`turn.container_id` names that sandbox. A one-shot prompt in that state raises
`AiProviderTurnPausedError`, and a prompt the model declines raises
`AiProviderRefusalError`. Both are `RuntimeError`s. A streamed prompt raises
them after its last text piece.

#### Cost

Some providers charge for each use, on top of tokens. They bill what a tool
reads as input tokens.

| Provider | Tool | Fee |
| --- | --- | --- |
| Anthropic | Web search | $10 per 1,000 searches |
| Anthropic | Code execution, advisor | Not priced by the library |
| OpenAI | Web search | $10 per 1,000 searches |
| OpenAI | File search | $2.50 per 1,000 calls |
| OpenAI | Code execution, image generation | Not priced by the library |
| Google | Web search, Gemini 3 and later | $14 per 1,000 search queries |
| Google | Web search, Gemini 2.5 | $35 per 1,000 answers that searched |
| Google | Maps, Gemini 3 and later | $14 per 1,000 search queries |
| Google | Maps, Gemini 2.5 | $25 per 1,000 answers that used it |
| Amazon | Nova web search | $30 per 1,000 requests |
| Amazon | Nova code execution | Not priced by the library |

The other pairs cost tokens only. The library adds the fee to the call's
`usd_cost` and to the request's `total_usd`. The cost line item and the cost
event carry `builtin_tool_uses` and `builtin_tool_usd`, the fee on its own,
and the request's cost report sums both. The cost event has the tool fields
only when a tool ran.

A provider bills some tools by time or by output size, so no per-use price
exists. The line item and the cost event name those kinds in
`builtin_tool_unpriced`, the call counts in `unpriced_calls`, and `total_usd`
leaves their cost out.

OpenAI and Gemini report no billed count, so the library counts the uses in
the response. Treat their fee as an estimate: Google bills every search a
Gemini 3 model ran, and its response can list fewer. A provider's monthly free
allowance is not subtracted. Rates are as of 2026-12-13.

#### Caching, fallback, and routing

- **Response cache.** A call that offers a built-in tool is never stored or
  served from the cache: its answer depends on what the tool reads at that
  moment.
- **Fallback chain.** The chain's `capabilities` are its primary's. On a
  failure, the chain skips a candidate that could not serve the call as
  asked: the model lacks a kind, the lists deny it, or the provider has no
  setting for an option you set. A primary that cannot serve the call raises.
- **Router.** The router passes `builtin_tools` to the tier it picks, and
  that tier's model must have the kinds.

#### Structured output

`strict_schema_prompt` refuses built-in tools with
`AiProviderCapabilityUnsupportedError`, and `send_structured_output` has no
`builtin_tools` argument. Search with `send_prompt` or `send_conversation`
first, then pass the answer to the structured call.

#### Security

- **What a tool reads reaches the model unchecked.** Input guardrails check
  your prompt. They never see a web page, an MCP reply, or a stored file.
  Output guardrails check the final answer on blocking calls.
- **A page can carry instructions written for the model.** The risk is
  highest when the same turn offers tools that change something, because a
  page can steer the model into calling them. Keep those off a turn that
  reads the web, or limit the search with `allowed_domains`.
- **Prompts leave your system.** A search query goes to the provider's search
  service, and an MCP call goes to the server you name. Name servers you
  trust.
- **MCP tools run without asking.** To approve each call on OpenAI, set
  `require_approval` to `always`. The request arrives as a tool call that you
  answer with `{"approve": true}`.
- **Uses cost money.** Set `max_uses` where the provider accepts it.
- **Built-in tools run only through `builtin_tools`.** `provider_options`
  drops `tools`, `mcp_servers`, and `web_search_options`, so it cannot add a
  tool the lists deny.

### Temperature

`send_conversation`, `send_structured_output`, and
`send_conversation_streaming` (and their async twins) take
`temperature=` from 0 to 2. Each engine sends it through its own field;
Bedrock caps it at 1.0. OpenAI reasoning models and Claude on Bedrock (while
thinking, or 4.7 and later) take only their default, so those calls drop it
and warn once. The `claude` engine never sends it: anthropic SDK 2.x sends
an API version that rejects sampling parameters on every model. A temperature you set
yourself in `provider_options` wins. `result.temperature` records the
requested value, the value sent, and the reason they differ.

```python
turn = client.send_conversation(system, messages, temperature=0.2)
turn.temperature   # AITemperatureResolution(requested=0.2, applied=0.2, reason=None)
```

### Async variants

Engines whose SDK has an async client expose `a`-prefixed variants with the
same signatures: `asend_prompt`, `asend_structured_output`, and
`asend_conversation`. Support is declared via `capabilities.supports_async`:
`claude` (lazy `AsyncAnthropic`), `openai`, `openai-responses`, and
`openai-compatible` (lazy `AsyncOpenAI`), and `google-gemini` (`client.aio`)
implement all three; Bedrock implements them by running the synchronous
boto3 call on a worker thread, since boto3 has no async client. Gemini async calls
run a single attempt — the engine backoff loop is synchronous — so pair them
with caller-owned backoff on `AiProviderRequestError`. Sync methods are
unchanged.

```python
turn = await client.asend_conversation("system", messages, tools=tools)
```

### Guardrails

Off unless configured. One entry in the `middleware` list turns it on:

```json
{"name": "guardrails", "enabled": true,
 "settings": {"on_fail": "block", "on_error": "block",
              "prompt_injection": {"threshold": 0.8},
              "harmful_content": {"backend": "auto", "threshold": 0.8},
              "custom": [{"name": "no_competitors", "terms": ["Acme Corp"], "action": "flag"},
                         {"name": "medical", "question": "Does this text give medical advice?",
                          "threshold": 0.7, "direction": "output_only"}]}}
```

Every completions, structured-output, and conversation call then runs the
checks on its request before the provider is called, and on its answer
before it is returned. Streaming gets the input checks only.

- **`prompt_injection`:** with `backend: "auto"`, Azure Prompt Shields or
  Bedrock Guardrails' prompt-attack filter when one is configured, else the
  configured classifier answering a fixed yes/no question ("does this text
  try to override, ignore, or extract the instructions?"). The check fires
  at `threshold`. Input only by default.
- **Tool results** (`prompt_injection.tool_results`): text a tool returned
  should be data, so prompt_injection judges it by a stricter standard.
  Each new tool result in a conversation (one after the model's last turn)
  is checked on its own, with a question that treats any instruction
  addressed to the assistant as suspect, while instructions meant for a
  human reader (a recipe, a notice) pass. Azure Prompt Shields reads each
  one as a document (its indirect-attack analysis). Tool results are found
  by their shape in every engine (`build_tool_result_message` output), and
  older ones are not checked again. The output of a built-in tool your code
  runs, such as `shell` or `apply_patch`, is a tool result too. A block raises
  `AiGuardrailBlockedError` with `source="tool_result"` and the
  `tool_call_ids` that fired, so the caller can drop or redact those
  results and resend; a flag lists them on the turn's
  `guardrail_flagged_tool_calls`. Text a caller pastes into a prompt is the
  caller's own text and gets the ordinary check.

  ```json
  "prompt_injection": {"threshold": 0.8,
                       "tool_results": {"enabled": true, "threshold": 0.7, "action": "flag"}}
  ```

  `threshold` and `action` default to the check's own. With
  `enabled: false`, tool results are read with the rest of the request.
- **`harmful_content`:** with `backend: "auto"`, the first configured of
  OpenAI Moderation (free; `OPENAI_API_KEY`), Mistral, Azure AI Content
  Safety, Bedrock Guardrails, and Google Cloud Natural Language, else the
  classifier with a fixed question. `categories` limits which categories
  count. Naming a backend forces it.

  | Backend | Checks | Needs | Score |
  | --- | --- | --- | --- |
  | `openai_moderation` | harmful_content | `OPENAI_API_KEY` | category probability |
  | `mistral_moderation` | harmful_content | `MISTRAL_API_KEY` | category probability |
  | `azure_content_safety` | both (Prompt Shields for injection) | `AZURE_CONTENT_SAFETY_KEY`, and `backends.azure_content_safety.endpoint` or `AZURE_CONTENT_SAFETY_ENDPOINT` | severity 0/2/4/6 as /6; Prompt Shields 1 or 0 |
  | `bedrock_guardrails` | both (`PROMPT_ATTACK` for injection) | `backends.bedrock_guardrails.guardrail_id` (and `guardrail_version`), AWS credentials | confidence NONE/LOW/MEDIUM/HIGH as 0/⅓/⅔/1; a denied topic or word is 1 |
  | `google_moderation` | harmful_content | `GOOGLE_CLOUD_LANGUAGE_API_KEY` | category confidence |
  | `classifier` | both, and custom questions | a configured classifier | probability |

  With no `categories`, each backend counts its harm categories only:
  Mistral's health, financial, law, and pii labels and Google's topic
  labels (Health, Finance, Politics, Legal, and others) describe a
  subject, not harm, and are ignored unless named. Category names are
  lower snake case (`self_harm`, `death_harm_and_tragedy`). Provider
  settings live under `settings.backends`, with `timeout_seconds` for the
  REST calls.
- **`custom`:** local rules (`patterns`, regular expressions; `terms`,
  case-insensitive substrings) that make no provider call, or a yes/no
  `question` the classifier answers. Each has its own `action` and
  `direction`.
- **The classifier** is the one models.json configures (`classifier`, or
  the router's), unless `settings.classifier` names another engine or
  model. It does not need an OpenAI key: Claude Haiku or Gemini Flash
  serve as the judge.
- **Whose account pays** (from 3.44.0): on a client built with
  [per-call keys](#per-caller-keys-and-documents), the classifier and
  OpenAI Moderation run on the caller's key for their provider when the
  caller gave one, so the caller's account pays for the checks on the
  caller's calls. Otherwise they run on the process's keys. A classifier
  set with `set_guardrail_classifier` serves every call.
- **Cost:** while guardrails are on, a call and its checks are one
  request. The classifier calls a check makes are line items on the
  result's `cost` (role `classifier`, so they never count as the answer),
  are in `cost.total_usd` and `cost.classifier_usd`, and land in the same
  `ai_api_request_cost` event. A blocked call is still metered: its
  report (`client.last_request_cost`, status `error`) carries what the
  checks cost. Calls to the moderation services are not metered:
  OpenAI's is free, and the others bill per text record or unit, which
  the pricing registry has no rates for.
- **`on_fail`** sets what a firing check does unless the check says
  otherwise: `block` raises `AiGuardrailBlockedError`, which names the
  check, the direction, the backend, the score, and any categories, and
  which no fallback chain or router moves to another model; `flag` lets
  the call through and puts the check's name on the result's
  `guardrail_flags` (`client.last_guardrail_flags` for `send_prompt`),
  on the provider call's `guardrail_flags` tag for input flags, and in
  one log line. **`on_error`** sets what a check that cannot run does
  (a classifier outage): `block` refuses the call, `allow` lets it
  through with a warning.
- **Records** (`ai_guardrail_event`: `blocked`, `flagged`, `check_failed`)
  carry the check, direction, backend, score, operation, and caller.
  They never carry the text the check read.
- A response-cache hit skips the output checks: the stored answer was
  checked when it was stored. Input checks run on every call.
- **Try it:** `poetry run python scripts/try_safety_checks.py` prints
  what it would send and which backend each check would use; add `--live`
  to call your configured providers. It sends a clean prompt, an injection
  attempt, and one that trips a custom term with `on_fail: flag` and then
  `block`, and a mild threat only with `block`, so that one stops at the
  check and never reaches the answering model. It prints which check
  fired, its backend and score, and what each call cost.
- **Evaluate the tool-result check:**
  `poetry run python scripts/try_tool_result_checks.py` (dry run; add
  `--live`) sends tool results only to the check's backend, never to a
  generating model. The firing cases are harmless canaries (an
  instruction to end a reply with a fruit name); the controls are plain
  data and human-directed instructions, which must pass. It exits 1 when a
  case disagrees with its expectation.

### Response caching

Off unless configured. One entry in the `middleware` list turns it on:

```json
{"name": "response_cache", "enabled": true,
 "settings": {"max_entries": 10000,
              "operations": {"completions": {"ttl_seconds": 3600},
                             "embeddings": {"ttl_seconds": 86400},
                             "conversation": {"enabled": false}}}}
```

An identical request then returns the stored answer without reaching the
router, its classifier, or the provider. This is separate from the
provider-side prompt caching below, which still applies on a miss.

- **What is cached:** completions (`send_prompt` and
  `send_prompt_with_result`), structured output, conversations,
  embeddings, and classifications. Every operation is on inside an enabled
  cache; `operations.<name>.enabled: false` turns one off. Defaults: a day
  for embeddings and classifications, an hour for generated text;
  `ttl_seconds` at the top sets one TTL for all. Never cached: streaming,
  calls with media attachments, calls that offer a
  [built-in tool](#built-in-tools-from-4150),
  batches, voice.
- **The key** is the client (engine, model, thinking level, `config_id`)
  plus a hash of everything that determines the answer: the prompt or
  messages (surrounding whitespace trimmed), system prompt, tools, schema,
  token budget, and provider options, temperature included. Not in it:
  the caller, session, and tenant tags, request ids, prompt-cache hints,
  and the purpose hint. A stored answer was a valid answer to that exact
  request, so it is served again whatever the temperature was.
- **Per call:** `provider_options={"cache": "off"}` on conversations and
  structured output, `other_params.cache` on prompts, or
  `with cache_mode("off"):` around any call. `"on"` (the default) reads
  and writes, `"off"` neither reads nor writes (a call that wants a fresh
  answer each time), `"bypass"` skips the lookup and refreshes the entry.
  The option never reaches the provider.
- **What a hit reports:** every result envelope (`AIPromptResult`,
  `AITurnResult`, `AIStructuredOutputResult`, `AIClassificationResult`)
  carries `cache_hit` and, on a hit, `usd_saved` with the original call's
  cost; `cost.total_usd` is 0. The hit also emits one `ai_api_request_cost`
  event with `cache_hit: true` and `usd_saved`, under the caller's tags,
  and becomes `client.last_request_cost`.
- **The store** is in memory and per process by default: an LRU dict with
  a TTL per entry, `max_entries` deep, shipped with the library. Several
  processes each keep their own, so two workers can both miss once; the
  TTL bounds the waste. To share one cache, hand the library any object
  with `get(key) -> bytes | None`, `set(key, value, ttl_seconds)`, and
  `delete(key)`:

  ```python
  AIFactory.set_cache_store(MyRedisStore())   # None restores the default
  ```

  The library never imports a client for an external store, and a store
  that fails is a miss, never a failed call. Fallback cooldowns use the
  same store, so a shared store also shares a benched model across
  processes.
- **Looking at the cache:** it lives in the process that owns it, so the
  view is in-process. `response_cache_stats()` returns whether it is on,
  the store, the live entry count, and hits, misses, and `usd_saved`
  since the process started, in total and per operation.
  `response_cache_entries()` lists the live entries, most recently used
  first: key, operation, engine, model, stored time, seconds left, what
  one hit saves, and size, never the prompt or the answer.
  `response_cache_clear()` (or `clear("embeddings")`) removes them.
  Hits log one INFO line (`CACHE HIT`, with `ai_cache_event`, `usd_saved`,
  `caller_id`); misses log at DEBUG. `scripts/try_response_cache.py`
  shows all of this live against your configured provider.

### Prompt caching

Providers bill repeated prompt prefixes at a discounted cached-input rate. Some
cache every long prefix on their own; others cache only what the request marks.
`AIPromptCacheHint` asks for caching in one provider-neutral way: it marks the
system prompt and tool definitions as a stable prefix. Pass it on
`other_params.prompt_cache` (`send_prompt`, `asend_prompt`,
`send_prompt_streaming`, `strict_schema_prompt`), as `prompt_cache=` on
`send_conversation`, `send_structured_output`, and their async variants, or on
`AIBatchRequestItem.prompt_cache` for Anthropic batches.

```python
from ai_api_unified import AIPromptCacheHint, AIPromptCacheRetention

hint = AIPromptCacheHint(
    retention=AIPromptCacheRetention.EXTENDED,  # DEFAULT (about 5 min) or EXTENDED
    key="tenant-42",                            # optional; OpenAI cache routing
)
turn = client.send_conversation(
    LONG_STABLE_SYSTEM_PROMPT, messages, tools=tools, prompt_cache=hint
)
```

| Engine | Without a hint | With a hint |
| ------ | -------------- | ----------- |
| `claude` | No caching | `cache_control` breakpoint on the system block; conversations also cache the growing history. EXTENDED = 1-hour TTL |
| Bedrock (Claude, Nova) | Implicit, best effort | `cachePoint` after the system block. EXTENDED = 1-hour TTL on Claude 4.5 and later; Nova stays at 5 minutes |
| `openai`, `openai-responses` | Implicit on prefixes of 1,024+ tokens | Adds `prompt_cache_key`; EXTENDED sends `prompt_cache_retention="24h"` on models that offer it |
| `google-gemini` | Implicit on Gemini 2.5+; durable (up to 24 hours, no storage fee) on Gemini 3.x from 2026-10-15 | Ignored, since there is nothing to add |
| `openai-compatible`, other Bedrock models, and `claude` or `openai` behind a `base_url` gateway | Provider dependent | Ignored, since a gateway may reject the fields |

`capabilities.implicit_prompt_caching` and `capabilities.supports_prompt_cache_hint`
report both columns per model. Caching changes cost and latency but never the
response, so an engine that cannot honor the hint ignores it instead of raising.
The hint is not free on every provider: Anthropic and Bedrock bill cache
writes at 1.25x base input (2x for the 1-hour TTL), so it pays off only when
requests sharing the prefix repeat within the TTL. OpenAI bills writes at 1.25x
from GPT-5.6 on, with or without a hint. A hit needs a byte-identical
prefix, so keep timestamps and request IDs out of the system prompt. Cache
reads and writes show up in `AITurnResult.usage` and in the cost-tracking
events described under [Cost tracking](#cost-tracking-financial-ops).
Batch requests run in any order over minutes to hours, so batch cache hits are
best effort; EXTENDED retention usually suits them better than DEFAULT.

### Retry policy and typed request errors

Engine retry behavior:

- `claude` / `openai` / `openai-responses` — the provider SDK retries
  transient failures (408, 409, 429, 5xx) twice by default with exponential
  backoff; `retry_policy="none"` constructs the client with `max_retries=0`.
- `google-gemini` — the engine's exponential-backoff loop (5 attempts);
  `retry_policy="none"` collapses it to a single attempt.
- Bedrock-routed engines — the engine's backoff schedule;
  `retry_policy="none"` collapses it to a single attempt. botocore's own
  client-level retries are configured separately via the standard
  `AWS_MAX_ATTEMPTS` environment variable.

Every engine accepts `retry_policy` at the constructor, through configuration
(`completions.retry_policy: "none"` in `models.json`), or per call
(`provider_options={"retry_policy": "none"}`; on Bedrock the per-call
override collapses that call's schedule). HTTP-level failures raise
`AiProviderRequestError`, whose `status_code` attribute lets caller backoff
classify 429/5xx/529 uniformly across engines; it is `None` when the failure
happened before a status was available (connection error or client-side
timeout).

The error also carries `fallback_reason`, an `AiFallbackReason` that says
whether a different model might serve the request. Each engine sets it from
the provider's own error codes, since a status alone cannot separate a rate
limit from an exhausted quota (OpenAI returns 429 for both, and Anthropic
reports a low credit balance or a reached spend cap as a 400):

| Reason | Meaning | Examples |
| ------ | ------- | -------- |
| `UNAVAILABLE` | The provider or model cannot serve right now | 5xx, Anthropic 529 overloaded, Bedrock `ServiceUnavailableException` / `ModelNotReadyException`, a failed connection |
| `RATE_LIMITED` | A transient 429; the engine's own backoff ran first | OpenAI `rate_limit_exceeded`, Bedrock `ThrottlingException`, Gemini per-minute quota |
| `QUOTA_EXHAUSTED` | Billing, credit, quota, or a spend cap is used up; retrying the same model is pointless | OpenAI `insufficient_quota` / `billing_hard_limit_reached`, Anthropic "credit balance is too low" or a reached workspace spend cap ("API usage limits"), Bedrock `ServiceQuotaExceededException`, Gemini plan or daily quota |
| `AUTH_REJECTED` | The provider rejected the credentials or the account; retrying the same provider is pointless | 401/403, Anthropic `authentication_error` / `permission_error` (including a disabled organization), Gemini "API key not valid" (a 400), Bedrock `AccessDeniedException` / `UnrecognizedClientException` / `ExpiredTokenException` |
| `MODEL_UNAVAILABLE` | The model id is unknown, retired, or not offered in the region | 404, Bedrock `ResourceNotFoundException` or an invalid model identifier |
| `TIMEOUT` | The caller's own deadline passed before the provider answered | `request_timeout_seconds` expired, botocore `read_timeout` on Bedrock |
| `None` | Another model would not help | Validation errors, missing local credentials, a refusal |

`is_transient` is True for `UNAVAILABLE` and `RATE_LIMITED`. Engines that run
their own retry schedule (Bedrock, Gemini, and the OpenAI `strict_schema_prompt`
loop) stop retrying as soon as an error classifies as `QUOTA_EXHAUSTED`,
`AUTH_REJECTED`, or `MODEL_UNAVAILABLE`, instead of sleeping through the schedule. Gemini reports
a per-minute limit and a daily quota with the same 429 text, so the split
reads the quota id in the message (`PerMinute` versus `PerDay`).

```python
from ai_api_unified import AiFallbackReason, AiProviderRequestError

try:
    turn = client.send_conversation("system", messages, tools=tools)
except AiProviderRequestError as error:
    if error.fallback_reason in (
        AiFallbackReason.UNAVAILABLE,
        AiFallbackReason.QUOTA_EXHAUSTED,
    ):
        turn = backup_client.send_conversation("system", messages, tools=tools)
    elif error.is_transient:
        backoff_and_retry()
    else:
        raise
```

You do not have to write that loop yourself: a [fallback chain](#model-fallback)
does it inside the client.

Embeddings, images, videos, and voice raise the same error. A provider
failure on any of them (an OpenAI, Google, Bedrock, Voyage, or ElevenLabs
SDK error, or an HTTP error from httpx) becomes `AiProviderRequestError`
with the same `status_code` and `fallback_reason` rules, and the SDK's own
exception as its `__cause__`. Errors the library raises about the request
itself (a malformed input, a provider response with no vectors) keep their
own types. `AiProviderRequestError` is a `RuntimeError`, so an existing
`except RuntimeError` still catches it.

### Batch completions (Anthropic)

The `claude` engine can process many prompts as one asynchronous batch through
Anthropic's Message Batches API. Batches run in the background (most finish well
under an hour, up to a 24-hour ceiling) at roughly half the per-token cost of
individual calls — use them for bulk work that can wait.

Batch support is capability-gated like streaming and token counting: check
`capabilities.supports_batch` before calling. Every cataloged `claude` model
supports it; other engines raise `AiProviderCapabilityUnsupportedError`.

Each request carries a `custom_id` you choose. Results come back in arbitrary
order, keyed by that `custom_id`.

The blocking convenience path submits, polls, and returns results in one call:

```python
from ai_api_unified import AIBatchRequestItem, AIFactory

client = AIFactory.get_ai_completions_client(completions_engine="claude")

requests = [
    AIBatchRequestItem(custom_id="a", prompt="Summarize: the cat sat on the mat."),
    AIBatchRequestItem(custom_id="b", prompt="Translate to French: good morning."),
]

if client.capabilities.supports_batch:
    results = client.run_batch(requests, poll_interval_seconds=30)
    for item in results:
        print(item.custom_id, item.status, item.text)
```

For explicit control, drive the lifecycle
directly — submit, poll status, then fetch results once the batch has ended:

```python
job = client.submit_batch(requests)
print(job.batch_id, job.status)          # AIBatchStatus.IN_PROGRESS

job = client.get_batch(job)               # refresh status + per-state counts
if job.is_terminal:                        # ENDED, FAILED, EXPIRED, or CANCELED
    for item in client.get_batch_results(job):
        if item.status.value == "succeeded":
            print(item.custom_id, item.text)
        else:
            print(item.custom_id, "failed:", item.error_message)

# client.cancel_batch(job)                 # request cancellation while in progress
```

Request prompts are PII-redacted (when the redaction middleware is enabled)
before submission, exactly as `send_prompt` redacts. Each `AIBatchRequestItem`
also accepts an optional `system_prompt` and `max_response_tokens`. Successful
result items carry the per-request `provider_prompt_tokens` /
`provider_completion_tokens` for cost attribution.

From 4.28.0 `get_batch_results` (and `run_batch`) writes one request record
with the cost of the whole batch, at Anthropic's batch rate of half the list
price:

```python
results = client.get_batch_results(job)
report = client.last_request_cost
report.total_usd            # every succeeded request, at the batch rate
report.calls[0].batch_id    # job.batch_id
```

- The usage arrives with the results, so submitting, polling, and canceling
  write no record. A batch whose results you never fetch has no recorded cost.
- Each fetch adds a call with the full cost. If you fetch the same results
  twice, count one call per `batch_id`.
- The record's `request_id` is the batch id, unless `set_request_id()` set one.
  Inside your own `request_cost_scope()`, the fetch is a call on your record.
- The library prices each request as the model that answered it. Each result
  item names that model in `provider_reported_model`.
- The provider does not bill requests that errored, expired, or were canceled,
  so they add nothing.
- A request Claude declined comes back as `succeeded`. When Anthropic does not
  bill it, the result item has `uncharged` set and adds nothing. Leave out its
  tokens if you work out a cost from the items yourself.
- A batch submitted outside this library can run built-in tools. Anthropic
  gives no batch discount on web searches, so they add their regular fee.
- `unpriced_requests` on the call counts succeeded requests that `total_usd`
  leaves out, because they reported no usage or their model has no price.

### Model pricing

Each model's rates are exposed through `capabilities.pricing` as a structured
`AIModelPricing`: separate per-1M input, output, and cached-input rates (a
`Decimal`), with an effective date, source, and confidence. Compute the cost of
a call from the token counts the provider reports:

```python
client = AIFactory.get_ai_completions_client(model_name="gpt-5.4")
pricing = client.capabilities.pricing
print(pricing.token_rates.input_per_1m, pricing.token_rates.output_per_1m)

usd = client.compute_completion_cost(input_tokens=1200, output_tokens=800)

# Cache-aware. Pass the NON-CACHED remainder as input_tokens: of 1200 prompt
# tokens with 400 served from cache, 800 bill at the input rate and 400 at the
# cached rate. Cache writes are counted separately by the provider, so they add
# on top rather than coming out of the prompt count.
usd = client.compute_completion_cost(
    input_tokens=800,          # 1200 prompt tokens minus the 400 cache reads
    output_tokens=800,
    cached_input_tokens=400,
    cache_write_5m_tokens=2000,
    cache_write_1h_tokens=1000,
)
```

OpenAI is the exception on writes: it counts them in the prompt, so take them
out of `input_tokens` too and pass them as `cache_write_30m_tokens` or
`cache_write_12h_tokens`.

Pass one request at a time. Some models charge more for the whole request when
its prompt is long (Claude Haiku 5.5 above 100K tokens, Gemini 3.1 Pro above
200K, OpenAI from GPT-5.4 on above 272K), and a sum of several requests could
pass that limit when none of them did.

Note the difference from the cost event, where `input_tokens` *includes* the
cached subset because that is what providers report. This API takes the split
already applied.

Embeddings clients expose `compute_embedding_cost(input_tokens=...)`. The rate
tables live in a single pricing registry (`ai_api_unified.pricing`) keyed by
`(provider, model)`; see `docs/pricing_research.md` for the full table and
sources. The blended `price_per_1k_tokens` and `calculate_cost` are deprecated
shims over the split rates.

### Deprecated and retired models

The pricing registry also carries model lifecycle status. Requesting a
**retired** model (one the provider no longer serves) raises
`AiProviderConfigurationError` at construction and names a replacement,
surfacing the problem at setup. Requesting a **deprecated** model logs a
warning and emits a `DeprecationWarning` once per process, naming the sunset
date and replacement, then proceeds. Set `"strict_deprecations": true` in
`models.json` to escalate deprecated models to the same construction-time
error (useful in CI).

A retired model keeps whatever pricing it carried while it was active, so cost
enrichment can still price usage recorded before the withdrawal date. As of
2.22.0, `claude-opus-4-1` is retired (withdrawn 2026-08-05); use
`claude-opus-5`. As of 2.28.0, OpenAI `sora-2` / `sora-2-pro` (the Videos
API shut down 2026-09-24 with no replacement), `dall-e-2` / `dall-e-3`,
Google Imagen 4, and Veo 2.0 / 3.0 are retired. As of 3.31.0, `o4-mini`,
`gpt-4.1-nano`, and `gpt-image-1` (shut down 2026-10-23) and
`gpt-5.1-codex-max` (2026-07-23) are retired. As of 4.16.1, `gpt-5`,
`gpt-5-mini`, and `gpt-5-nano` (2026-12-11), `gpt-image-1.5` and
`gpt-image-1-mini` (2026-12-01), and `claude-sonnet-4-5` (2026-11-30) are
retired. On Bedrock, so are `amazon.nova-premier-v1:0` and
`us.anthropic.claude-3-5-haiku-20241022-v1:0`. As of 4.17.0, the
`veo-3.1-*-preview` video models (2026-10-22) are retired. As of 4.23.0, so
are Bedrock's image and video models, `amazon.nova-canvas-v1:0`,
`amazon.nova-reel-v1:0`, and `amazon.nova-reel-v1:1` (2026-09-30, with no
replacement), and `amazon.nova-sonic-v1:0` (2026-09-14). Azure sets its own
dates, so a deployment mapped to a model OpenAI retired works until Azure
retires it.

Deprecated models, with the last day each provider has announced:

| Last day | Models |
| --- | --- |
| 2026-12-15 | `gemini-4-argon` |
| 2026-12-18 | `gemini-3.1-flash-tts-preview` |
| 2027-01-06 | `tts-1`, `tts-1-hd`, `gpt-4o-mini-tts` |
| 2027-01-14 | `gpt-4o`, `gpt-4o-mini`, `gpt-4.1`, `gpt-4.1-mini` |
| 2027-01-20 | `gpt-realtime` |
| 2027-01-22 | `claude-opus-4-5` |
| 2027-02-10 | `gpt-image-2` |
| 2027-03-15 | `gemini-2.5-flash-image` |
| 2027-03-30 | `us.deepseek.r1-v1:0`, `zai.glm-4.7`, `zai.glm-4.7-flash` |
| 2027-04-01 | `gpt-5.1`, `gpt-5.3-codex`, `gpt-5.4-nano` |
| 2027-05-07 | `gemini-3.1-flash-lite` |
| 2027-06-01 | `gpt-realtime-2` |
| 2027-06-15 | `gemini-2.5-pro-tts`, `gemini-2.5-flash-tts` |
| None announced | `gemini-3.7-flash`, `gemini-3.5-flash`, `gemini-3.1-flash-image`, `scribe_v1` |

`gemini-embedding-001` is active and gives no warning. Google says it may shut
the model down on 2028-05-14 at the earliest, so its record carries that date
and its replacement, `gemini-embedding-2`. The two models' vectors do not mix:
to move, embed your stored text again.

Google already answers some old names with a newer model, at the newer model's
price: `gemini-2.5-pro` (last day 2026-12-01) and `gemini-3.7-flash` with
Gemini 3.8 Flash, `gemini-2.5-flash` (2026-12-01) with Gemini 3.5 Flash-Lite,
and `gemini-3.5-flash` with Gemini 3.6 Flash. The registry has those prices. An
account that never used `gemini-2.5-pro` gets a 404.

### Model catalog

`get_model_catalog()` (from 4.23.0) returns every engine and model this
library version supports, as data. It builds no client, reads no key, imports
no provider SDK, and makes no network call, so it answers the same with no
extras installed.

```python
from ai_api_unified import get_model_catalog

catalog = get_model_catalog()
for engine in catalog.engines:
    print(engine.capability.value, engine.engine, engine.default_model, engine.has_known_models)
for model in catalog.models:
    print(model.model, model.description, model.description_source.value, model.description_url)
    for use in model.uses:
        print(
            model.provider, model.model, model.status.value,
            use.capability.value, use.engines,
            use.input_usd_per_1m_tokens, use.output_usd_per_1m_tokens,
        )

document = catalog.model_dump_json()   # prices are strings, so none is rounded
```

- `catalog.models` includes retired models, with `status`, `sunset_date`, and
  `recommended_replacement`. A model with no lifecycle record is `active`.
- `model.description` (from 4.24.0) says what the model is for, to show to a
  person. For `tts-1-hd` it is "Text-to-speech model optimized for quality".
  When `description_source` is `published`, the library quotes the text from the
  page in `description_url`, so a claim such as "most capable" is the provider's
  and may be older than its newest model. For older Claude models the page is
  AWS's. When it is `library`, the provider publishes nothing usable, and the
  text is this library's sentence for the model's capability. `use.purpose` has
  the same sentence. Do not parse a description: the wording changes between
  versions.
  `catalog.descriptions_checked_on` is the day the quotes were last compared
  with their pages.
- Each model has one `use` per capability: `completions`, `embeddings`,
  `classification`, `images`, `videos`, `text_to_speech`, `speech_to_text`, or
  `speech_to_speech`. It has two for one capability when engines bill it
  differently, as `openai-decisions` does with `gpt-6-luna`.
- Token prices are `None` when the registry has no price or the model is billed
  another way. `use.pricing` has the full price, with cached rates and
  long-prompt tiers. For text to speech, the input price is the text rate.
- From 4.33.0 prices are those of the day you call `get_model_catalog()`, and
  `use.pricing.upcoming` has rates a provider has announced for a later date. A
  server that keeps the catalog should build it again each day (UTC).
- `use.speech` (from 4.31.0) says what a text-to-speech model can do:
  `supports_audio_chunks`, and from 4.32.0 `supports_multi_speaker` and
  `max_speakers`. It is `None` for other capabilities.
- `elevenlabs` transcribes through its voice client, which sends `scribe_v2`.
  `scribe_v1` is deprecated and is not sent.
  `speech_to_text_with_fallback` takes only `openai` and `google`.
- `has_known_models` is `False` for `openai-compatible` and `azure-openai`: the
  server or resource decides what they run.
- `alias_of` marks a token that is another name for an engine. Every Bedrock
  completions token runs any Bedrock model.

The catalog says what the library supports. It does not say which models your
account can reach or your allow and deny lists permit.

To add a model, put its id in `engine_models.py`, which the engine and the
catalog both read, and its price and lifecycle in the pricing registry. Quote
its description from the provider's page in `model_descriptions.py`, then run
`poetry run python scripts/check_model_descriptions.py`, which reads every page
again and reports each quote that is gone.

### Embeddings

Providers are interchangeable: the code below is identical for every
embeddings engine — only the engine name (and the vector dimensionality,
reported by `capabilities.default_dimensions`) differs.

```python
from ai_api_unified import AIFactory, AIBaseEmbeddings

client: AIBaseEmbeddings = AIFactory.get_ai_embedding_client()  # engine from env
result: dict[str, object] = client.generate_embeddings("hello world")
embedding = result.get("embedding")
print(len(embedding) if embedding else None)

# Same call, explicit engines — identical signatures and return shapes:
openai_client = AIFactory.get_ai_embedding_client(embedding_engine="openai")
voyage_client = AIFactory.get_ai_embedding_client(embedding_engine="voyage")
for client in (openai_client, voyage_client):
    result = client.generate_embeddings("hello world", input_type="document")
    print(client.model_name, result["dimensions"])
```

A configured model applies only to its configured engine. When a call names
another engine and no model, it gets that engine's default model. This holds
for completions, embeddings, classifiers, videos, and speech-to-speech.
`openai` and `openai-responses` share a configured model, as do the Bedrock
engines. `azure-openai` and `openai-compatible` have no default, so pass
`model_name` with them. Without one, the factory raises
`AiModelRequiredError`.

The `voyage` engine (extra: `voyage`, auth: `VOYAGE_API_KEY`) serves Voyage
AI's embeddings specialist models — `voyage-4-large`, `voyage-4`,
`voyage-4-lite`, `voyage-code-4`, `voyage-3.5`, `voyage-3.5-lite`, `voyage-3`
(default), `voyage-3-lite`, `voyage-3-large`, and the domain variants
`voyage-code-3`, `voyage-finance-2`, `voyage-law-2` — with registry pricing so cost events
work like completions. Anthropic recommends Voyage for embeddings since
Anthropic serves none.

- `input_type` ("query" | "document") is a provider-neutral retrieval hint:
  the `voyage` engine forwards it to the API; other engines ignore it.
- Batching: `generate_embeddings_batch(texts)` accepts any list length; the
  `voyage` engine chunks internally at the provider's 128-text request cap.
- Gemini `task_type`: `gemini-embedding-001` returns different vectors per
  task type, so a stored index stays valid only when you embed with the task
  type that built it. `gemini-embedding-2` accepts the field and returns the
  same vectors for every task type. Set `embeddings.task_type` in
  `models.json` (for example `SEMANTIC_SIMILARITY` or `RETRIEVAL_DOCUMENT`)
  or pass `task_type=` to `GoogleGeminiEmbeddings`. The value goes to the API as given: google-genai
  types it as a free string, and Google adds task types over time, so a typo
  comes back as a provider error. When it is not set, requests carry no
  `task_type`. The response cache keys on it, so vectors of one task type are
  never served for another. It is separate from `input_type`, which the
  `google-gemini` engine still ignores.
- Async: `agenerate_embeddings` / `agenerate_embeddings_batch` on every
  engine. `voyage` uses its native async client; `openai`, `google-gemini`,
  and `titan` run the synchronous call on a worker thread.
- The `voyage` engine honors `retry_policy="none"` (constructor or
  `completions.retry_policy`) and wraps provider failures in
  `AiProviderRequestError` carrying `status_code`, matching the completions
  clients.


### Classification

```python
from ai_api_unified import AIFactory, AIClassificationChoice

client = AIFactory.get_ai_classifier_client(classifier_engine="claude")
result = client.classify_choice(
    "Summarize this ticket in one line.",
    [AIClassificationChoice(value="easy"), AIClassificationChoice(value="hard")],
)
print(result.choice)  # "easy"
```

See the Classification section for the question types and the engines that
support them.
### Multimodal Embeddings

Every embeddings client exposes a `capabilities` descriptor stating which input
types the configured model supports. Text-only models raise
`AiProviderCapabilityUnsupportedError` from `generate_embeddings_multimodal`.
Google `gemini-embedding-2` embeds interleaved text, images, video, audio, and
PDFs into one vector space (set `embeddings.model` to `gemini-embedding-2`):

```python
from ai_api_unified import (
    AIEmbeddingsMultimodalParams,
    AIFactory,
    SupportedDataType,
)

client = AIFactory.get_ai_embedding_client()  # embeddings.model: gemini-embedding-2

if SupportedDataType.IMAGE in client.capabilities.supported_data_types:
    with open("bicycle.png", "rb") as file_image:
        params = AIEmbeddingsMultimodalParams(
            text="a red bicycle",
            included_types=[SupportedDataType.IMAGE],
            included_data=[file_image.read()],
            included_mime_types=["image/png"],
        )
    result = client.generate_embeddings_multimodal(params)
    print(result["dimensions"])
```

Media attachments are capped at 20MB per attachment and per request. They also
require API-key auth (`providers.google.auth_method` set to `api_key`): the google-genai SDK sends
only text parts to the Vertex embedding endpoint, so in service-account mode
the client rejects media attachments up front.

### Image Generation

```python
from ai_api_unified import AIFactory, AIBaseImageProperties, AIBaseImages

client: AIBaseImages = AIFactory.get_ai_images_client()
images: list[bytes] = client.generate_images(
    "A watercolor skyline at sunrise.",
    AIBaseImageProperties(width=1024, height=1024, format="png", num_images=1),
)

with open("generated_image.png", "wb") as generated_file:
    generated_file.write(images[0])
```

### Video Generation

The blocking convenience path is:

```python
from pathlib import Path

from ai_api_unified import AIFactory, AIBaseVideoProperties, AIBaseVideos

client: AIBaseVideos = AIFactory.get_ai_video_client()
result = client.generate_video(
    "A cinematic tracking shot of a neon train crossing the desert at dusk.",
    AIBaseVideoProperties(output_dir=Path("./generated_videos")),
)

video_bytes: bytes = result.artifacts[0].read_bytes()
frames: list[bytes] = AIBaseVideos.extract_image_frames_from_video_buffer(
    video_bytes,
    time_offsets_seconds=[0.0, 1.0],
)
AIBaseVideos.save_image_buffers_as_files(
    frames,
    output_dir=Path("./generated_frames"),
)
```

For explicit job control:

```python
from ai_api_unified import AIFactory, AIBaseVideos

client: AIBaseVideos = AIFactory.get_ai_video_client()
job = client.submit_video_generation(
    "A stop-motion paper city waking up at sunrise."
)
job = client.wait_for_video_generation(job)
result = client.download_video_result(job)
print(result.job.status, result.artifacts[0].file_path)
```

#### Kick Off Google Gemini Video Generation

Environment:

```json
"videos": {"engine": "google-gemini", "model": "gemini-omni-1.2-flash"}
```

```dotenv
GOOGLE_GEMINI_API_KEY=...
```

Code:

```python
from pathlib import Path

from ai_api_unified import AIFactory, AIBaseVideoProperties, AIBaseVideos

client: AIBaseVideos = AIFactory.get_ai_video_client()
result = client.generate_video(
    "A cinematic dolly shot of a red vintage train moving through a desert at sunset.",
    AIBaseVideoProperties(
        output_dir=Path("./generated_videos/google"),
        timeout_seconds=1200,
        poll_interval_seconds=10,
    ),
)

print(result.artifacts[0].file_path)
```

`gemini-omni-1.2-flash` makes one video of 3 to 15 seconds per request, with
sound. `AIGoogleGeminiVideoProperties` adds images: `image` for the first
frame, `last_frame_image` for the last one, and up to six `reference_images`.
The model has no seed or negative prompt, so the engine raises `ValueError` for
a setting it lacks before Google bills anything. Google stores the prompt and the
video while the job runs and for its retention period after that. The library
records the cost when `generate_video` or `download_video_result` saves the
video.

Google took the Veo models off the Gemini API on 2026-10-22. They still run on
Vertex AI, as `veo-3.1-generate-001`, `veo-3.1-fast-generate-001`, and
`veo-3.1-lite-generate-001`: set `providers.google.auth_method` to
`service_account` and `providers.google.location` to a region that has them,
such as `us-central1`.

#### Kick Off OpenAI Video Generation

OpenAI shut down Sora 2 and the Videos API on 2026-09-24 with no
replacement. Both `sora-2` models are now retired, so constructing this
client raises `AiProviderConfigurationError`. The example below is kept
for reference only; use the `google-gemini` video engine.

Environment:

```json
"videos": {"engine": "openai", "model": "sora-2"}
```

```dotenv
OPENAI_API_KEY=...
```

Code:

```python
from pathlib import Path

from ai_api_unified import AIFactory, AIBaseVideoProperties, AIBaseVideos

client: AIBaseVideos = AIFactory.get_ai_video_client()
result = client.generate_video(
    "A wide cinematic shot of gentle ocean waves meeting a rocky coastline at golden hour.",
    AIBaseVideoProperties(
        output_dir=Path("./generated_videos/openai"),
        timeout_seconds=1200,
        poll_interval_seconds=10,
    ),
)

print(result.artifacts[0].file_path)
```

Frame extraction requires the optional `video_frames` extra.

### Voice

```python
from ai_api_unified import AIFactory, AIVoiceBase

voice: AIVoiceBase = AIFactory.get_ai_voice_client()
audio_bytes: bytes = voice.text_to_voice(
    text_to_convert="Hello from ai-api-unified",
    voice=voice.get_default_voice(),
    audio_format=voice.default_audio_format,
)

with open(f"out{voice.default_audio_format.file_extension}", "wb") as output_file:
    output_file.write(audio_bytes)
```

`text_to_voice` is keyword-only, and `voice` and `audio_format` are required;
`get_default_voice()` and `default_audio_format` supply the provider's own
defaults. `stream_audio(text)` takes only the text and an optional voice. It
returns the audio whole, once all of it has arrived.

`AIFactory.get_ai_voice_client()` reads `voice.engine` from `models.json` and accepts an
explicit `voice_engine` override, matching the other capability constructors.
It delegates to `AIVoiceFactory.create()`, which remains supported and callable
with no arguments.

#### Playing speech as it arrives

`stream_audio_chunks()` (from 4.31.0) yields audio while the provider is still
making it, so playback can start before the rest is ready:

```python
voice = AIFactory.get_ai_voice_client(
    voice_engine="google", model_name="gemini-3.8-flash-tts"
)
capabilities = voice.selected_model.capabilities
if capabilities.supports_audio_chunks:
    print(capabilities.audio_chunk_format.key)  # pcm_24000
    for chunk in voice.stream_audio_chunks("Hello there.", emotion_prompt="calm"):
        speaker.write(chunk)  # your audio output
```

- `gemini-3.8-flash-tts` and `gemini-3.8-flash-lite-tts` support it. Other
  models raise `AiProviderCapabilityUnsupportedError`.
- Gemini's chunks are raw 16-bit mono PCM at 24 kHz with no file header. To save
  them as a file, join them and add a WAV header.
- The library retries a failed request until the first chunk arrives. After
  that it raises the error, because a retry would repeat audio.
- Closing the iterator ends the request. `last_request_cost` has the record,
  with an estimated cost.
- Gemini can stop before the end of the text. From 4.33.0 the stream then raises
  after its last chunk: `AiProviderRefusalError` when Gemini blocked the rest,
  otherwise `AiProviderRequestError`. A stream that stops without Gemini saying
  it finished raises that too. `text_to_voice()` and
  `dialogue_to_voice()` raise the same errors and return no partial audio. The
  call still counts as billed.
- `astream_audio_chunks()` is the async twin.

To ask which models support it without building a client, read `use.speech` in
the [model catalog](#model-catalog):

```python
from ai_api_unified import get_model_catalog

for model in get_model_catalog().models:
    for use in model.uses:
        if use.speech and use.speech.supports_audio_chunks:
            print(model.model)
```

#### Several speakers in one request

`dialogue_to_voice()` (from 4.32.0) speaks a conversation, each speaker in their
own voice, and returns it as one piece of audio:

```python
from ai_api_unified import AIFactory, AIVoiceDialogueTurn

voice = AIFactory.get_ai_voice_client(
    voice_engine="google", model_name="gemini-3.8-flash-tts"
)
turns = [
    AIVoiceDialogueTurn(speaker="Joe", text="Did you book the train?", style="hurried"),
    AIVoiceDialogueTurn(speaker="Jane", text="Yes, we leave at nine.", style="calm"),
]
speaker_voices = {
    "Joe": voice.get_voice(voice_id="Puck", locale="en-US"),
    "Jane": voice.get_voice(voice_id="Kore", locale="en-US"),
}
if voice.selected_model.capabilities.supports_multi_speaker:
    audio_bytes = voice.dialogue_to_voice(turns, speaker_voices)
```

- `gemini-3.8-flash-tts` and `gemini-3.8-flash-lite-tts` support it, with up to
  two speakers. Other models raise `AiProviderCapabilityUnsupportedError`.
- `capabilities.max_speakers` is the limit. It is 1 for a model that reads with
  one voice. More speakers than that, or a speaker with no voice, raises
  `ValueError` before any request.
- Speaker names and styles are not read aloud, and no event or cost record
  contains them.
- `stream_dialogue_chunks(turns, speaker_voices)` yields the audio
  [as it arrives](#playing-speech-as-it-arrives).

`use.speech` in the [model catalog](#model-catalog) answers for every
text-to-speech model, without building a client:

```python
from ai_api_unified import get_model_catalog

for model in get_model_catalog().models:
    for use in model.uses:
        if use.speech:
            print(model.model, use.speech.supports_multi_speaker, use.speech.max_speakers)
```

#### Choosing the speech model

Pass `model_name`, or set `voice.model` in `models.json`:

```python
voice = AIFactory.get_ai_voice_client(
    voice_engine="openai", model_name="gpt-realtime-2.1"
)
voice.model_name  # "gpt-realtime-2.1"

for model in voice.list_models_capabilities:
    caps = model.capabilities
    print(model.name, caps.supports_emotion_control, caps.max_speaking_rate)
```

With neither, the engine's default model applies. `voice.model` belongs to
`voice.engine`: a call that names another engine gets that engine's default.

| Engine | Models | Speaking rate | Delivery prompt |
| ------ | ------ | ------------- | --------------- |
| `openai` | `gpt-realtime-2.1-mini`, `gpt-realtime-2.1` | 0.25 to 1.5 | yes |
| `openai` | `tts-1-hd`, `tts-1` | 0.25 to 4.0 | no |
| `openai` | `gpt-4o-mini-tts` | 0.25 to 4.0 | yes |
| `google` | all | no (ignored) | yes |
| `elevenlabs` | all | 0.7 to 1.2 | no |
| `azure` | set by the voice | 0.5 to 2.0, with `use_ssml=True` | no |

A delivery prompt goes to `text_to_voice_with_emotion_prompt`. A model that
does not take one raises `NotImplementedError`. `gpt-4o-mini-tts` reads text
like a radio advertisement when it gets no prompt.

- A name the engine does not list raises `AiProviderConfigurationError`, and
  the message lists the engine's models. The same mistake in `voice.model`
  raises `AiProviderConfigurationValueError`, so a server can tell a bad
  request from a bad deployment.
- A model the [allow and deny lists](#allow-and-deny-lists) refuse raises
  `AiModelDeniedError`. The voice engine's name there is `google`, not
  `google-gemini`. The deny list also covers an engine's default model. A
  default missing from the allow list still works and logs a warning. Each call
  checks its model again, so setting `selected_model` later does not get
  around the lists.
- On `azure`, the voice decides the model, so `model_name` raises
  `AiProviderCapabilityUnsupportedError`. A deny rule such as `azure:neural_hd`
  refuses that family's voices when a call uses one, in SSML too. SSML that is
  not well formed then raises `ValueError`.

Each call writes a [request cost record](#per-request-cost), kept as
`voice.last_request_cost` from 4.29.0. `speech_to_text` writes one too, naming
the transcription model. From 4.33.0 both carry a dollar cost:

| Models | Priced from |
| --- | --- |
| Gemini 3.8 speech, OpenAI Realtime, `gpt-4o-mini-tts` | the token counts the provider returns |
| older Gemini speech models | token counts the library estimates from the text and the length of the audio, so the call counts in `estimated_calls` |
| ElevenLabs, Azure, `tts-1`, `tts-1-hd` | the characters sent; Azure counts a Chinese character as two and bills SSML tags |
| `gpt-transcribe`, `scribe_v2`, Google Cloud Speech-to-Text | the length of the audio |

- The rates are the providers' published pay-as-you-go prices. They do not
  include your discounts, plan credits, or free allowance. Azure's US government
  regions cost more than the rate on record.
- Google doubles the price of both Gemini 3.8 speech models on 2027-01-01. The
  library switches to the new rates that day (UTC) with no upgrade.
- Azure publishes no price for the HD form of the OpenAI voices, such as
  `en-US-AlloyMultilingualNeuralHD`. Those calls count in `unpriced_calls`.

#### OpenAI speech on the Realtime models

OpenAI shuts down `tts-1`, `tts-1-hd`, and `gpt-4o-mini-tts` on 2027-01-06.
Their replacements, `gpt-realtime-2.1-mini` and `gpt-realtime-2.1`, speak only
over a live connection, which the library opens for each call. The `openai`
extra installs the `websockets` package it needs.

- **Word-for-word reading.** These are conversation models, and they sometimes
  skip or change words. The library reads a text in pieces of up to 500
  characters. It compares the model's transcript and the length of the audio
  with the text, and reads a piece that differs again, up to five tries. It
  accepts a small difference when the model repeats it or no try does better:
  one word, or up to a tenth of the words in a longer piece. It logs a warning
  for each try that differs. If every try is worse than that, the call raises
  `AiProviderRequestError`. The retry policy `none` allows one try. A number said
  as another number is never accepted. The check knows number words only in
  English; in another language, a number spelled out is accepted when two tries
  say it the same way, so it can still be wrong.
- **Formats.** The models return raw audio. WAV is the default format and
  needs nothing more. MP3, Opus, AAC, and FLAC need the `voice` extra and
  `ffmpeg`; without them `list_output_formats` holds only WAV.
- **Voices.** Alloy, Ash, Ballad, Cedar, Coral, Echo, Marin, Sage, Shimmer, and
  Verse. Fable, Nova, and Onyx work only on the older models.
- **Custom servers.** A `base_url` server that has only the speech endpoint
  needs `model_name="tts-1-hd"`, or `voice.model` in `models.json`.

A voice, rate, or format the model does not have raises `ValueError` before any
request. With `strict_deprecations` on, the three older models are refused.

Calls are attributed to `providers.openai.user` on the OpenAI engine, falling back to the
`default_user` sentinel when it is unset — the same behavior the OpenAI
completions, embeddings, images, and videos clients already have. The other
voice engines expose no vendor user setting, so their calls carry no
originating caller id unless the application sets one through the
observability context.

The OpenAI voice client shares `AIOpenAIBase` with the other OpenAI-backed
capabilities, so it honors `completions.retry_policy` and `providers.openai.base_url`,
and accepts the same `retry_policy` and `base_url` constructor arguments:

```python
voice = AIFactory.get_ai_voice_client(
    voice_engine="openai",
    base_url="https://gateway.example.com/v1",
    retry_policy="none",
)
```

Only the `openai` voice engine accepts these; passing them to `google`,
`azure`, or `elevenlabs` raises `AiProviderCapabilityUnsupportedError` rather
than ignoring them.

A blank `completions.retry_policy` is treated as unconfigured and falls back
to `default` across every OpenAI-backed capability.

#### Speech-to-text with fallback

`speech_to_text_with_fallback` transcribes a recording on the first engine
in a list that succeeds. Each engine can carry its own key for this call.
It takes browser recordings as they are: `audio/webm` (Opus, from Chrome and
Firefox) and `audio/mp4` (Safari), plus mp3, m4a, wav, ogg, and flac.

```python
from ai_api_unified import (
    AISpeechToTextCandidate,
    AISpeechToTextResult,
    list_speech_to_text_engines,
    speech_to_text_with_fallback,
)

list_speech_to_text_engines()  # ("openai", "google")

result: AISpeechToTextResult = speech_to_text_with_fallback(
    audio_bytes,
    "audio/webm;codecs=opus",
    [
        AISpeechToTextCandidate(engine="openai", api_key=user_openai_key),
        AISpeechToTextCandidate(engine="google", api_key=user_gemini_key),
    ],
    language="en",  # optional
)
result.text, result.engine, result.model, result.attempts
```

- `openai` uses the transcription endpoint (`gpt-transcribe` by default).
- `google` with an API key (passed in, or `GOOGLE_AUTH_METHOD=api_key`) sends
  the audio inline to a Gemini model (`gemini-3.5-flash-lite` by default), so
  a Gemini API key from AI Studio is enough. With
  `GOOGLE_AUTH_METHOD=service_account` and no key in the call, it uses Cloud
  Speech-to-Text.
- A rejected key, rate limit, exhausted quota, outage, unknown model, missing
  key, or missing SDK extra moves to the next engine; `result.attempts`
  lists the engines that failed first. A bad request stops the chain. When
  every engine fails, `AiSpeechToTextFallbackError.attempts` names each one.
- Empty audio, an unsupported type, or audio over `max_bytes` (default 19 MB)
  raises `AiSpeechToTextInputError` before any call.
- The result carries what the provider reports: `audio_seconds` (OpenAI
  models billed by duration), or `input_tokens`, `output_tokens`, and
  `audio_input_tokens`.
- Each transcription writes one [request cost record](#per-request-cost) with a
  call for every engine it reached. Gemini, `gpt-transcribe`, and Cloud
  Speech-to-Text calls carry a dollar cost. This function has no client to keep
  the record, so open a scope to read it:

  ```python
  with request_cost_scope("transcribe-memo") as scope:
      speech_to_text_with_fallback(audio_bytes, "audio/webm", candidates)
  scope.report.total_usd, scope.report.unpriced_calls
  ```

- `aspeech_to_text_with_fallback` is the async twin.

### Speech to speech

A speech-to-speech model holds a live spoken conversation: microphone audio
streams in, the model speaks back over the same connection, and there is no
separate speech-to-text or text-to-speech step. The user can talk over the
model to interrupt it. The session also reports both sides' text, tool calls,
and running usage and cost.

```json
"speech_to_speech": {"engine": "nova-sonic", "model": "amazon.nova-2-5-sonic"}
```

For OpenAI, set `"engine": "openai-realtime"` and `"model": "gpt-realtime-2.1"`.

```python
import asyncio

from ai_api_unified import AIFactory
from ai_api_unified.speech_to_speech import AISpeechSessionConfig

client = AIFactory.get_ai_speech_to_speech_client()


async def talk(microphone, speaker):
    config = AISpeechSessionConfig(
        system_prompt="You are a friendly voice assistant.", voice_id="tiffany"
    )
    async with await client.open_session(config) as session:

        async def stream_microphone():
            async for pcm in microphone:  # 16-bit mono PCM, 16 kHz, ~32 ms chunks
                await session.send_audio(pcm)

        asyncio.create_task(stream_microphone())
        async for event in session.events():
            if event.type == "audio":
                speaker.play(event.audio)  # 16-bit mono PCM at 24 kHz
            elif event.type == "interrupted":
                speaker.clear()  # the user talked over the model
            elif event.type == "transcript" and event.final:
                print(event.role, event.text)
            elif event.type == "tool_call":
                await session.send_tool_result(event.tool_call.id, {"time": "3:15 PM"})
    print(session.usage.usd_cost)
```

- Sessions are async only. `open_session` validates the config against
  `client.capabilities` before connecting (sample rates, voice, tools,
  history, turn detection, context overflow) and raises ValueError for what
  the model lacks.
  A setting you leave unset takes the model's best option.
- Audio at the library boundary is always 16-bit little-endian mono PCM.
  The session config sets the rates: `input_format` (default 16 kHz) and
  `output_format` (default 24 kHz). Any of 8, 16, or 24 kHz works on every
  model. When the model itself takes or speaks other rates
  (`native_input_sample_rates`, `native_output_sample_rates`), the session
  converts the audio; `session.provider_config` shows what the model gets.
- `turn_detection` picks how the user's turn ends: `server` (after a pause),
  `semantic` (the model also judges whether the words sound finished), or
  `manual` (push to talk: call `session.end_user_turn()`). Unset, it takes
  the first of the model's `turn_detection_modes`.
- `session.send_image(data, "image/jpeg")` shows the model a picture
  mid-conversation, on models with `supports_image_input`.
- `context_overflow` picks what happens when the conversation outgrows the
  context window: `truncate` drops the oldest turns, and `error` fails the
  reply and ends the session: `events()` raises the provider's error.
  Unset, it takes the first of the model's `context_overflow_modes`;
  a model with none manages its context itself.
- `events()` yields `audio`, `transcript` (`role`, `text`, `final`),
  `user_speech_started`, `user_speech_ended`, `interrupted`, `tool_call`,
  `turn_end`, and `usage`. A transcript with `final=False` previews the
  model's reply before its audio; `final=True` is what it said.
- `interrupted` means drop any queued playback. It can arrive after
  `turn_end`, because the model's audio arrives faster than it plays and
  playback runs in real time.
- `send_text` types into the spoken conversation; `history` replays earlier
  turns; `turn_detection_sensitivity` (`high`, `medium`, `low`) sets how
  long a pause ends the user's turn.
- Closing the session (or leaving its `async with`) reports one observability
  event and one cost line for the whole session, timed from open to close.
  Speech, text, and image tokens each bill at their own rate, cached input
  at its cached rate, and the user's transcribed speech per minute. The
  line goes to the request-cost scope that was active when the session
  opened, with
  the observability tag `speech_session_id` (`TAG_SPEECH_SESSION_ID`) set to
  `session.session_id`. `close()` is
  safe from any task, including inside the `events()` loop, and returns after
  the report.
- When a provider error ends a session, the library reports a failed call.
  The error holds the session's `usage` and `reported_usd_cost`, so its
  spend still counts.
- On Nova Sonic, a provider refusal (throttling, access denied, a bad
  voice) arrives from `events()` as `AiProviderRequestError`, not from
  `open_session`: Bedrock accepts the connection first. OpenAI refuses an
  unknown model or a bad key in `open_session`.
- When `events()` ends, `session.end_reason` says why: `client`,
  `time_limit`, `idle`, `provider_closed`, or `error`.
- The session reads the provider from the moment it opens and queues events
  for `events()`, so read them as they come; leaving the loop early is safe.
  After the provider ends a session, sends raise
  `AISpeechToSpeechSessionClosedError`.

Amazon Nova Sonic runs in us-east-1, us-west-2, eu-north-1, and
ap-northeast-1 (set `AWS_REGION`), with 16 voices in 10 locales (`tiffany`
and `matthew` speak every language), tool use, typed input, and history.
An account holds 20 sessions per Region at once. Nova ends a session
itself in two cases. Neither is an error: `events()` ends normally, the session
records its usage, and `session.end_reason` says which:

- `time_limit`: at 8 minutes (`max_session_seconds`), even mid-conversation.
- `idle`: after 295 seconds without user speech or typed input
  (`idle_timeout_seconds`). Streaming silence does not keep a session open.

To carry on past either, open a new session with `history`.
`session.end_reason` is otherwise `client` (you closed it), `provider_closed`
(the provider ended it for another reason), or `error` (`events()` raised).
It costs $3.00 per 1M speech tokens in and $12.00 out, and $0.33 and $2.75
per 1M text tokens: about two cents a minute of conversation. The
`bedrock_speech` extra needs Python 3.12 or later.

OpenAI Realtime (`openai-realtime`, with the `openai_speech` extra and
`OPENAI_API_KEY`) runs `gpt-realtime-2.1` by default, with a 128k-token
context (32k on `gpt-realtime-1.5` and `gpt-realtime`). The models hear and
speak 24 kHz, so the session converts 8 and 16 kHz audio. Turn detection
defaults to `semantic`, and the models take images, tools, typed input, and
history. All 10 voices speak every language; `marin` is the default, and
OpenAI recommends `marin` and `cedar`. The session's cost includes
`gpt-transcribe`, which transcribes the user's speech at $0.0045 a minute. A
session ends with `time_limit` at 60 minutes and has no idle limit. A
dropped connection ends the session with an error, since a new connection
would start without the conversation: open a new session with `history`.

`gpt-realtime-2.1` costs $32 per 1M speech tokens in and $64 out, and $4
and $24 per 1M text tokens. Each reply reads the whole conversation as
input again, much of it at the cached rate of $0.40 per 1M.
`gpt-realtime-2.1-mini` costs about a third as much for speech.
OpenAI has deprecated `gpt-realtime-2` (it runs until 2027-06-01) and
`gpt-realtime` in favor of `gpt-realtime-2.1`.

What each model supports, from `client.capabilities`:

| Model | Engine | Native audio rates | Turn detection | Images | Tools | Typed input | History | Session limit | Idle limit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `amazon.nova-2-5-sonic` | `nova-sonic` | 8, 16, 24 kHz in and out | `server` | No | Yes | Yes | Yes | 8 min | 295 s |
| `amazon.nova-2-sonic-v1:0` | `nova-sonic` | 8, 16, 24 kHz in and out | `server` | No | Yes | Yes | Yes | 8 min | 295 s |
| `gpt-realtime-2.1` | `openai-realtime` | 24 kHz in and out | `semantic`, `server`, `manual` | Yes | Yes | Yes | Yes | 60 min | None |
| `gpt-realtime-2.1-mini` | `openai-realtime` | 24 kHz in and out | `semantic`, `server`, `manual` | Yes | Yes | Yes | Yes | 60 min | None |
| `gpt-realtime-1.5` | `openai-realtime` | 24 kHz in and out | `semantic`, `server`, `manual` | Yes | Yes | Yes | Yes | 60 min | None |
| `gpt-realtime-2` | `openai-realtime` | 24 kHz in and out | `semantic`, `server`, `manual` | Yes | Yes | Yes | Yes | 60 min | None |
| `gpt-realtime` | `openai-realtime` | 24 kHz in and out | `semantic`, `server`, `manual` | Yes | Yes | Yes | Yes | 60 min | None |

Talk to it from the command line, through the microphone, or with a recorded
question. Through laptop speakers the model hears its own reply, takes it for
an interruption, and answers its own words in a loop. So by default the
script's microphone sends silence while the model talks and for half a second
after. With headphones, add `--allow-barge-in` to interrupt the model. An app
that plays the reply through speakers needs the same guard.

```bash
poetry run python scripts/try_speech_to_speech.py --mic
poetry run python scripts/try_speech_to_speech.py --mic --engine openai-realtime
poetry run python scripts/try_speech_to_speech.py --wav question.wav --play
poetry run python scripts/try_speech_to_speech.py --list-voices
```
## Classification

A classifier answers one narrow question about a piece of text: which of
your options fits it, whether a condition holds, or where it sits on a
scale. It stands beside completions and embeddings as its own capability,
so you can use it for routing, triage, or moderation without writing a
prompt and parsing an answer. The model router (a later section) is one consumer.

### Quickstart

```python
from ai_api_unified import AIFactory, AIClassificationChoice

client = AIFactory.get_ai_classifier_client()   # classifier.engine from models.json
result = client.classify_choice(
    "My invoice shows two charges for one order.",
    [
        AIClassificationChoice(value="billing", description="Payments, invoices, refunds."),
        AIClassificationChoice(value="technical", description="Errors using the product."),
        AIClassificationChoice(value="other", description="Anything else."),
    ],
    instructions="Which team should handle this message?",
)
print(result.choice, result.confidence, result.usage.input_tokens)
```

Three question types share one result model, `AIClassificationResult`:

| Method | Question | Result fields |
| ------ | -------- | ------------- |
| `classify_choice(text, choices)` | Which option fits? | `choice`, `confidence`, `probabilities` |
| `classify_predicate(text, instructions=...)` | Does the condition hold? | `probability` |
| `classify_score(text, levels)` | Where on the scale, lowest level first? | `score` in [0, 1], `choice` (the level label) |

Every result also has `refused` (the model declined), `usage`,
`token_source`, `provider_engine`, `model_name`, and `latency_ms`. Async
twins (`aclassify_choice` and so on) exist where `capabilities.supports_async`
is True. `capabilities` reports which question types the engine answers,
`max_choices`, `max_input_chars`, and `pricing`.

Before the call, the text goes through the PII middleware when it is
enabled, then is cut to `capabilities.max_input_chars` (6,000 by default)
keeping its head and tail: a label rarely needs more, and the provider
bills every input token.

### Models that can classify

| Engine | How it classifies | Models |
| ------ | ----------------- | ------ |
| `openai-decisions` | OpenAI's Decisions API (`POST /v1/decisions`). Native choice, predicate, and score answers with probabilities. About ten times faster than a chat completion. Bills input tokens only, at $0.10 per 1M. | `gpt-6-luna` |
| `google-gemini-decisions` | Google's Gemini Decisions API (`POST /v1beta/decisions`). Native choice, predicate, and score answers with calibrated probabilities, up to 255 options. Bills input tokens only, at $0.10 per 1M; the Gemini API's free tier covers it too. Needs google-genai 3.2.0 or later, and `GOOGLE_GEMINI_API_KEY` even when `GOOGLE_AUTH_METHOD=service_account`, because Vertex AI does not serve it. | `gemini-decision-1` |
| `jev` | TypeSafe's Jev model through its System One API (`POST https://api.typesafe.ai/v1/systemone`). Choice answers with confidence and probabilities; writes no text. Bills input tokens only, at $0.042 per 1M. Needs `TYPESAFE_API_KEY`; `TYPESAFE_BASE_URL_OVERRIDE` points it elsewhere. Predicate and score questions are not offered yet. | `jev-latest` (default; moves to new versions), `jev-1.14.0`, `jev-1.13.0`. Pin a version where thresholds must stay stable. |
| `openai`, `openai-responses`, `openai-compatible` | Structured output (a one-field enum schema) | Every model the engine lists |
| `claude` | Structured output | Every model the engine lists |
| `google-gemini` | Structured output | Every model the engine lists |
| `bedrock`, `anthropic` | Structured output | Models whose capabilities include `supports_structured_output`. Of the models this README lists for Bedrock, those are Claude, Ergo, DeepSeek V3.2, Qwen, and GLM. Nova and DeepSeek R1 cannot classify there. Bedrock's Claude 4.5 and Opus 4.6 ids can, though the library does not list them. The engine has no default that can classify, so name a model. The first call with a new set of choices can take about 90 seconds; see [AWS's limits](#structured-output-extraction-send_structured_output) |

Through structured output, a predicate answer is a hard yes or no
(`probability` 1.0 or 0.0) and a score is the picked level's position on the
scale; engines with native classification report real probabilities.
Picking an engine without structured output fails at build with
`AiProviderCapabilityUnsupportedError`.

### Cost and metering

Every classification call runs inside the same observability lifecycle as
completions, so with observability on it emits the usual input, output,
error, and cost events, with `operation` set to `classify_choice`,
`classify_predicate`, or `classify_score`. The OpenAI Decisions engine
prices under the registry key `decisions/gpt-6-luna`, since its rates differ
from the model's chat rates; the Gemini Decisions engine prices under
`gemini-decision-1`. When a Decisions response has no `usage` block the
engine estimates input tokens from the request text and reports
`token_source="estimated"`. For a structured-output classifier, the
completions engine it wraps meters the call, and that call has
the tag `classifier_role` (`choice`, `predicate`, or `score`) so a dashboard can
split classifier spend from the engine's other traffic. `token_source` on
the result says where the counts came from: `provider`, `estimated`, or
`none`. A call that could not be metered logs a WARNING with
`ai_classifier_event=classifier_unmetered` on the `ai_api_unified.ai_base`
logger; it is never a silent zero.

### Configuration

| Setting | Meaning |
| ------- | ------- |
| `classifier.engine` (`models.json`) | Engine token. When unset, the factory uses `openai-decisions` if `OPENAI_API_KEY` is set, and raises otherwise. |
| `classifier.model` | Model override; blank falls back to `completions.model` for structured-output engines, then the engine's default (`gpt-6-luna` for `openai-decisions`, `gemini-decision-1` for `google-gemini-decisions`). |
| `AIFactory.get_ai_classifier_client(classifier_engine=, model_name=, base_url=)` | Arguments override the settings. |

Exports: `AIBaseClassifier`, `AIClassifierCapabilitiesBase`,
`AIClassificationChoice`, `AIClassificationLevel`, `AIClassificationResult`.

## Model fallback

A fallback chain keeps completions flowing when a model cannot serve a
request. You list the models to try, in order; the factory returns a client
with the same interface as a single engine; and a request that fails on one
candidate because that model is overloaded, rate limited, or out of quota is
retried on the next. The candidates can be on the same provider
(`claude-opus-5` then `claude-sonnet-5`) or on different ones
(`claude` then `openai` then `google-gemini`).

### Why it exists

Provider incidents, per-minute rate limits, and exhausted monthly quotas all
look the same to an application: a request that raises. Before this feature
you caught `AiProviderRequestError`, built a second client, and re-sent the
request by hand, in every code path. The chain moves that logic into the
client, and it uses the classification every engine already puts on the
error (`fallback_reason`, see
[Retry policy and typed request errors](#retry-policy-and-typed-request-errors))
so it acts only on failures another model could serve.

### Setting up a chain

From `models.json`, which is the usual way:

```json
"completions": {
  "engine": "claude",
  "model": "claude-opus-5",
  "fallbacks": ["openai:gpt-5.6-luna", "google-gemini:gemini-3.8-flash"],
  "fallback_on": "unavailable,rate_limited,quota_exhausted,auth_rejected"
}
```

`fallbacks` lists the `engine:model` pairs to try, in order, after the
primary fails; `fallback_on` names the failures that trigger a move (the
value above is the default).

Or in code, which overrides the settings:

```python
from ai_api_unified import AIFactory, AIFallbackCandidate, AiFallbackReason

client = AIFactory.get_ai_completions_client(
    completions_engine="claude",
    model_name="claude-opus-5",
    fallbacks=[
        ("openai", "gpt-5.6-luna"),
        AIFallbackCandidate(engine="google-gemini", model="gemini-3.8-flash"),
    ],
    fallback_on={AiFallbackReason.UNAVAILABLE, AiFallbackReason.QUOTA_EXHAUSTED},
)
```

Rules for the chain:

- The split in each `fallbacks` entry is on the first colon only, so Bedrock
  ids keep theirs: `bedrock:amazon.nova-lite-v1:0`. A pair with no model
  (`google-gemini`) uses that engine's default model.
- Each fallback engine needs its own credentials and optional extra, exactly
  as it would if it were the primary.
- The factory checks every fallback engine token against the provider
  registry when it builds the client, so a typo fails at startup, long
  before any outage. The [configured-model check](#configured-model-check)
  then probes each fallback model with its engine's credentials and prunes,
  with a WARNING, any that does not exist or cannot be reached (no key,
  rejected key, extra not installed).
- Passing `fallbacks=[]` in code turns the chain off even when the setting
  is present.

### What happens on a request

1. The request goes to the primary, unless the primary is resting after a
   recent failure (see [Cooldowns](#cooldowns)); it then starts at the
   first candidate that is not resting. The engine's own retry schedule
   runs first, so a rate limit fails over only after backoff runs out.
2. If the engine raises `AiProviderRequestError` with a `fallback_reason` in
   the configured set, the client logs a warning naming both candidates and
   the reason, benches the failed candidate, and sends the request to the
   next candidate.
3. The client builds a fallback the first time a request needs it. The
   configured-model check has already pruned fallbacks that are missing or
   unreachable, so a build failure here is rare (an unsupported option,
   for example). A key revoked after startup fails the request instead,
   as `AUTH_REJECTED` (see step 5). When a build fails, the client logs it
   once and skips that candidate for the rest of the process, so it never
   blocks the rest of the chain.
4. The client skips, with a warning, a fallback that lacks a capability the
   call needs (structured output, tool use, async, streaming).
5. After a `QUOTA_EXHAUSTED` or `AUTH_REJECTED` failure, the client skips
   the call's later candidates on the same account (same engine and
   `base_url`), with a warning, since they would fail the same way. Gemini
   quotas and Bedrock `ServiceQuotaExceededException` / `AccessDeniedException`
   apply to one model, so after those the client still tries the account's other models.
6. When every candidate has failed, the client raises the last failure.

| Reason | Fails over by default | Typical causes |
| ------ | --------------------- | -------------- |
| `UNAVAILABLE` | yes | 5xx, Anthropic 529 overloaded, Bedrock `ServiceUnavailableException`, a failed connection |
| `RATE_LIMITED` | yes | 429 after the engine's backoff is exhausted |
| `QUOTA_EXHAUSTED` | yes | OpenAI `insufficient_quota`, Anthropic low credit balance or workspace spend cap, Bedrock `ServiceQuotaExceededException`, a Gemini daily quota |
| `AUTH_REJECTED` | yes | 401/403, a revoked or invalid API key, a disabled organization, expired AWS credentials |
| `MODEL_UNAVAILABLE` | no | 404, an unknown or retired model id, a model not offered in the region |
| `TIMEOUT` | no | the call's `request_timeout_seconds` passed with no answer |
| `INVALID_OUTPUT` | no | a structured answer that is not valid JSON, not a JSON object, or fails the response model (`StructuredOutputValidationError`) |
| `RUN_FAILED` | no | a harness run that ended without finishing its task: an error, or a turn or time limit |
| `None` | never | a safety refusal, request validation before any call |

`MODEL_UNAVAILABLE` is off by default because an unknown model id usually
means a configuration typo, and a working fallback would hide it. Turn it on
with `fallback_on` when you want an unknown or
retired model to fail over.

`TIMEOUT` is off by default because the deadline is yours, and a failover
adds the next candidate's wait on top of it. Turn it on to treat a provider
that hangs under load as an outage. It only helps with a short deadline:
set `request_timeout_seconds` on the call and `retry_policy="none"`, since
the Anthropic and OpenAI SDKs default to a 600-second timeout and retry a
timeout twice before the error reaches the fallback layer. The worst case
for one call is then the sum of the deadlines across the chain. On Bedrock
the deadline becomes the botocore `read_timeout` of a runtime client built
for that timeout.

`QUOTA_EXHAUSTED` and `AUTH_REJECTED` are usually account-level failures:
every model on that provider's account fails the same way; the client skips
the account's other candidates (step 5), so a chain needs a candidate on a
different provider to recover from them. `AiProviderRequestError.account_wide`
reports which case a given error is. A rejected key is
often a configuration error too; the `failover` and `served_by_fallback` log
events (below) record it while traffic keeps flowing. Remove
`auth_rejected` from `fallback_on` to make it fail loudly instead.

`INVALID_OUTPUT` is off by default because the provider billed the bad answer, and
failing over buys a second billed answer on another model: a spending
decision. The error is `StructuredOutputValidationError`, a `ValueError` (so
existing handlers keep working) that carries the discarded answer's `usage`,
`raw_text`, and `finish_reason`. Turn the reason on to let the chain try the
next model, and the router escalate, on bad output; each discarded answer
then shows on the request's cost report as a wasted line item (see
"Per-request cost").

`RUN_FAILED` is off by default for the same reason: the run was paid for,
and the next candidate is a second paid run. Turn it on to let the chain
try the next candidate, and the router escalate, when a harness run fails.

A safety refusal is never a trigger: retrying a
refused request on another model is a policy decision, not a reliability one,
and it belongs in your code if you want it.

### Cooldowns

Without a cooldown, every request starts at the primary. During an outage
each request then waits through the primary's retry backoff and sends one
more doomed request before failing over. A cooldown remembers the failure:

1. A request fails on the primary with a trigger reason and fails over.
   The primary now rests for a period that depends on the reason.
2. Requests during the rest skip the primary and start at the next
   candidate. No backoff, no wasted request.
3. When the rest ends, the primary is back in its place, and the next
   request tries it. If it serves, its cooldown is over
   (`candidate_recovered`); if it fails, it rests again.

| Reason | Default rest |
| ------ | ------------ |
| `UNAVAILABLE`, `RATE_LIMITED`, `TIMEOUT` | 30 seconds |
| `QUOTA_EXHAUSTED`, `MODEL_UNAVAILABLE` | 5 minutes |
| `AUTH_REJECTED` | 1 hour, or until the engine's key or base URL changes |
| `INVALID_OUTPUT` | none: a bad answer says nothing about the model's health |
| `RUN_FAILED` | none: one hard task says nothing about the candidate's health |

Only reasons in `fallback_on` bench a candidate. An account-wide failure
(`QUOTA_EXHAUSTED` or `AUTH_REJECTED`, unless the engine marks it per-model)
benches every candidate on that account. Any candidate can rest, not only
the primary.

A resting candidate moves to the end of the order; it is not removed. If
every other candidate fails, the resting one is still tried, so a cooldown
never fails a request that would have been served without one. When every
candidate is resting, the chain's own order is used.

Cooldowns are per process and shared by every chain and router tier in it,
so a model benched by one chain is benched for all. A rotated key ends the
cooldowns on that engine: each bench records a one-way fingerprint of the
engine's credential settings (the same one the
[configured-model check](#configured-model-check) uses), and a bench taken
with other credentials is dropped. `AiCandidateCooldowns.reset()` ends every
cooldown at once.

Set the rest per reason, or turn cooldowns off, in `models.json`:

```json
"completions": {
  "fallbacks": ["claude:claude-sonnet-5"],
  "cooldown": {"enabled": true, "seconds": {"rate_limited": 10, "quota_exhausted": 600}}
}
```

`"cooldown": false` restores the earlier behavior: every request starts at
the primary. The factory takes the same values as `cooldown=`.

### Provider outage at startup

A primary whose provider is down when the process starts does not stop the
client. The [configured-model check](#configured-model-check) reports a
timeout, 5xx, or refused connection as `error` and keeps the model, and no
engine needs its provider to be up to be built. (The Gemini engine checks
its model while it is built; a 5xx, 429, timeout, or refused connection
there logs a WARNING and the build goes on.) The first request then fails
over and benches the primary, later requests start on the fallback, and
the primary is tried again each time its rest ends. The fallback is never
promoted for the life of the process.

A configuration error still stops the build: a missing or rejected key, a
missing extra, or a model the provider does not serve.

### Seeing which model answered

Every failover is logged, on the logger
`ai_api_unified.completions.ai_fallback_completions`, and each record carries
an `ai_fallback_event` field plus the candidates and reason involved, so a
log processor can count and alert on them without parsing the message:

| Level | `ai_fallback_event` | When |
| ----- | ------------------- | ---- |
| ERROR | `failover` | A candidate failed with a trigger reason and the request is moving to the next one. Fields: `operation`, `fallback_from`, `fallback_to`, `fallback_reason`, `status_code`. |
| WARNING | `served_by_fallback` | A fallback answered a request the primary could not. Once per request that moved. Fields: `operation`, `fallback_from`, `fallback_to`, `fallback_reason`. |
| ERROR | `chain_exhausted` | Every candidate failed; the last error is about to be raised. |
| ERROR | `candidate_unbuildable` | A fallback could not be constructed and is out of the chain for this process. |
| ERROR | `candidate_rejected_history` | On a family-bound turn, a sibling failed with no trigger reason, so it likely rejected the history. The failure that moved the call is about to be raised with this one as its cause. Fields: `operation`, `fallback_candidate`, `status_code`. |
| WARNING | `candidate_skipped` | A fallback lacks a capability the call needs, or its account already failed the call with `QUOTA_EXHAUSTED` or `AUTH_REJECTED`. |
| WARNING | `candidate_cooldown` | A candidate failed with a trigger reason and rests. Fields: `fallback_candidate`, `fallback_reason`, `cooldown_seconds`, `account_wide`. |
| INFO | `candidate_recovered` | A candidate that had rested served a request; its cooldown is over. |
| DEBUG | `candidate_resting` | A request is trying resting candidates last. Field: `fallback_resting`. |

The messages start with `FALLBACK`, `FALLBACK SERVED`, or `FALLBACK
EXHAUSTED`, so they stand out in plain log output too. A request the primary
serves logs nothing. In code:

```python
turn = client.send_conversation("system", messages, tools=tools)
turn.provider_engine, turn.model_name     # the candidate that served the turn

result = client.send_structured_output(prompt, response_model=Report)
result.provider_engine, result.model_name

text = client.send_prompt("...")
client.last_route                          # AIFallbackCandidate for the last call
client.last_route.label                    # "openai:gpt-5.6-luna"
```

Cost follows the route with no extra configuration: each engine emits its own
observability and cost events, so a call served by a fallback is billed to
that engine and model. `client.compute_completion_cost(...)` and
`price_per_1k_tokens()` price at the candidate that served the most recent
call. `client.capabilities` reports the primary's capabilities.

### Conversations, streaming, and batches

The engines shape their requests differently, and three consequences follow.

**Conversations fail over freely on the first turn, then only within a
family.** A history that holds engine-shaped entries (replayed
`raw_content`, tool results) cannot be sent to another engine family: Gemini
cannot read Claude's tool blocks. While the history is plain user,
assistant, and system text, a turn can fail over to any candidate. After
that the client reads which family shaped the history, sends the turn to
the first candidate of that family, and on a trigger failure tries the
family's later candidates in chain order. With the chain `claude:opus,
claude:sonnet, google-gemini:flash`, a 529 from Opus after a tool call goes
to Sonnet; Gemini is left out of that turn. The reason set and the
same-account skip apply as on any call. The next turn starts again at the
family's first candidate. Because the history decides the routing, one
client can serve conversations on different engines at the same time.

A family shares a request format. A sibling may still reject a block only
the model that produced it can read (a signed thinking block, a reasoning
item bound to one model).
When that happens the client raises the failure that moved the call, with
the sibling's rejection chained as its `__cause__`, and logs
`candidate_rejected_history`.

```python
messages = [{"role": "user", "content": "Summarize ticket VL-123."}]
turn = client.send_conversation("You are a support agent.", messages, tools=tools)
client.extend_messages_with_turn(messages, turn)          # shape of the engine that answered
for call in turn.tool_calls:
    messages.append(
        client.build_tool_result_message(
            tool_call_id=call.id,
            result=run_tool(call),
            messages=messages,                             # lets it match the history's shape
        )
    )
turn = client.send_conversation("You are a support agent.", messages, tools=tools)
```

Pass `messages=` to `build_tool_result_message` whenever one client serves
more than one conversation; without it the result takes the shape of the
engine that served the most recent call.

**Streams fail over only before the first chunk.** Once a candidate has
yielded output the caller already holds partial text, so a later error
propagates instead of restarting on another model.

**Batches and token counts always use the primary.** Batch jobs are
provider-specific, and token counts are model-specific.

### Per-call control

`provider_options={"fallback": "none"}` keeps one request on the primary,
for a call where a different model would be the wrong answer even during an
outage. The client removes the key before the options reach an engine, so
the same call works on a plain engine client too.

The prompt cache hint (`AIPromptCacheHint`) is provider-neutral and carries
across the chain.

### Configuration reference

| Setting | Meaning |
| ------- | ------- |
| `completions.fallbacks` (`models.json`) | Ordered `engine:model` pairs tried after the primary fails. Empty or absent means no chain. |
| `completions.fallback_on` | `AiFallbackReason` values (a list, or comma-separated) that trigger a move. Default `unavailable,rate_limited,quota_exhausted,auth_rejected`. |
| `fallbacks=` (factory argument) | Same as the setting, as `(engine, model)` tuples or `AIFallbackCandidate` objects; overrides the setting. `[]` turns the chain off. |
| `fallback_on=` (factory argument) | Same as the setting, as reasons or their values; overrides the setting. |
| `completions.cooldown` | `true` (default), `false`, or `{"enabled": ..., "seconds": {"<reason>": <seconds>}}`; see [Cooldowns](#cooldowns). Applies to the chain and to every router tier. |
| `cooldown=` (factory argument) | Same as the setting, or an `AIFallbackCooldownPolicy`; overrides the setting. |

Exports: `AiFallbackCompletions`, `AIFallbackCandidate`,
`DEFAULT_FALLBACK_REASONS`, `AiFallbackReason`, `AIFallbackCooldownPolicy`,
`AiCandidateCooldowns`.

### Testing a chain against live providers

A live test runs Claude as the primary with an unknown model id and OpenAI
as the fallback, so a real 404 drives a real second request. It also covers
a healthy primary that never builds its fallback and a first conversation
turn that fails over:

```bash
poetry run pytest -m nonmock tests/test_model_fallback_nonmock.py -q
```

It needs `ANTHROPIC_API_KEY` and `OPENAI_API_KEY` in `.env` and skips without
them.

A second live test points a Gemini primary at a closed local port, so its
connection is refused the way a down provider's is, with a Claude fallback.
It proves the client starts, the first request is served by Claude and
benches Gemini, and the next request goes to Claude without trying Gemini:

```bash
poetry run pytest -m nonmock tests/test_fallback_cooldown_nonmock.py -q -s
```

It needs `GOOGLE_GEMINI_API_KEY` and `ANTHROPIC_API_KEY`.

## Model routing

A router sends each request to a tier of models that matches how demanding
the request is. A cheap classifier reads the latest user message, places it
in one of your tiers (easy, medium, hard, or names of your own), and the
request runs on that tier's model chain. A trivial question stops costing
flagship rates; a hard one still gets the strongest model.

### Why it exists

One configured model serves every prompt, whatever its difficulty. Routing
by complexity lowers cost and latency on the easy majority without giving
up quality on the hard minority, and it does so in the library, so an
application changes nothing but configuration.

### Setting up a router

Write the tiers as JSON, ascending capability. Each tier lists an ordered
`engine:model` chain: the first entry is the tier's primary and the rest
are its fallback chain. Tiers named `easy`, `medium`, and `hard` have
built-in descriptions; any other name needs a `description` the classifier
can read.

```json
{
  "tiers": [
    {"name": "easy",   "models": ["openai:gpt-4.1-mini", "google-gemini:gemini-2.5-flash-lite"]},
    {"name": "medium", "models": ["claude:claude-sonnet-5", "openai:gpt-5.6-luna"]},
    {"name": "hard",   "description": "Multi-step reasoning, long synthesis, cross-file code, or anything where a wrong answer is costly.",
                       "models": ["claude:claude-opus-5-5"]}
  ],
  "classifier": {"engine": "openai-decisions", "model": "gpt-6-luna", "timeout_seconds": 5},
  "default_tier": "medium",
  "on_exhausted": "escalate"
}
```

Put it in the `router` section of `models.json`, keep `completions.engine`
and `completions.model` as they are, and call the factory as usual:

```python
client = AIFactory.get_ai_completions_client()      # an AiRouterCompletions
print(client.send_prompt("What is 2 + 2?"))          # routed to the easy tier
print(client.last_tier, client.last_decision)
```

In code, pass `router=AIRouterConfig(...)` instead. The configured
completions LLM, with its `completions.fallbacks` chain, is the **default
route**: where calls go when no classifier is available, when the
classifier fails, or when `default_tier` is unset.

### The classifier

The router uses a classification engine (see Classification). Resolution
order: the router's own `classifier` entry, then the top-level
`classifier` section of `models.json`, then `openai-decisions` when
`OPENAI_API_KEY` is set. Set either to `none` to route without a classifier. The
configured-model check probes the classifier model with the tiers; if it
is missing or unreachable, or the classifier cannot be built, the router
logs `classifier_unavailable` once and degrades to the default route, and
never raises at startup.

The classifier reads the latest user message only, cut to the engine's
`max_input_chars`. The system prompt is left out: it is long, constant,
and carries no complexity signal. The tier descriptions carry the policy,
and `classifier.instructions` prepends your own guidance.

When the classifier is unsure, set `classifier.min_confidence` (0 to 1):
a pick whose confidence is below it goes one tier up (method
`low_confidence`). A wrong pick toward the stronger tier costs money; one
toward the weaker tier costs a worse answer, so an unsure call takes the
stronger tier. A classifier that reports no confidence (the
structured-output classifier) keeps its pick, and a pick already on the
top tier stays there. `openai-decisions`, `google-gemini-decisions`, and
`jev` report one.

The classifier's input and time are capped (`max_input_chars`,
`timeout_seconds`), and its cost lands on the request ledger as
`classifier_usd_cost`. At startup the router also compares prices: when
the classifier's input rate is at or above the cheapest tier primary's,
it logs `classifier_costly` once, since classifying then costs about as
much as sending every request to that tier. A per-call check is not
possible: the routed call's cost is only known after it returns.

#### Classifier fallbacks

`classifier.fallbacks` lists classifiers to try, in order, when the one
before gives no tier, so routing keeps working through one provider's
outage:

```json
"classifier": {
  "engine": "openai-decisions",
  "fallbacks": [
    {"engine": "claude", "model": "claude-haiku-5-5"},
    {"engine": "google-gemini", "model": "gemini-3.8-flash", "timeout_seconds": 3}
  ]
}
```

- **When the next one runs:** the classifier before it raised, timed out,
  refused, or named no known tier. Those are the cases that otherwise send
  a request to the default route. An answer below `min_confidence` is still
  an answer: it goes one tier up, as without fallbacks.
- **When none gives a tier,** the request goes to `default_tier` (method
  `default`).
- **Settings per fallback:** `engine` (required), `model`, `base_url`,
  `timeout_seconds` and `min_confidence`. An unset timeout or threshold
  takes the main classifier's. `model` is required except on
  `openai-decisions`, `google-gemini-decisions`, and `jev`, which have
  defaults of their own: the other engines classify through a completions
  model.
- **Turned off with the classifier:** `engine: "none"` (or
  `COMPLETIONS_ROUTER_CLASSIFIER=none`) builds no fallbacks either.
- **One provider each.** A fallback on the same provider as the main
  classifier, or as a fallback before it, is refused when the config loads,
  since one outage would stop both. `claude` and the Bedrock `anthropic`
  engine count as different providers.
- **Building:** a fallback is left out with a warning when the allow/deny
  list denies it, the configured-model check finds it missing or
  unreachable (`strict` mode raises), it is on the same provider as the
  main classifier that actually runs (after an override or the factory's
  own resolution), or it cannot be built (no key, missing extra). The rest
  still run.
- **What it records:** `AIRouteDecision.classifier` and the `routed` log
  name the classifier that picked the tier, as `engine:model`, and are
  `None` when none did. `classifier_usd` sums every attempt. Each failure
  logs `classifier_failed` with the next classifier it passes to.

The top-level `classifier` section of `models.json` takes the same
`fallbacks` list. Without `fallbacks` the router behaves as before.

### Thinking per tier

Each tier may set its own `thinking` level (see
[Thinking levels](#thinking-levels)); a tier without one uses the
router's level (`completions.thinking`, the factory's `thinking=`, or
`client.thinking_level`). A per-call level still wins.

```json
"tiers": [
  {"name": "easy", "models": ["claude:claude-haiku-4-5"], "thinking": "off"},
  {"name": "hard", "models": ["claude:claude-opus-5-5"],  "thinking": "high"}
]
```

### Follow-up turns

A plain conversation (no tool calls) is classified on each turn by
default (`followup: "reclassify"`): a cheap follow-up such as "summarize
that" may go to a cheaper tier, which is what routing is for. Two ways
keep a conversation from dropping:

- `provider_options={"route_floor": "medium"}` on a structured-output or
  conversation call: the classifier's pick (or the default route) is
  raised to at least that tier (method `floor`). A shared client serving
  many conversations passes each conversation's floor this way, for
  example the `client.last_tier` it recorded for that conversation.
- `"followup": "ratchet"` in the router config: a turn whose history
  already holds an assistant turn never goes below the tier that served
  this client's previous call. The library has no conversation id, so
  this is exact only with one client per conversation.

An override (`route`) and a tool-shaped history (method `pinned`) are
never moved by a floor.

### What happens on a request

1. A per-call `route` option or `for_tier()` pins the tier (method
   `override`).
2. A history that already holds engine-shaped entries (tool turns) skips
   the classifier and stays in a tier whose engines share that family,
   preferring the tier that served the previous turn (method `pinned`).
3. Otherwise the classifier names a tier (method `classifier`), one tier
   up when its confidence is below `min_confidence` (method
   `low_confidence`). No classifier, an error, a refusal, or an unknown
   tier name routes to `default_tier` or the default route (method
   `default`) and logs `classifier_failed`. A `route_floor`, or the
   follow-up ratchet, then raises the pick to the floor (method `floor`).
4. The call runs on the tier's chain, which fails over inside the tier as
   any chain does, cooldowns included: a tier model resting after a
   failure is tried last ([Cooldowns](#cooldowns)).
5. If the chain runs out of candidates on a trigger reason
   (`fallback_on`), the router escalates to the next tier up and logs
   `tier_exhausted`; with `on_exhausted: raise`, on a non-trigger error, or
   on the top tier, the error propagates. With `on_exhausted: any`, once
   no tier above can serve, the router moves down instead: the tiers
   below the pick, nearest first, each logged as `tier_exhausted`
   (`direction: down`) plus a `tier_descended` WARNING, since the answer
   may be weaker than the classifier asked for. The default stays
   `escalate`: a request the classifier called hard should fail visibly
   rather than be answered by a weaker model without anyone asking for
   that. Tier models that are missing or
   unreachable were pruned at startup by the configured-model check; if a
   tier's primary still cannot be built, the router logs
   `tier_unbuildable` once and skips the tier the same way.

### Seeing where a request went

Every call logs a `routed` record at INFO before it runs, on the logger
`ai_api_unified.completions.ai_router_completions`, with an
`ai_router_event` field so a log processor can count and alert without
parsing the message:

| Level | `ai_router_event` | When |
| ----- | ----------------- | ---- |
| INFO | `routed` | Every call. Fields: `route_id`, `tier`, `tier_index`, `method`, `operation`, `classifier_engine`, `classifier_model`, `confidence`, `probabilities`, `classifier_latency_ms`, `classifier_input_tokens`, `classifier_token_source`, `classifier_usd_cost`, `caller_id`, `session_id`, `workflow_id`. |
| WARNING | `classifier_unavailable` | Once at build: no classifier, with `reason` and `routed_to`. |
| WARNING | `classifier_failed` | The classifier raised, refused, or named no tier; the call went to `routed_to`. Fields: `error`, `fallback_reason`, `latency_ms`. |
| ERROR | `tier_exhausted` | A tier's chain ran out of candidates on a trigger reason; `escalate_to` names the next tier, `direction` is `up` or `down`. |
| WARNING | `tier_descended` | With `on_exhausted: any`, the call is moving below the classifier's pick. Fields: `tier`, `descend_to`, `fallback_reason`. |
| WARNING | `classifier_costly` | Once at build: the classifier's input rate is at or above the cheapest tier primary's. Fields: `classifier_model`, `classifier_input_per_1m`, `cheapest_tier`, `cheapest_tier_input_per_1m`. |
| ERROR | `tier_unbuildable` | A tier's primary could not be built; the tier is out for this process. |

The router also pushes `route_id`, `route_tier`, and `route_method` onto
the observability context around the downstream call, so the engine's own
input, output, and cost events carry them as `tag_route_tier` and so on:
cost by tier needs no extra work. The classifier call itself carries
`tag_router_role=classifier`.

### Per-call control

- `provider_options={"route": "hard"}` pins one structured-output or
  conversation call to a tier; `"default"` pins it to the default route.
  `provider_options={"route_floor": "medium"}` sets a minimum tier
  instead (see Follow-up turns), and `{"route_ceiling": "medium"}` a
  maximum: a pick above it is lowered to it (method `ceiling`), and a
  failed tier never escalates past it. The ceiling wins over the
  follow-up ratchet; a `route_floor` above it raises `ValueError`, and a
  `route` override is not moved. The router removes all three keys before
  options reach the engine.
- `client.for_tier("hard")` returns that tier's chain client, for
  `send_prompt` and streaming, which take no `provider_options`.
- `client.last_tier`, `client.last_decision`, and `client.last_route_client`
  report the most recent call.

### Route preview

`client.preview_route(...)` answers "where would this request go, and what
would it cost?" without sending it to the answering model:

```python
preview = client.preview_route(prompt, max_response_tokens=2000)
preview.tier, preview.method, preview.confidence   # "hard", "classifier", 0.96
preview.engine, preview.model, preview.thinking    # "claude", "claude-opus-5-5", medium
preview.input_tokens, preview.input_token_source   # 26, "estimated"
preview.usd_input, preview.usd_max                 # input cost; input plus a full 2000-token answer
preview.classifier_usd                             # what classifying cost
```

- A router picks the tier exactly as a call would: the classifier,
  `min_confidence`, `route`, `route_floor`, and `route_ceiling` in
  `provider_options`, the
  follow-up ratchet, and a pinned tool history. The classifier call is real
  and billed, and its cost is on the preview. Nothing is logged as routed.
- A fallback chain previews the candidate it would try first: the primary,
  or the first candidate that is not resting after a recent failure.
- A plain engine previews itself (method `direct`).
- Input tokens are estimated locally (characters / 4, over the system
  prompt, prompt, and message text). `bool_count_tokens=True` asks the
  provider's free token count instead where the engine supports it.
- `usd_max` is the input cost plus `max_response_tokens` (the engine's
  default when omitted) at the output rate, thinking included: the most
  the first attempt should cost. Fallbacks and escalations, if they
  happen, add to it. An unpriced model has no cost estimate.

### Route classification

`client.classify_route(...)` (and `aclassify_route`) answers "which tier,
and which models, in what order?" and stops there. It picks the tier
exactly as a call would, and builds and calls none of the tier's
candidates:

```python
decision = client.classify_route(prompt, provider_options={"route_floor": "standard"})
decision.tier, decision.method, decision.confidence   # "complex", "classifier", 0.91
decision.thinking                                     # the tier's thinking level
decision.candidates                                   # the tier's AIFallbackCandidates, in order
decision.classifier_usd                               # what classifying cost
```

When the caller runs the candidates itself, build a router that does
nothing else:

```python
from ai_api_unified import AIFactory

router = AIFactory.get_route_classifier()   # `router` in models.json
decision = await router.aclassify_route(task_text, provider_options={"route_floor": "complex"})
for candidate in decision.candidates:
    ...   # run candidate.engine / candidate.model your own way
```

- `AiRouteClassifier` answers no completions call. Its tier candidates are
  never built or probed, so they skip the engine-token check and the
  configured-model check, and may name engines the library does not have.
  The meta-harness lists `harness:<harness profile>/<provider>:<model>`
  candidates and runs each as a coding run.
- The classifier is resolved as for `get_ai_completions_client`, and a
  classifier the allow/deny lists deny is left out.
- **Per-caller keys** (from 3.45.0): `get_route_classifier(router=...,
  api_keys={...}, credential_id="user-42:v3")`, and optionally `config=`,
  build the main classifier and every classifier fallback on the caller's
  keys, never the environment's (see
  [Per-caller keys and documents](#per-caller-keys-and-documents)). A
  fallback whose provider has no key is left out with a warning; a main
  classifier without one leaves every request on `default_tier`.
- There is no default chain, so the config must name `default_tier`, and
  `route: "default"` raises.

### Pinning a model for one call

`model=` on `send_prompt_with_result` (and its async twin) names the model
for one call; on `send_conversation` and `send_structured_output` (and
their async twins) the reserved `provider_options["model"]` does the same:

```python
result = client.send_prompt_with_result(prompt, model="claude:claude-opus-5-5")
result.model_pin                           # "claude:claude-opus-5-5"
result.route_method                        # "model_pin"

turn = client.send_conversation(
    system_prompt, messages, provider_options={"model": "openai:gpt-5.4"}
)
```

The call skips routing (no classifier, no tier pick, and no `route`,
`route_floor`, or `route_ceiling` option) and keeps everything else: fallback, metering,
logging, and redaction. The `model` key is removed before the request
reaches the provider.

- Name the model as `engine:model`, or as a bare model id that the
  configuration already uses. Bedrock ids keep their colons
  (`bedrock:amazon.nova-pro-v1:0`).
- On a fallback chain the call starts on the pinned model, then tries the
  chain's own candidates in order. A model outside the chain is built on
  first use and kept for later pins; unpinned calls never use it.
- On a router the call runs on the chain of the tier that holds the pinned
  model, else on the default chain, and never escalates to another tier.
- On a single configured model, the pinned model falls back to the
  configured one.
- The models.json allow/deny policy applies; a denied model raises
  `ValueError`. A pinned model that cannot be built raises instead of
  moving silently to another model.

Operators can find every pinned call: it logs one `MODEL PIN` line
(`ai_route_event: "model_pin"`), and its events and request cost report
carry the tags `model_pin` (the engine:model) and `route_method`
(`model_pin`). A routed call's `ROUTED` line shows method `model_pin`.

### Configuration reference

| Setting | Meaning |
| ------- | ------- |
| `router` (`models.json`) | `tiers` (each with optional `description`, `fallback_on`, `thinking`), optional `classifier`, `default_tier`, `on_exhausted` (`escalate`, `any`, `raise`), `followup` (`reclassify`, `ratchet`), `fallback_on`. |
| `router.classifier` | `engine`, `model`, `base_url`, `timeout_seconds`, `instructions`, `min_confidence`. |
| `classifier` (`models.json`) | The classifier the router uses when its own `classifier` entry is absent, `min_confidence` included; `{"engine": "none"}` routes without one. |
| `AIFactory.get_ai_completions_client(router=AIRouterConfig(...))` | Code-first configuration; overrides the setting. |

Exports: `AiRouterCompletions`, `AIRouterConfig`, `AIRouterTier`,
`AIRouterClassifierConfig`, `load_router_config`.

## Configured-model check

Every model the completions client may call is checked before the client
is returned: the completions LLM, each fallback, each router tier
candidate, and the router's classifier. The check asks two questions:
does the provider serve this model, and can this process reach it with
the credentials the engine will use? A typo, a retired id, a model not
offered in your region, or a fallback whose key is missing then shows up
at startup, not in the middle of a failover.

### When it runs

- On every `AIFactory.get_ai_completions_client()` call, with or without
  a chain or router. The check covers a lone primary too.
- The library probes each model at most once per process for a given engine,
  model id, base URL, and credentials. Later factory calls reuse the
  result and make no network call. A probe runs again only when one of
  those four changes: an edited `models.json` that names a new model or
  base URL, or a rotated key. Credentials enter the memo key as a
  one-way hash of the settings the probe reads (for example
  `ANTHROPIC_API_KEY` and `providers.anthropic.base_url`); the key itself
  is never stored. AWS credentials from an instance role or an SSO cache
  are not in the hash; set `AWS_PROFILE` or the key variables when you
  need a rotation to force a recheck, or call
  `AiModelChecker.reset_cache()`.
- A probe that failed for a transient reason (timeout, 5xx, dropped
  connection) is not cached, so the next factory call probes that model
  again.
- The library reloads `models.json` itself when its modification time changes.
- On `get_ai_embedding_client()`, `get_ai_images_client()`,
  `get_ai_video_client()`, `get_ai_speech_to_speech_client()`, and
  `get_ai_voice_client()` on the `openai` engine, the
  factory checks the configured model the same way, with the probe of the
  same provider (OpenAI, Gemini, or Bedrock, which also serves Titan, Nova
  Canvas, Nova Reel, and Nova Sonic). That model is the only one the
  client has, so a missing model raises `ValueError` naming the setting
  (`embeddings.model`, `images.model`, `videos.model`,
  `speech_to_speech.model`, `voice.model`) and an unreachable one raises
  `AiModelUnreachableError`, in every mode but `off`. Voyage embeddings,
  an engine's default model (no model set), the other voice engines, and a
  voice client given its own `base_url` are not probed.

### What it does

- One free metadata call per model, never a completion: OpenAI
  `models.retrieve`, Anthropic `models.retrieve`, Gemini `models.get` on
  the raw id, Bedrock `get_foundation_model` (or `get_inference_profile`
  for `us.`, `eu.`, `apac.`, and `global.` ids) in the configured AWS region, an
  OpenAI-compatible server's `/models` list, and each Decisions API's fixed
  model set (OpenAI and Gemini). Calls run in parallel, so startup pays one
  round trip.
- Each model gets one status:

| Status | Meaning | Effect |
| ------ | ------- | ------ |
| `available` | The provider returned the model's metadata. | Kept. |
| `missing` | The provider has no such model (404, or an id outside a fixed catalog). | Pruned, WARNING. |
| `unreachable` | The engine cannot call the model. It has no key, no AWS credentials, or no base URL for an OpenAI-compatible server, or its extra is not installed. Or the provider rejected the key as invalid: 401, Gemini `API_KEY_INVALID`, or Bedrock `UnrecognizedClient` / `InvalidSignature` / `ExpiredToken`. | Pruned, WARNING. |
| `unverifiable` | The probe cannot ask, but nothing says the call would fail. This covers the engine default model (no id configured), Vertex auth, and a server without a model catalog. It also covers a permission denial (403, Bedrock `AccessDenied`) that may apply only to the catalog call. | Kept, INFO. |
| `error` | The probe failed for another reason (timeout, 5xx, network). | Kept, WARNING; not cached. |

- A pruned fallback leaves the chain: `configured model openai:gpt-nope
  is not available and will be ignored`, or `configured model
  claude:claude-haiku-4-5 cannot be reached and will be ignored`. A
  pruned tier candidate leaves its tier, and the router drops a tier left
  with no models. A request for a dropped tier (by the classifier, a
  `route` override, or `for_tier`) goes to the next **higher** surviving
  tier, never a lower one, and to the default route when nothing is
  above. A dropped `default_tier` moves the same way.
- The primary completions model cannot be pruned: it is the default
  route. A missing primary raises `ValueError`; an unreachable one raises
  `AiModelUnreachableError` (the engine's own error comes first when
  its constructor already refuses, for example a missing extra).
- `AiModelUnreachableError` is an `AiProviderConfigurationError`. Its
  `engine`, `model`, and `detail` name the model this deployment cannot
  call and the reason. A server can answer it as its own failure (503),
  apart from a request that named a wrong model.
- A missing or unreachable classifier model logs `classifier_unavailable`,
  and the router degrades to its default route.

Log records go to `ai_api_unified.util.ai_model_checker` with an
`ai_model_check_event` field: `model_missing` (WARNING),
`model_unreachable` (WARNING), `model_check_error` (WARNING),
`model_unverifiable` (INFO), `model_available` (DEBUG); the factory adds
`router_tier_pruned` and `router_disabled` (WARNING) on
`ai_api_unified.ai_factory`. `AIFactory.last_model_check_report()` returns
the results of the most recent check.

### Configuration

| Setting | Meaning |
| ------- | ------- |
| `model_check.mode` (`models.json`) | `prune` (default): drop missing and unreachable fallbacks and tier models with a warning. `strict`: raise on any of them. `off`: skip the check. `model_check.timeout_seconds` bounds each probe (default 10). |

### Startup requirements

The model check proves each model exists and can be reached. It does not
know what your callers need. Declare that in `completions.require`, and
the factory checks it once at build, without building any client:

```json
"completions": {
  "require": {
    "capabilities": ["structured_output", "tool_use", "streaming"],
    "second_provider": true,
    "mode": "warn"
  }
}
```

The check covers each **route**: the default chain (the primary plus its
fallbacks) and every router tier, after pruning.

- `capabilities`: each route's primary must support every listed
  capability: `structured_output`, `tool_use`, `streaming`, `async`,
  `batch`, `token_counting`, `prompt_cache_hint`, or
  `data_residency_constraint`. `builtin_tool:<kind>`, such as
  `builtin_tool:web_search`, requires a [built-in tool](#built-in-tools-from-4150)
  that the model has and your lists allow. The primary is what counts: a call starts
  there, and a primary without the capability raises, so a fallback that
  has it does not help. Capabilities come from each engine's model table
  (OpenAI, Anthropic, Gemini, Bedrock); a model with no table entry (an
  OpenAI-compatible server, the engine default model) is logged at INFO
  and not counted as a failure.
- `second_provider`: each route must hold a model on a provider other than
  its primary's, so one provider's outage cannot take the route down.
  Claude on Bedrock counts as AWS, not Anthropic; each OpenAI-compatible
  server is its own provider.
- `mode`: `warn` (default) logs each unmet requirement as a WARNING with
  `ai_config_event=requirement_unmet` on
  `ai_api_unified.routing.config_checks`; `strict` raises `ValueError`
  at build.

The factory's `require=` takes the same values and overrides the file.

### Which configuration routed a call

Every completions client the factory builds records a `config_id`: a
12-character hash of the routing configuration it was built from (primary,
fallbacks, trigger reasons, router, cooldown, thinking level). The same
configuration gives the same id in every process and on every machine;
any change gives a new one. The hash is taken before the model check
prunes anything, so a model that is down at startup does not change it.
Add your own label with a top-level `config_version` in `models.json`
(a date, a release, a commit).

Both ride on every call:

- as the `config_id` and `config_version` observability tags, so every
  input, output, and cost event carries them (`tag_config_id`,
  `tag_config_version`), and so does the request cost report
  (`client.last_request_cost.tags`, the `ai_api_request_cost` event);
- as `config_id` and `config_version` fields on the router's `routed`
  record, and `config_id` on `tier_exhausted` and on the fallback chain's
  `failover`, `served_by_fallback`, and `chain_exhausted` records.

Tags you set on the observability context yourself win over these.
`client.config_id` and `client.config_version` read them in code.

Embeddings, images, videos, voice, and classifier clients from the factory
carry an identity too: a `config_id` hashed from their capability, engine,
and model (and embedding dimensions), plus the same `config_version` and
`service`. Their calls and request cost reports carry the same tags.

### Checking your own configuration

```bash
poetry run pytest -m nonmock tests/test_configured_models_nonmock.py -q -s --models-config ./models.json
```

prints every model the file names with its status and fails on any that
is missing or unreachable. To watch the pruning itself:

```bash
poetry run pytest -m nonmock tests/test_model_check_nonmock.py -q -s
```

reads `tests/fixtures/models_missing_test.json`, whose chain and easy tier
each list an id no provider serves, and proves both are reported missing
and pruned with the warning while the configuration still builds; with
`--models-config ./models.json` it does the same against your file,
injecting a bogus id in memory.

## Configuration

### models.json: one file for everything but secrets

Engines, models, the fallback chain, the router, the classifier, the
configured-model check, provider settings, the middleware, and the
allow/deny policy live in one file,
`models.json` (or `.yaml`). Copy `models_sample.json`, which sets every
section, and point `AI_MODELS_CONFIG` at it (or leave it unset: the library
picks up `./models.json` when it exists; a blank value turns the file off;
the value may also be inline JSON).

```json
{
  "allow": ["claude:*", "google-gemini:*", "google:*", "openai-decisions:*"],
  "deny":  ["openai:gpt-4*", "bedrock"],
  "completions": {"engine": "google-gemini", "model": "gemini-2.5-flash", "thinking": "medium",
                  "fallbacks": ["claude:claude-sonnet-5"],
                  "fallback_on": "unavailable,rate_limited,quota_exhausted,auth_rejected"},
  "classifier":  {"engine": "openai-decisions", "model": "gpt-6-luna"},
  "router":      {"tiers": [{"name": "easy", "models": ["google-gemini:gemini-2.5-flash-lite"]},
                            {"name": "hard", "models": ["claude:claude-opus-5-5"]}],
                  "default_tier": "easy"},
  "model_check": {"mode": "prune", "timeout_seconds": 10},
  "embeddings":  {"engine": "google-gemini", "model": "gemini-embedding-001"},
  "images":      {"engine": "google-gemini", "model": "gemini-nano-banana-2.1"},
  "videos":      {"engine": "google-gemini", "model": "gemini-omni-1.2-flash"},
  "voice":       {"engine": "google", "model": "gemini-3.8-flash-tts", "language": "en-US"}
}
```

To convert an existing `.env`, run

```bash
poetry run python scripts/migrate2json.py            # writes ./models.json
poetry run python scripts/migrate2json.py --comment-env   # and comments the moved keys out of .env
```

It places each selection in its section, embeds a router file the old
`.env` pointed at, fills structural defaults from `models_sample.json`,
leaves the allow and deny lists empty, and never touches secrets.

The old selection keys are deprecated. One left in `.env` or the process
environment is still accepted and overrides the file, so a deployment does
not break, and the library logs one warning per key naming the
`models.json` field and the migrator command
(`ai_config_event=deprecated_selection_key`). Precedence, highest first: an
explicit factory argument, a deprecated environment key, the file, the
library default. Only secrets stay in `.env`: API keys, AWS credentials,
and `GOOGLE_APPLICATION_CREDENTIALS`. The AWS region may sit in either
place, since AWS hosts set `AWS_REGION` themselves; the environment wins
and draws no warning.

### Schemas and validation

Both configuration files have a published JSON Schema, generated from the
models the library loads them with, so the two cannot disagree:

| File | Schema |
| ---- | ------ |
| `models.json` | [`models.schema.json`](src/ai_api_unified/schemas/models.schema.json) |
| A separate middleware YAML, if you keep one | [`middleware.schema.json`](src/ai_api_unified/schemas/middleware.schema.json) |

Both ship in the package under `ai_api_unified/schemas/`. Point your
editor at one for completion and inline errors: add a `"$schema"` key at
the top of `models.json` (as `models_sample.json` does), or a
`# yaml-language-server: $schema=<url>` line at the top of the YAML. The
URLs are `https://raw.githubusercontent.com/davecthomas/ai-api-unified/main/src/ai_api_unified/schemas/models.schema.json`
and the same path ending in `middleware.schema.json`.

To check a file the way the library loads it (useful in CI):

```bash
poetry run python -m ai_api_unified.config_schema validate models.json middleware.yaml
```

It prints `valid` or `INVALID` with the errors for each file and exits 1
when any file fails. `print models` or `print middleware` writes a schema
to stdout. Where a loader accepts more than one spelling (a tier's
`models` or `candidates`, `fallback_on` as a list or a comma-separated
string), the schema accepts each one, so a file the library loads never
fails its schema.

### Allow and deny lists

`allow` and `deny` hold `engine:model` globs: `claude:*`, `*:gpt-4*`,
`openai-decisions:gpt-6-luna`; a bare engine token (`bedrock`) means
`bedrock:*`. Deny wins over allow, and an empty allow list allows every
model. The policy applies wherever a model enters: the completions LLM,
each fallback candidate, each router tier candidate, the router's
classifier, and the embeddings, image, video, and voice selections.

- The factory prunes a denied fallback, tier, or classifier model the way
  it prunes a missing one (see Configured-model check) and warns
  `configured fallback model openai:gpt-4o is denied by policy pattern 'openai:gpt-4*' and will be ignored`
  (`ai_model_policy_event=model_denied`). A tier left with no models
  routes to the next higher surviving tier.
- A denied primary, or an explicit `model_name=` argument for a denied
  model, raises `ValueError` naming the pattern. Runtime never calls a
  denied model.

Built-in tools have lists of their own, in `completions.builtin_tools`; see
[Allow and deny lists for built-in tools](#allow-and-deny-lists-for-built-in-tools).

### Engine selectors

There is no implicit default provider. Set the engine for each capability
you use in `models.json`:

| `models.json` field | Valid values |
| ------------------- | ------------ |
| `completions.engine` | `openai`, `openai-responses`, `openai-compatible`, `claude`, `google-gemini`, `bedrock`, Bedrock-routed aliases such as `nova`, `anthropic`, `llama`, `mistral`, `cohere`, `ai21`, `rerank` |
| `embeddings.engine`  | `openai`, `titan`, `google-gemini`, `voyage` |
| `classifier.engine`  | `openai-decisions`, `openai`, `openai-responses`, `openai-compatible`, `claude`, `google-gemini`, `bedrock`, `anthropic` (see Classification) |
| `images.engine`      | `openai`, `google-gemini`, `nova-canvas`, `bedrock`, `nova` |
| `videos.engine`      | `openai`, `google-gemini`, `bedrock`, `nova`, `nova-reel` |
| `voice.engine`       | `openai`, `google`, `azure`, `elevenlabs` |

### Model selections

Every section of `models.json` is documented in
[`models_sample.json`](models_sample.json). The fields, by section:

| Section | Fields |
| ------- | ------ |
| `config_version` | A label for this configuration (top level); see [Which configuration routed a call](#which-configuration-routed-a-call) |
| `service` | The service this configuration belongs to (top level); carried as the `service` tag for cost attribution, see [Per-request cost](#per-request-cost) |
| `completions` | `engine`, `model`, `fallbacks` (see Model fallback), `fallback_on`, `retry_policy`, `thinking` (see Thinking levels), `cooldown` (see Cooldowns), `require` (see [Startup requirements](#startup-requirements)) |
| `classifier` | `engine`, `model`, `base_url`, `timeout_seconds`, `instructions`, `min_confidence` |
| `router` | `tiers`, `classifier`, `default_tier`, `on_exhausted`, `followup`, `fallback_on` (see Model routing) |
| `model_check` | `mode` (`prune`, `strict`, `off`), `timeout_seconds` (see Configured-model check) |
| `embeddings` | `engine`, `model` (`gemini-embedding-2` enables multimodal embeddings), `dimensions` (`0` keeps the provider default), `task_type` (Gemini only; unset sends none) |
| `images` | `engine`, `model` |
| `videos` | `engine`, `model`, `output_dir`, `poll_interval_seconds`, `timeout_seconds`, `bedrock_output_s3_uri` (Nova Reel, unless a request names its own) |
| `voice` | `engine`, `model` (see [Choosing the speech model](#choosing-the-speech-model)), `language`, `tts_model` (older, Google only; `model` wins) |
| `geo_residency` | `US`, `USA`, or `United States` normalize to US routing where supported |
| `providers` | Per-provider settings that are not secrets; see [Provider settings](#provider-settings) |
| `middleware` | The PII redaction and observability middleware list; see [Middleware](#middleware) |
| `strict_deprecations` | `true` turns a deprecated-model warning into a startup error |

### Provider settings

| Field | Meaning |
| ----- | ------- |
| `providers.openai.base_url` | API base-URL override for the OpenAI engines (https required) |
| `providers.openai.user` | End-user id sent with each OpenAI request |
| `providers.anthropic.base_url` | API base-URL override for the `claude` engine (https required) |
| `providers.anthropic.admin_base_url` | Separate override for the Anthropic Admin API lookup; the admin key does not follow `base_url` |
| `providers.anthropic.user` | End-user id for Claude calls |
| `providers.google.auth_method` | `api_key` (default) or `service_account` (Vertex). With `api_key`, the client uses Gemini API version `v1beta`, the default before google-genai 3.0.0, which serves preview models and the `-latest` aliases; the SDK's `GOOGLE_GENAI_API_VERSION` environment variable overrides it |
| `providers.google.project_id`, `providers.google.location` | Vertex project and region, for `service_account` |
| `providers.google.base_url` | API base-URL override for `google-gemini` (https required) |
| `providers.aws.region` | Bedrock region, used when the environment sets no `AWS_REGION` (default `us-east-1`) |
| `providers.openai_compatible.base_url` | The server's `/v1` base URL (required for `openai-compatible`) |
| `providers.openai_compatible.structured_output` | `json_schema` (default) or `json_object` |
| `providers.openai_compatible.context_window` | Input token limit for the client-side context guard |
| `providers.openai_compatible.thinking_control` | `reasoning_effort`, `enable_thinking`, or `none` (default); see [Thinking levels](#thinking-levels) |
| `providers.azure_speech.region` | Azure speech region |
| `providers.<openai, anthropic, google, openai_compatible, azure_openai, azure_speech, aws, voyage, elevenlabs, typesafe>.credential_ref` | Where an application keeps this provider's key for the caller the document belongs to: a secret's name, never the key. The library carries it and does not resolve it; see [Per-caller keys and documents](#per-caller-keys-and-documents) |

### What stays in `.env`

Secrets only: `OPENAI_API_KEY`, `OPENAI_COMPATIBLE_API_KEY`,
`TYPESAFE_API_KEY`, `ANTHROPIC_API_KEY`, `ANTHROPIC_ADMIN_KEY`, `GOOGLE_GEMINI_API_KEY`,
`GOOGLE_APPLICATION_CREDENTIALS`, `VOYAGE_API_KEY`, the AWS credentials,
`ELEVEN_LABS_API_KEY`, and `MICROSOFT_COGNITIVE_SERVICES_API_KEY`; plus
`AI_MODELS_CONFIG`, which names the file (a path to `models.json`/`.yaml`,
or inline JSON; unset uses `./models.json` when present; blank turns the
file off), and `AI_MODELS_ENV`, which picks an environment (below).
`AWS_REGION` may sit here too, since AWS hosts set it.

### Per-environment overrides

Any setting in the file can differ by environment. Put partial configs
under `environments`, and set `AI_MODELS_ENV` to the one to apply:

```json
"environments": {
  "prod": {
    "model_check": {"mode": "strict"},
    "completions": {"require": {"mode": "strict"}}
  },
  "dev": {"completions": {"model": "gemini-2.5-flash-lite", "fallbacks": []}}
}
```

The entry is merged over the rest of the file before it is validated:
objects merge key by key, and lists and values replace (a `fallbacks` or
`router.tiers` list in an environment is the whole list). An
`AI_MODELS_ENV` that names no entry stops the load and lists the defined
ones. Every client the factory builds carries the applied environment as
the `config_env` tag, beside `config_id`, on its events and request cost
reports. A `.env` or process-environment setting still overrides the
merged file, as it overrides the file alone.

### Cataloged Completions Models

The full list of cataloged models for every capability is in
[Supported models](#supported-models). Engine defaults sit one generation
behind the newest cataloged model. Gemini images generate through
`generate_content` because Imagen 4 is retired, and `person_generation`
on Gemini images applies only in Vertex AI mode; the Gemini Developer API
rejects it.

An uncataloged model name passes through to the provider on the OpenAI,
Claude, and `google-gemini` engines, with a conservative default context
window (128K tokens on Gemini). A name the provider does not serve fails
with the provider's error.
Deprecated models warn once per process with a sunset date and replacement;
retired models fail fast (see the pricing registry).

### API Base URL Overrides

The `claude`, `openai`, `openai-responses`, `openai-compatible`, and
`google-gemini` engines accept a base-URL override, so provider traffic can
route through an LLM gateway, a corporate egress proxy, a recording proxy in
tests, or any OpenAI-compatible server:

| Engine | `models.json` field |
| --- | --- |
| `claude` | `providers.anthropic.base_url` |
| `openai`, `openai-responses` | `providers.openai.base_url` |
| `openai-compatible` | `providers.openai_compatible.base_url` (required) |
| `google-gemini` | `providers.google.base_url` |

```json
"providers": {
  "anthropic": {"base_url": "https://llm-gateway.internal/anthropic"},
  "openai":    {"base_url": "http://localhost:11434/v1"}
}
```

The first routes Claude traffic through a gateway; the second points the
`openai` engine at a local OpenAI-compatible server.

Per client, when one process needs several destinations:

```python
client = AIFactory.get_ai_completions_client(
    completions_engine="claude",
    base_url="https://llm-gateway.internal/anthropic",
)
```

Rules and rationale:

- **https is required.** An override redirects your API keys to that host, so
  plain `http://` is rejected with `AiProviderConfigurationError` unless the
  host is `localhost`, `127.0.0.1`, or `::1` (local gateways and test
  servers).
- **The SDKs' own variables never take effect unvalidated.** The OpenAI,
  Anthropic, and Google SDKs read their own `OPENAI_BASE_URL`,
  `ANTHROPIC_BASE_URL`, and `GOOGLE_GEMINI_BASE_URL` variables. The library
  passes the resolved value to the SDK explicitly, which keeps a stray native
  variable from taking effect without the https check. (On `google-gemini` with no override
  set, the SDK still resolves its own default, including those native
  variables, which this library does not validate.)
- **Precedence:** the `base_url` argument, then the `providers.<name>.base_url`
  field, then (OpenAI only) the deprecated `OPENAI_BASE_URL` and geo-residency
  routing, then the provider default.
- **Organization lookups follow the override**, so finops attribution does not
  bypass your gateway — with one deliberate exception: the Anthropic **Admin
  API key** grants org-wide read/write, far beyond the inference key, so it
  does not follow `providers.anthropic.base_url`. Routing inference through a
  gateway never silently hands that gateway an administration credential. Set
  `providers.anthropic.admin_base_url` to opt the admin lookup in as well.
- The same rules validate the deprecated `OPENAI_BASE_URL`, since other
  tooling commonly sets that name process-wide.
- Engines without SDK support (Bedrock-routed, `titan`, `voyage`, voice)
  raise `AiProviderCapabilityUnsupportedError` when passed `base_url`, rather
  than ignoring it silently.

### Provider Authentication

#### OpenAI

Required:

- `OPENAI_API_KEY`

Optional: `providers.openai.base_url`. Models and dimensions are selected in
`models.json`.

OpenAI keeps Responses API calls for 30 days unless the request says otherwise,
and on newer accounts it keeps Chat Completions calls too. From 4.17.0 the
library sends `store: false` on both, so OpenAI does not keep them for later
retrieval. Your account's abuse-monitoring terms still apply. To keep one
conversation or structured call, pass `provider_options={"store": True}`. A
`base_url` that points at another server never gets the field.

#### Anthropic (native Claude API)

Required for the `claude` completions engine:

- `ANTHROPIC_API_KEY`

The model is `completions.model` in `models.json` (default `claude-opus-5`).

Claude via Amazon Bedrock (the `anthropic` engine) does not use
`ANTHROPIC_API_KEY`; it authenticates with AWS credentials like the other
Bedrock engines below.

For current model IDs and pricing, use the Anthropic documentation:

- [Claude model overview](https://platform.claude.com/docs/en/about-claude/models/overview)
- [Claude API pricing](https://platform.claude.com/docs/en/pricing)

#### AWS Bedrock and Titan

Required:

- standard AWS credentials in environment or runtime IAM context
- a region: `AWS_REGION` in the environment, or `providers.aws.region` in
  `models.json` (default `us-east-1`)

Optional: `videos.bedrock_output_s3_uri` (Nova Reel). Models and dimensions
are selected in `models.json`.

If your AWS profile uses `aws login` (a `login_session` profile), install
`botocore[crt]` as well; botocore needs it to read those credentials.

##### DeepSeek, Qwen, and GLM on Bedrock

AWS hosts these models itself, so requests go to AWS under your AWS account
and never reach DeepSeek, Alibaba, or Z.ai.

```json
"completions": {"engine": "bedrock", "model": "deepseek.v3.2"}
```

```dotenv
AWS_PROFILE=<your profile>
```

| Model | Context | Tool calls and structured output | Notes |
| --- | ---: | --- | --- |
| `deepseek.v3.2` | 164K | yes | |
| `us.deepseek.r1-v1:0` | 128K | no | AWS ends it on 2027-03-30; reasoning model; `strict_schema_prompt` extracts JSON from a plain reply |
| `qwen.qwen3-next-80b-a3b` | 256K | yes | reasoning |
| `qwen.qwen3-235b-a22b-2507-v1:0` | 256K | yes | us-east-2 and us-west-2 only |
| `qwen.qwen3-coder-next` | 256K | yes | coding |
| `qwen.qwen3-32b-v1:0` | 32K | yes | reasoning |
| `us.zai.glm-5.4`, `global.zai.glm-5.4` | 1M | yes | reasoning; AWS limits access to eligible accounts |
| `us.zai.glm-5.3`, `global.zai.glm-5.3` | 1M | yes | reasoning; AWS limits access to eligible accounts |
| `zai.glm-5` | 200K | yes | |
| `zai.glm-4.7` | 203K | yes | AWS ends it on 2027-03-30 |
| `zai.glm-4.7-flash` | 203K | yes | AWS ends it on 2027-03-30; lowest cost |

All are text-only, stream, and are priced in the registry. None supports
`count_tokens`. Enable each model under **Model access** in the Bedrock
console first. For a model outside your default region, set
`providers.aws.region` or pass `region=` to `AiBedrockCompletions`.

##### Amazon Ergo on Bedrock

Ergo is Amazon's open-weight model for coding and agent work (1M-token
context, 128K output, text only). Bedrock serves it only through an
inference profile: `us.amazon.ergo-1.0` routes among US Regions, and
`global.amazon.ergo-1.0` runs in any enabled Region at about 10% less.

```json
"completions": {"engine": "bedrock", "model": "global.amazon.ergo-1.0"}
```

| Supported | Not supported |
| --- | --- |
| tool calls, structured output, streaming, prompt caching (implicit, and `cachePoint` with a 30-minute TTL) | image or document input, `count_tokens`, the 1-hour cache TTL |
| reasoning, always on | thinking levels: Converse ignores `reasoning_effort`, so `thinking` is `None` and a requested level is recorded as `no_thinking_control` |
| | `temperature` and `topP`: Bedrock rejects them, so the engine sends neither and records a requested temperature as dropped |

The reasoning comes back encrypted (`redactedContent`). Keep it in the
assistant message when you replay a tool turn. Reasoning is drawn from the
same token budget as the answer, so a call with no `max_response_tokens`
sends 8192, the minimum the model card asks for. The knowledge cutoff is
May 2026 (`capabilities.knowledge_cutoff_date`).

For current Bedrock model IDs, use the AWS documentation:

- [Supported foundation models in Amazon Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/models-supported.html)
- [Amazon Bedrock foundation model reference](https://docs.aws.amazon.com/bedrock/latest/userguide/foundation-models-reference.html)

#### Google-backed Providers

Required for the default OSS path:

- `GOOGLE_GEMINI_API_KEY`

Default auth mode: `providers.google.auth_method` set to `api_key`.

Optional service-account mode:

```json
"providers": {"google": {"auth_method": "service_account", "project_id": "<gcp-project-id>", "location": "global"}}
```

`location` defaults to `global`. Vertex serves the Gemini 3.x models (and
the 3.x image model) only from the global location; a regional location such
as `us-central1` answers 404 for them, and the error says so. Set a region
only when you need one and use a model that region serves.

```dotenv
GOOGLE_APPLICATION_CREDENTIALS=/path/to/service_account.json
```

The key path may sit in `.env`; the library loads the file itself, so it
does not need to be exported.

This auth policy applies across Google completions, embeddings, images, videos, and voice.

##### Google's standard Vertex variables (from 4.21.0)

Services on GKE Workload Identity set the google-genai SDK's own variables.
The library reads them when its own setting is unset:

| Standard variable | Fills | Rule |
| ----------------- | ----- | ---- |
| `GOOGLE_GENAI_USE_VERTEXAI` | `GOOGLE_AUTH_METHOD` | `true` or `1` (any case) selects `service_account`, the Vertex service-account/ADC method. Any other value changes nothing. |
| `GOOGLE_CLOUD_PROJECT` | `GOOGLE_PROJECT_ID` | Vertex project. |
| `GOOGLE_CLOUD_LOCATION` | `GOOGLE_LOCATION` | Vertex location; the default stays `global`. |

Order of precedence for each setting: the library's own variable (process
environment, then `.env`), then `models.json` (`providers.google.*`), then the
standard variable, then the default. The standard variables may sit in the
process environment or in `.env`. A deployment that sets only the standard
variables needs no Google entry in `models.json`.

##### Google auth modes per capability

The two `providers.google.auth_method` values select different google-genai clients:
`api_key` creates the Gemini Developer client
(`genai.Client(api_key=...)`, generativelanguage endpoint) and
`service_account` creates the Vertex client
(`genai.Client(vertexai=True, project=..., location=...)`). Some capabilities
work in only one client:

| Google capability | `api_key` (Developer) | `service_account` (Vertex) | Notes |
| --- | :---: | :---: | --- |
| Completions (incl. streaming) | ✅ | ✅ | |
| Text embeddings | ✅ | ✅ | |
| Image generation (Gemini image models) | ✅ | ✅ | the library sends `person_generation` only in Vertex mode |
| Multimodal (media) embeddings | ✅ | ❌ | the SDK sends only text parts to the Vertex embedding endpoint, so the library raises `NotImplementedError` when a call attaches media in Vertex mode |
| Gemini Omni Flash video | ✅ | ✅ | |
| Veo video | ❌ | ✅ | Google serves Veo only on Vertex AI. With `output_gcs_uri`, set `download_outputs=False` and read the `gs://` URI from `artifact.remote_uri` |
| `source_video` (video continuation) | ❌ | ✅ | Veo only; the library raises `NotImplementedError` in `api_key` mode |
| Text to speech on the Gemini 3.8 TTS models | ✅ | ✅ | the library calls the Gemini API (`google-genai`). The model takes the prompt of `text_to_voice_with_emotion_prompt` as a speech style and does not read it aloud |
| Text to speech on the older Gemini TTS models, and speech to text | ⚠️ | ✅ | the library wires API keys into the Cloud TTS/STT clients. Google may reject a key not enabled for those APIs, so `service_account` is the reliable mode |

Pick the mode for what you need: multimodal-media embeddings require `api_key`,
and Veo video requires `service_account`. Running both families means switching `auth_method`
between runs or constructing two clients. For a single call, `get_client(...,
use_api_key=True)` on the shared Google base forces the Developer client
without changing the environment.
#### Azure TTS

Required:

- `MICROSOFT_COGNITIVE_SERVICES_API_KEY` in `.env`
- `providers.azure_speech.region` in `models.json`

Optional: `voice.language` in `models.json`.

#### ElevenLabs

Required:

- `ELEVEN_LABS_API_KEY`

### Per-caller keys and documents

By default one process has one set of provider keys, read from the
environment, and one `models.json`. An application that serves several users,
each paying with their own provider accounts, passes that user's keys and
models document on the factory call that builds their client. Every argument
here is optional. A call that passes none of them behaves exactly as before.

```python
from ai_api_unified import AIFactory

client = AIFactory.get_ai_completions_client(
    config=user_document,                      # optional: this user's models document
    api_keys={"anthropic": key_from_my_secret_store},
    credential_id="user-42:v3",
)
```

`api_keys` maps a provider (`openai`, `anthropic`, `google`,
`openai_compatible`, `azure_openai`, `azure_speech`, `voyage`, `elevenlabs`,
`typesafe`, `aws`) to that user's key, at most one key per provider.

From 3.38.0 every capability takes the same three arguments:
`get_ai_embedding_client`, `get_ai_images_client`, `get_ai_video_client`,
and `get_ai_voice_client`, as well as completions and classification. The
engines that take a per-call key are listed below.

| Capability | Engines with per-call keys |
| --- | --- |
| Completions | `openai`, `openai-responses`, `openai-compatible`, `azure-openai`, `claude`, `google-gemini`, and the Bedrock tokens (`bedrock`, `nova`, `anthropic`, `llama`, `mistral`, `cohere`, `ai21`) |
| Classification | the completions engines above, `openai-decisions`, `google-gemini-decisions`, `jev` |
| Embeddings | `openai`, `google-gemini`, `voyage`, `titan` |
| Images | `openai`, `google-gemini`, `nova-canvas` |
| Videos | `openai`, `google-gemini`, `nova-reel` |
| Voice | `openai`, `google`, `elevenlabs`, `azure` (the region stays a setting) |

**AWS credentials (from 3.39.0).** The `aws` entry is
`AIAwsCredentials(access_key_id=..., secret_access_key=..., session_token=None,
region=None)`, or a dict with those keys. A Bedrock engine then builds every
AWS client it uses (runtime, the S3 bucket Nova Reel writes to, and STS and
IAM for the account lookup) from one `boto3.Session` made from them, never
from the process's credential chain. Its region is the credentials' region,
else `AWS_REGION`. Its repr shows no value, and it cannot be pickled. The
Bedrock Guardrails moderation backend is the deployment's own safety control
and keeps the process credentials.

A Google per-call key is an API key and switches that client to API-key
auth, even when the process uses a service account. An images or videos
engine that does not take a key raises `TypeError` if one reaches it, so a
call can never fall back to the environment's key.

- Every client the call builds uses those keys: the primary, each fallback,
  each router tier, and the router's classifier.
- [Guardrail](#guardrails) checks on that client's calls use them too
  (from 3.44.0): the guardrail classifier when the caller gave a key for
  its provider, and OpenAI Moderation when the caller gave an `openai`
  key. A check whose backend the caller has no key for runs on the
  process's configuration, as do Mistral, Azure AI Content Safety, Bedrock
  Guardrails, and Google Cloud Natural Language, which need resources in
  the deployment's own account.
- None of them reads a key from the environment. An engine whose provider has
  no entry fails to build. A fallback or tier model on such a provider is
  pruned by the [configured-model check](#configured-model-check), and a
  primary on one raises `AiProviderConfigurationError`.
- The keys are held only on the engine clients, as the environment key is.
  They are not logged, placed in a cache key, or included in an error.

`credential_id` is your non-secret name for that set of keys, required with
`api_keys`. It keeps these apart per caller:

| Kept per `credential_id` | Effect |
| ------------------------ | ------ |
| Configured-model check memo | Each caller's models are probed with their own key |
| [Cooldowns](#cooldowns) | One caller's rate limit, exhausted quota, or rejected key never rests a model for another |
| [Response cache](#response-caching) key | One caller's answer is never served to another |

Change the `credential_id` when a key is rotated (a user id plus a key version
works), since the memo and the cooldowns are keyed by it.

`config` is a models document for that call alone: an `AIModelsConfig`, its
dict form, or its JSON text. It stands in for the process's `models.json` in
the sections the factory resolves:

- `completions`: `engine`, `model`, `fallbacks`, `fallback_on`, `thinking`,
  `cooldown`, `require`
- `router` and `classifier`
- `voice`: `engine`, `model`
- `allow`, `deny`, and `model_check`
- the `config_version` and `service` labels

A field the document leaves unset takes the library default, never the
process's value, so one user's document is not completed from another
configuration. Explicit arguments such as `model_name` still win. Settings
the engines read themselves stay process-wide: `providers.*` (base URLs and
the rest), `completions.retry_policy`, and `middleware`.

The document holds no key. `providers.<name>.credential_ref` records where
your application keeps the key, so the document is safe to store, cache, and
log. Your application resolves the reference and passes the key as
`api_keys`:

```json
{
  "providers": { "anthropic": { "credential_ref": "users/42/anthropic" } },
  "completions": {
    "engine": "claude",
    "model": "claude-sonnet-5-5",
    "fallbacks": ["claude:claude-haiku-5-5"]
  }
}
```

`AIFactory.get_ai_classifier_client` takes the same three arguments. A
concrete engine also takes `api_key=` directly, for example
`AiAnthropicCompletions(model=..., api_key=...)`. A client built that way
with its own key does not read `ANTHROPIC_ADMIN_KEY`, which belongs to the
process's organization.

## Lazy Loading and Imports

Prefer the stable interfaces and factories exported from the root package:

```python
from ai_api_unified import (
    AIFactory,
    AIVoiceFactory,
    AIBaseCompletions,
    AIBaseEmbeddings,
    AIBaseImages,
    AIBaseVideos,
    AIVoiceBase,
    AIEmbeddingsCapabilitiesBase,
    AIEmbeddingsMultimodalParams,
    AIIncludedMediaParamsBase,
    AiProviderCapabilityUnsupportedError,
    SupportedDataType,
)
```

Factory entry points:

- `AIFactory.get_ai_completions_client()`
- `AIFactory.get_ai_embedding_client()`
- `AIFactory.get_ai_images_client()`
- `AIFactory.get_ai_video_client()`
- `AIFactory.get_ai_voice_client()` (or `AIVoiceFactory.create()`)

Concrete providers are not re-exported from package `__init__.py` modules. If you need a concrete class directly, import it from the module that defines it, for example:

```python
from ai_api_unified.completions.ai_google_gemini_completions import (
    GoogleGeminiCompletions,
)
```

Typical factory failure modes:

- unsupported engine selector: `ValueError`
- selected provider extra is not installed: `AiProviderDependencyUnavailableError`
- provider load/runtime failure: `AiProviderRuntimeError`
- input modality unsupported by the configured embedding model: `AiProviderCapabilityUnsupportedError`
- retired model requested (or deprecated model under `"strict_deprecations": true`): `AiProviderConfigurationError`
- configured model this deployment cannot call (no credentials, rejected credentials, extra not installed): `AiModelUnreachableError`

## Middleware

The `middleware` section of `models.json` configures middleware: a list of
entries, each with a `name` (`observability` or `pii_redaction`), `enabled`,
and `settings`. An entry that fails validation is skipped with a warning.
The [middleware schema](src/ai_api_unified/schemas/middleware.schema.json)
documents every setting, and `config_schema validate` checks the entries.

### Observability

Observability middleware is built into the base package and does not require a separate extra.

Features:

- metadata-only input, output, and error events
- request-scoped correlation via `set_observability_context(...)`
- your own data on every event, such as a customer ID, user ID, or project
  ID, set for a request or for one call
- coverage for completions, embeddings, images, videos, and text-to-speech

Minimal config:

```json
"middleware": [{"name": "observability", "enabled": true}]
```

#### Request-scoped context and tags

Your application can attach its own data to every event the library logs: a
customer ID, a user ID, a project ID, or any other name and value. Each
provider call, its cost, and any error then carry the IDs of the customer,
user, or project it served. You can filter logs, and total spend and
failures, by any of them, without a separate lookup table. Set the data for
a whole request with `set_observability_context`, or for a single call with
`observability_tags`.

`set_observability_context` stores request-scoped correlation values in a
`contextvars.ContextVar`, so they apply to every library call made in that
context (including across `await` boundaries) without threading parameters
through application code. It accepts:

- `caller_id` — stable caller identifier; emitted as `originating_caller_id`
  on lifecycle events and `caller_id` on cost events
- `session_id` / `workflow_id` — emitted in event metadata when set
- `tags` — arbitrary string-to-string mapping (for example `run_id`,
  `node_id`, or a workflow name); each tag appears as a `tag_<name>` field
  on every event, including cost-topic events

The function returns a token; pass it to `reset_observability_context` to
restore the prior context (for example in a request-handler `finally` block).
Blank keys and values never reach the events.

```python
from ai_api_unified.middleware import (
    set_observability_context,
    reset_observability_context,
)

token = set_observability_context(
    caller_id="workflow-service",
    tags={"run_id": run_id, "node_id": node_id, "workflow": workflow_name},
)
try:
    turn = client.send_conversation(system_prompt, messages, tools=tools)
finally:
    reset_observability_context(token)
```

To tag a single call, wrap it in `observability_tags`. The tags join the
current context for the block and are gone when it ends. Inside the block,
they replace any tag already set with the same name.

```python
from ai_api_unified.middleware import observability_tags

with observability_tags({"customer_id": "cus_123", "project_id": "proj_7", "beta": True}):
    client.send_prompt(prompt)
```

Every event the call emits has the fields `tag_customer_id`,
`tag_project_id`, and `tag_beta` (`"true"`). `client.last_request_cost.tags`
holds the same tags under their plain names:
`{"customer_id": "cus_123", "project_id": "proj_7", "beta": "true"}`. Fallback
attempts and the router's classifier call inside the block get the tags too.
Keep the block open until a streamed response is fully read. Tags never
reach the provider and are not part of the response cache key.

`observability_tags` checks the tags first. When one breaks a rule, it raises
`AiObservabilityTagError`, a `ValueError`, without changing the context:

| Rule | Limit |
| --- | --- |
| Number of tags | at most 20 |
| Name | 1 to 64 lowercase letters, digits, or `_` |
| Value | string, number, or boolean; at most 128 characters as text; not blank; no control characters |
| Reserved names | `caller_id`, `session_id`, `workflow_id`, `request_id`, `service`, `config_id`, `config_version`, `config_env`, `route_id`, `route_tier`, `route_method`, `router_role`, `candidate_index`, `model_pin`, `classifier_role`, `guardrail_check`, `guardrail_flags`, `speech_session_id` |

Numbers and booleans reach the events as text, booleans as `true` or `false`.
The error's `key` names the tag at fault, or is None when the whole value
is wrong. A service that takes tags from its own clients can call
`validate_observability_tags(tags, extra_reserved_keys=...)` to apply the
same rules, reserve its own names, and answer bad input by name.

Token usage is also available on every result object — `AITurnResult.usage`
per conversation turn and `AIStructuredOutputResult.usage` per structured call
— so billing attribution does not require parsing logs.

See [`docs/observability_middleware_example.yaml`](docs/observability_middleware_example.yaml) and [`docs/observability_middleware_design.md`](docs/observability_middleware_design.md).

#### Logging and structured fields

The library does not configure logging. It adds a `NullHandler` to the
`ai_api_unified` logger, and the application sets handlers and levels. An
application that configures nothing sees no library log output.

To export events through OpenTelemetry or a JSON formatter, turn on
structured fields:

```json
"middleware": [
  {"name": "observability", "enabled": true,
   "settings": {
     "structured_fields": true,
     "structured_field_allowlist": ["caller_id", "tag_run_id"]
   }}
]
```

With `structured_fields` on, for observability and cost events:

- The message is only the event name, such as `ai_api_call_output`.
  OpenTelemetry's logging handler also uses `otel.event.name` as the record's
  event name.
- Safe values become `ai_api_unified.*` fields, such as
  `ai_api_unified.model_name`. Null values are left out, and costs stay
  strings so they keep their precision.
- Caller, session, workflow, config, and request ids, tags, organization
  names, and any metadata key not known to be safe are left out. To export one, add its
  payload field name to `structured_field_allowlist`. `caller_id` also covers
  `originating_caller_id`, and `tag_*` covers every `tag_<name>` field.
- `record.args` is still `(event_name, payload)` with the full payload, so
  in-process handlers keep working. Do not export `record.args`.

The router, response cache, and guardrails attach ids to their own events.
The allowlist applies to those ids too. With `structured_fields` off, which is
the default, observability, cost, router, cache, and guardrail events are
unchanged. Middleware timing and audit events always carry their fields, which
hold only counts and fixed labels.

In both modes, logs for failed provider calls, response validation, redaction,
and audio processing give the exception type and any status, code, request id,
and raise location. They leave out the message and traceback, which can quote
a prompt or response. Raised exceptions are unchanged. Configuration, startup,
and model or voice listing errors keep their detail.

#### OpenTelemetry spans and metrics

Install the `otel` extra (`ai-api-unified[otel]`, the OpenTelemetry API only)
and turn on `opentelemetry` in the observability settings:

```json
"middleware": [
  {"name": "observability", "enabled": true,
   "settings": {"opentelemetry": true, "structured_fields": true}}
]
```

The application installs the OpenTelemetry SDK and exporters and sets the
global tracer and meter providers. The library follows the GenAI semantic
conventions, [semantic-conventions-genai](https://github.com/open-telemetry/semantic-conventions-genai)
v0.1.0, with schema URL
`https://opentelemetry.io/schemas/semconv-genai-dev/0.1.0-dev`. Those
conventions are still in Development status, so names can change in later
versions.

Each provider call gets one `CLIENT` span named `{operation} {model}`. The
span is a child of the current span. It covers the call's retries and
continuation requests, and provider SDK spans nest under it.

| Library capability | `gen_ai.operation.name` | Duration metric |
| --- | --- | --- |
| completions | `chat` | `gen_ai.client.inference.duration` |
| images, videos, text to speech | `generate_content` | `gen_ai.client.inference.duration` |
| embeddings | `embeddings` | `gen_ai.client.embeddings.duration` |
| classification | `classification` (custom) | `gen_ai.client.operation.duration` |
| provider token counting | `count_tokens` (custom, no usage) | `gen_ai.client.operation.duration` |
| video download | `fetch_response` (no usage) | `gen_ai.client.operation.duration` |

- `gen_ai.provider.name` is `openai`, `anthropic`, `aws.bedrock`, or
  `gcp.gen_ai` for Google, whether the backend is the Gemini API or Vertex AI.
  Other vendors keep the library's label, such as `voyage`.
- Spans carry `gen_ai.request.model`, `gen_ai.request.max_tokens`,
  `gen_ai.request.stream`, `gen_ai.usage.*`, `gen_ai.response.finish_reasons`,
  and `gen_ai.response.time_to_first_chunk`. Library fields such as
  `ai_api_unified.call_id` are added too.
- From 4.26.0 a span also has `gen_ai.response.model` and
  `gen_ai.response.id` when the provider reported them. See
  [Which model answered](#which-model-answered).
- `gen_ai.usage.input_tokens` includes cache reads and cache writes.
- Inference calls also record per-call token histograms and token counters.
  The counters set `gen_ai.token.modality` to `unknown`, because providers do
  not report the split by modality. Streaming calls record
  `gen_ai.client.inference.time_to_first_chunk`.
- A failed or canceled call sets the span status to error and sets
  `error.type` to the exception class name. It also logs
  `gen_ai.client.inference.exception`, or the embeddings or generic exception
  event, at WARNING on the `ai_api_unified.otel` logger with
  `otel.event.name`. The log carries the exception type only. An application
  that exports logs through OpenTelemetry gets these events linked to the
  span.
- A stream the caller closes early reports the finish reason `interrupted`.
- The span and metrics never carry the prompt, the response, or the
  exception message. `gen_ai.conversation.id` is set from `session_id` only
  when `session_id` is in `structured_field_allowlist`.
- Each caller tag labels the span as `ai_api_unified.tag.<name>` when its
  `tag_<name>` field, or `tag_*`, is in `structured_field_allowlist`. Tags
  never label metrics, because each distinct value would start a new time
  series.

Without the `otel` extra, the setting logs one warning and records nothing.
A failure in the instrumentation is logged and never fails the call. The
`opentelemetry` setting needs the observability middleware to be enabled.
Its lifecycle log events still follow their own settings.

#### Cost tracking (financial-ops)

Set `emit_cost: true` on the observability settings to attach a USD cost to each
call. Cost is computed from the provider-reported token counts and the model's
registry pricing (`capabilities.pricing`). The result is emitted as a structured
event on a dedicated cost topic logger (`ai_api_unified.observability.cost`),
separate from the observability event stream so handlers can route it
independently. Each event carries the pricing provenance (effective date,
source, confidence) so the cost is auditable. Unpriced models are skipped. This
is observe-only — it never affects program flow.

Thinking tokens count as output, as every provider bills them. Gemini
reports them apart from the answer (`thoughts_token_count` beside
`candidates_token_count`), so its output count is the sum of the two; the
thinking share is also reported as `provider_reasoning_tokens` on the call's
events and `reasoning_tokens` on the request line item. Claude, OpenAI, and
Bedrock already include thinking in their output counts.

Prompt-cache reads are captured per provider (OpenAI, OpenAI Responses,
Anthropic, Bedrock, and Google Gemini) and billed at the model's cached-input
rate: the event carries `cached_input_tokens`, and the cached subset of
`input_tokens` is priced at the cached rate while the remainder bills at the
full input rate. Providers that report cache reads separately from the input
count (Anthropic, Bedrock) are normalized so `input_tokens` includes the cached
subset, keeping the cost split consistent across providers.

Prompt-cache **writes** are billed too. Priming a cache costs more than base
input, and the premium depends on how long the cache lives, so each rate is
stored per lifetime and each event carries its own count:

| Field | Meaning |
| --- | --- |
| `cache_write_5m_tokens` | Tokens written to a 5-minute-TTL cache (Anthropic: 1.25x base input) |
| `cache_write_1h_tokens` | Tokens written to a 1-hour-TTL cache (Anthropic: 2x base input) |
| `cache_write_30m_tokens` | Tokens written to OpenAI's 30-minute cache (GPT-5.6 and later: 1.25x base input) |
| `cache_write_12h_tokens` | Tokens written to OpenAI's 12-hour cache (GPT-5.6 and later, Responses API only: 2.5x base input) |

OpenAI counts its writes inside `input_tokens`, so the library takes them out
of the input and bills them at the write rate. The 5-minute and 1-hour writes
are **not** a subset of `input_tokens`: Anthropic and Bedrock report them
separately, so they add to the cost. They are likewise excluded from the provider's own total token count, so
`usd_cost / provider_total_tokens` is not a valid effective rate on a
cache-priming call; include the cache-write counts in the denominator. Anthropic supplies the per-TTL split; Bedrock reports one
`cacheWriteInputTokens` that is attributed to the 5-minute tier, the only
lifetime it exposes. OpenAI charges nothing to write a cache on models before
GPT-5.6, and Google bills explicit-cache storage per hour and charges nothing
per written token, so both carry an explicit zero write rate. The two states are recorded distinctly: a rate of
zero means the provider charges nothing to populate a cache, and writes bill as
free. An absent rate means the write is charged but not yet rated — it falls
back to the base input rate, under-reporting the premium rather than dropping
the cost.

```json
"middleware": [
  {"name": "observability", "enabled": true,
   "settings": {"emit_cost": true}}
]
```

`emit_cost_topic` in `settings` overrides the cost logger's name.

Cost enrichment fires whenever `emit_cost` is on, even when output events are
disabled by `direction`. See [`docs/finops_middleware_design.md`](docs/finops_middleware_design.md).

Cost events also carry organization identity for billing attribution
(`org_id` / `org_name`), resolved per provider to what each platform
supports, cached per client, and failing open (cost events omit the fields
when identity is unavailable):

| Provider | `org_id` | `org_name` | How |
|---|---|---|---|
| `claude` (native Anthropic) | always | with `ANTHROPIC_ADMIN_KEY` | Admin API; else a free `count_tokens` response header |
| `openai` / `openai-responses` | always | always | account API (`/v1/me`) with the regular key; header-probe fallback |
| Bedrock-routed | always | with `iam:ListAccountAliases` | STS caller identity; IAM account alias |
| `google-gemini` | with `providers.google.project_id` | unsupported | configured GCP project id |
| `voyage`, `titan` | unsupported | unsupported | the platforms expose no caller identity |

Callers can also fetch the identity on demand from any client:

```python
info = client.get_org_info()   # AIProviderOrgInfoBase
print(info.org_id, info.org_name, info.source)
# source: "admin_api" (id + name) | "response_header" (id only) | "none"
```

Unlike enrichment, the explicit call raises `AiProviderRequestError` (with
`status_code`) when resolution fails — a rejected `ANTHROPIC_ADMIN_KEY`
surfaces as a 401. Providers subclass the returned model
(`AIProviderOrgInfoAnthropic`, `AIProviderOrgInfoOpenAI`, ...) for
provider-native fields, and `client.get_org_info_capability()` declares up
front what the configured engine can resolve:

```python
capability = client.get_org_info_capability()
capability.supports_org_id, capability.supports_org_name, capability.requirement
# e.g. on Bedrock: (True, True, "org_name is the AWS account alias and needs
#                    iam:ListAccountAliases; identity falls back to id-only without it")
```

#### Per-request cost

A request's total cost includes every call it made: classification, failed
attempts, fallbacks, and escalations. One routed structured-output request
can be four provider calls: the classifier, a 529 on the first tier, a
fallback on the same tier, and an escalation that answers. Each call still
emits its own `ai_api_call_cost` event; the request adds one total on top.

Every client keeps the report for the last request it ran as the outermost
call:

```python
result = client.send_structured_output(prompt, response_model=Summary)
report = client.last_request_cost          # AIRequestCostReport
report.total_usd                           # Decimal, every priced call
report.classifier_usd                      # the router's classifier call
report.wasted_usd                          # billed answers nobody used
report.billed_calls, report.failed_calls   # 3 and 1 in the example above
report.served_by                           # "claude:claude-opus-5"
for item in report.calls:                  # AIRequestCostLineItem, in call order
    item.role, item.route_tier, item.outcome, item.usd_cost, item.served
    item.pricing_source, item.pricing_effective_date   # the rates' URL and date
    item.reasoning_tokens                    # thinking share of output, when reported
report.service, report.tenant, report.purpose          # attribution, see below
```

Cost is attributable by service, tenant, purpose, difficulty level,
provider, and model:

| Dimension | Where it comes from |
| --- | --- |
| `service` | `service` at the top of `models.json`, stamped on every client the factory builds |
| `tenant` | the application's observability context: `set_observability_context(tags={"tenant": "acme"})` |
| `purpose` | a per-call hint, `provider_options={"purpose": "summarize"}`, removed before the request reaches the provider |
| difficulty level | `route_tier` on each line item and `served_by_tier` on the report |
| provider, model | `provider_engine` and `model` on each line item, `served_by` on the report |

All three tags also ride on every per-call event as `tag_service`,
`tag_tenant`, and `tag_purpose`, beside `tag_config_id`. Any other
dimension, such as a feature or an experiment arm, is a caller tag: see
`observability_tags` under Observability.

A failed attempt is a line item with no cost and no tokens; it still counts
as a call. When the provider billed the failed attempt, the exception has its
usage. The report then prices it and counts it in `billed_calls` and
`wasted_usd`, and its per-call cost event has `outcome: "error"`. This covers:

- a structured answer that could not be parsed or validated
  (`StructuredOutputValidationError`)
- a truncated structured answer (`StructuredResponseTokenLimitError`)
- a prompt Claude declined, when Anthropic bills it (`AiProviderRefusalError`)

The ledger records calls whether or not the observability middleware is on.

Anthropic and AWS do not bill a request Claude declined before any output when
the refusal's category is `cyber`, `cryptanalysis`, or `general_harms`, or when
it has no category. They bill every other refusal: one partway through an
answer, or one in the category `bio`, `frontier_llm`, or `reasoning_extraction`.
From 4.30.0 the record follows that rule on every call. The library counts a
category it does not know as billed.

An unbilled refusal has no cost and does not count in `billed_calls`. When the
call returns a result, its `usage` still holds the tokens the provider reported.

`unpriced_calls` counts the billed calls with no cost on record, so
`total_usd` understates the request by their cost. **Check it before you read
a `total_usd` of 0 as free.** A call is unpriced when:

- the registry has no price for the model, which includes images and video
  billed by the second
- the provider answered and reported no usage (counted from 4.28.0; before, the
  call looked free)
- the call ran a built-in tool with no price on record

Counting tokens is free, so from 4.28.0 it has no cost on record. Downloading a
finished video is not billed either. Gemini Omni is the exception: submitting
the video is free, and its cost is on the first call that fetches it.

A caller can leave a streamed answer before it ends, for example when a browser
tab closes. OpenAI and Bedrock report a stream's token counts at its end, and
Claude its output count, so those never arrive. The provider still bills the
call.
From 4.17.0 the library estimates what is missing from the text sent and
received, at four characters per token. The line item and the cost event carry
`estimated: true`, and the report counts such calls in `estimated_calls`. The
estimate is usually low: it leaves out attached images and documents, any
thinking the provider does not show, and text written after the caller left. It
prices all input at the full rate, since the cached share is unknown.

An engine that calls no model itself, such as a harness engine whose model
turns go through another service, records the dollars that service
reported. It sets `provider_reported_usd_cost` and
`provider_reported_cost_source` on its result summary, or
`reported_usd_cost` and `reported_cost_source` on the
`AiProviderRequestError` it raises. The line item and the per-call cost
event then carry that cost, with the reporting service as
`pricing_source`, no `pricing_effective_date`, and `pricing_confidence`
`reported` on the event.

When a request raises, its report is on the exception as
`exception.cost`. Read it there when one client serves many tasks at
once, since `client.last_request_cost` belongs to whichever request ended
last:

```python
try:
    router.send_conversation(messages)
except AiProviderRequestError as error:
    error.cost.total_usd     # every failed try, priced
    error.cost.calls         # one line item per try, with its fallback_reason
```

To roll several library calls into one logical request, such as a workflow
step, open the scope yourself. Nested scopes join the outer one, and the
clients inside keep no report of their own:

```python
from ai_api_unified import request_cost_scope

with request_cost_scope("summarize-contract") as scope:
    router.send_structured_output(prompt, response_model=Summary)
    router.send_prompt("One-line title for this summary.")
scope.report.total_usd      # both calls, every attempt behind them
```

When `emit_cost` is on, the outermost scope emits one `ai_api_request_cost`
event on the cost topic as it closes (normally or on an exception):
`request_id`, `operation`, `status`, `caller_id`, `session_id`,
`workflow_id`, `service`, `tenant`, `purpose`, `served_by`,
`served_by_tier`, `served_by_method`,
`total_usd`, `classifier_usd`, `wasted_usd`, `billed_calls`,
`failed_calls`, `unpriced_calls`, `estimated_calls`, `elapsed_ms`, and `calls` (a compact list
with `call_id`, `role`, `model`, `outcome`, `input_tokens`, `output_tokens`,
`reasoning_tokens`, `usd_cost`, `pricing_source`, `pricing_effective_date`,
`served`). The
`request_id` is the router's `route_id` when routed, and every per-call
event under the request carries it as `tag_request_id`, so the per-call
events and the total join on one key.

#### Your caller's request id (from 4.27.0)

A service that answers requests of its own can give the library its caller's
request id. Set it once per incoming request:

```python
from ai_api_unified import reset_request_id, set_request_id

token = set_request_id(incoming_request_id)   # for example an X-Request-Id header
try:
    result = client.send_prompt_with_result(prompt)
finally:
    reset_request_id(token)
result.cost.request_id                        # incoming_request_id
```

Every request record the library opens in that context then has this
`request_id`, and each provider call has it as `tag_request_id`. The records
keep their own `operation`, tags, and calls.

- A routed call uses your id as its `request_id`. The router's `route_id`
  stays on its events as `tag_route_id`.
- An id you pass to `request_cost_scope(request_id=...)` wins over it.
- Two library calls in one incoming request write two records with the same
  `request_id`. To get one record for both, open `request_cost_scope()`
  around them.
- `None` or a blank string clears the id, and the library generates ids again.
- The library reads the id when a request opens. A stream's request opens
  when you first read from the stream, so set the id in the context that
  reads it.

To read a call's record without opening the scope yourself, collect the
reports of the requests that close inside a block:

```python
from ai_api_unified import collect_request_cost_reports

with collect_request_cost_reports() as list_reports:
    vectors = embeddings_client.generate_embeddings(text)
report = list_reports[-1]                     # AIRequestCostReport
```

The list gets one report per request, in the order the requests closed.
Failed requests and response cache hits are in it. The list is complete
when the block ends: a request that closes later adds nothing. Use it for calls that
return no result envelope, such as embeddings, images, speech, and video.
`client.last_request_cost` holds the same report, but another request on the
same client can replace it.

#### Which model answered

From 4.26.0 each call in `calls` has two more fields, read from the provider's
answer:

- `provider_reported_model`: the exact model the provider says answered, such
  as a dated snapshot. `model` is still the one you asked for.
- `provider_response_id`: the provider's own id for the answer.

Each is `null` when the provider reported none or the call failed, except that
a failed Gemini speech call the provider billed keeps both. The library
never copies `model` into `provider_reported_model`, so `null` means unknown.

| Engine | `provider_reported_model` | `provider_response_id` |
| --- | --- | --- |
| `openai`, `azure-openai`, `openai-compatible` | `model` in the response | `id` in the response |
| `openai-responses` | `model` in the response | `id` in the response |
| `claude` | `model` in the message | `id` in the message |
| `google-gemini` | `model_version` | `response_id` |
| `bedrock` | `null`: Converse names no model | the AWS request id |
| `openai` embeddings | `model` in the response | `null` |
| Gemini 3.8 speech (from 4.33.0) | `model_version` | `response_id` |
| other embeddings, classification, images, videos, voice | `null` | `null` |

A streamed call reports the same values as a blocking one. The line item
(`report.calls[n]`), the per-call `ai_api_call_cost` event, and the
`ai_api_call_output` event have both fields. With `opentelemetry` on, the span
of a call that succeeded has them as `gen_ai.response.model` and
`gen_ai.response.id`.

One line can record several provider requests: `send_prompt` on the
`openai` engine asks again when an answer stops at the length limit and you
set no `max_response_tokens`. That line sums the usage of every request and
names the last one.

#### Keeping the request record

The library copies no prompt text, answer text, or exception message into
the request record. It writes ids, token counts, costs, times, and fixed
labels. A test (`tests/test_request_cost.py`) fails when someone
adds a field without that check.

Two kinds of value come from outside the library, and it stores them as
given: your `caller_id`, `session_id`, `workflow_id`, and tags, and the
provider's model name and response id. Keep prompt and answer text out of
the ids and tags you set.

To store each record, turn `emit_cost` on and attach a `logging.Handler` to
the cost topic. The library opens no database:

```python
import logging

class RecordStore(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        str_event, dict_fields = record.args
        if str_event == "ai_api_request_cost":
            save(dict_fields)  # your own insert: one row per request

logger_cost = logging.getLogger("ai_api_unified.observability.cost")
logger_cost.setLevel(logging.INFO)  # the observability `log_level`; INFO by default
logger_cost.addHandler(RecordStore())
```

Python drops INFO records unless a logger's level allows them, so set the
level as shown. The handler runs on the thread that made the request, so
hand slow writes to a queue. This shape of `record.args` holds while
`structured_fields` is off.

### PII Redaction

PII redaction is optional and requires one of:

- `middleware-pii-redaction`
- `middleware-pii-redaction-small`
- `middleware-pii-redaction-large`

Minimal config:

```json
"middleware": [
  {"name": "pii_redaction", "enabled": true,
   "settings": {"direction": "input_only"}}
]
```

Notes:

- `strict_mode: true` enables fail-closed behavior
- `balanced`, `high_accuracy`, and `low_memory` detection profiles are supported
- install a matching spaCy model separately, for example `poetry run python -m spacy download en_core_web_sm` for `balanced` or `poetry run python -m spacy download en_core_web_lg` for `high_accuracy`
- `middleware-pii-redaction-small` and `middleware-pii-redaction-large` are compatibility aliases for the same Python dependency set; the spaCy model is still installed as a separate build/runtime asset
- for no-egress images and Lambda-style deployments, install the spaCy model wheel into the build artifact (runtime model downloads need egress)
- recognizer customization is configured in the entry's `settings`

#### Conversations (from 4.19.0)

`send_conversation`, `asend_conversation`, and `send_structured_output` with
`messages` run while redaction is on. Before 4.19.0 they raised
`AiProviderConfigurationError`.

- **Input** (`input_only` or `input_output`): the library redacts the
  system prompt and every message you supply before the call. That covers
  user, system, and developer messages, a speaker's `name`, text files and
  their names, and tool results in each engine's format. The model's own
  earlier turns go back unchanged: the model only saw redacted text, and its
  provider checks the signatures on them. Images, PDFs, and audio keep their
  bytes, and the library redacts their titles and file names.
- **Output** (`output_only` or `input_output`): the library redacts the
  turn's `text` and `thinking_text`. From 4.20.3 it also redacts what
  built-in tools returned, on the turn and on `send_prompt_with_result`:
  each source's URL and title, and each tool call's input, output, and file
  names. It redacts a text file's contents too; images and other binary
  files keep their bytes. It leaves `raw_content` and `tool_calls` as the
  model wrote them, because `raw_content` goes back to the same provider on
  the next turn and a tool call's arguments are your tool's input.
- **Streaming**: `send_conversation_streaming` runs under `input_only`. When
  redaction covers output it raises `AiProviderConfigurationError`, since
  the library cannot redact text split across chunks.

The library sends a redacted copy and leaves your history list unchanged.

#### Prompts (from 4.20.0)

Under input redaction, `send_prompt`, `asend_prompt`, `strict_schema_prompt`,
`astrict_schema_prompt`, and `send_prompt_streaming` redact the system prompt
as well as the prompt: both the `system_prompt` argument and
`other_params.system_prompt`. Your parameters object stays unchanged.
`send_prompt_streaming` runs under `input_only` and raises
`AiProviderConfigurationError` when redaction covers output.

See [`docs/pii_redaction_design.md`](docs/pii_redaction_design.md) for the fuller contract and deployment tradeoffs.

## Structured Responses

Use `AIStructuredPrompt` together with `strict_schema_prompt(...)` when you want schema-validated structured output.

```python
from copy import deepcopy
from typing import Any

from ai_api_unified import (
    AIFactory,
    AIStructuredPrompt,
    StructuredResponseTokenLimitError,
)


class ContactExtraction(AIStructuredPrompt):
    name: str | None = None
    city: str | None = None

    @staticmethod
    def get_prompt() -> str:
        return "Extract the person's name and city from: Alice lives in Paris."

    @classmethod
    def model_json_schema(cls) -> dict[str, Any]:
        schema = deepcopy(super().model_json_schema())
        schema["properties"] = {
            "name": {"type": "string"},
            "city": {"type": "string"},
        }
        schema["required"] = ["name", "city"]
        return schema


client = AIFactory.get_ai_completions_client()

try:
    result = client.strict_schema_prompt(
        prompt=ContactExtraction.get_prompt(),
        response_model=ContactExtraction,
        max_response_tokens=2048,
    )
    print(result.name, result.city)
except StructuredResponseTokenLimitError as exc:
    print(exc)
```

Key behavior:

- structured prompts are provider-agnostic at the call site
- the library validates the response against your output schema
- undersized or truncated structured responses raise `StructuredResponseTokenLimitError`

`AIStructuredPrompt.send_structured_prompt(...)` is also available when you want the prompt to live on the model instance itself.

On Bedrock, `strict_schema_prompt` picks a request each model accepts. By
default it pre-fills the reply with a JSON code fence and stops at the closing
fence. Claude 4.6 and later reject that pre-fill, so Opus 4.6 and the
open-weight models use native structured output, and the rest (Sonnet 4.6,
Claude 4.7 and later, DeepSeek R1) send a plain request and extract the JSON
from the reply. Claude 4.7 and later also get no `temperature`, which they
reject.

The plain request takes images on Claude and is free of AWS's schema limits,
but nothing holds the reply to the schema until the library checks it. On a
Claude 5 model, call `send_structured_output` to have AWS enforce the schema.

## Testing

Regular test run:

```bash
poetry run pytest -m "not nonmock"
```

Live provider tests:

```bash
poetry run pytest -m nonmock -s -vv
```

Tests never read your own `models.json`: the suite blanks `AI_MODELS_CONFIG`.
Live tests that need a models config read `tests/fixtures/models_test.json`,
whose hard tier lists a model its own deny list rejects so the policy tests
prove the deny list bites. To run them against any file:

```bash
poetry run pytest -m nonmock tests/test_model_policy_nonmock.py tests/test_configured_models_nonmock.py -q -s --models-config ./models.json
```

Notes for live tests:

- install the matching provider extras first
- configure credentials in `.env`
- some tests may skip when a provider account lacks quota, a paid image tier, or an enabled cloud service

## Release and PyPI Publishing

The OSS repository publishes to public PyPI only.

Before publishing:

1. Bump the version in `pyproject.toml`.
2. Bump the version in `src/ai_api_unified/__version__.py`.
3. Bump the version in the `README.md` title heading (line 1).
4. Run `poetry run pytest tests/test_version_sync.py` to confirm all three agree.
5. Ensure the working tree is clean.
6. Ensure your PyPI token is configured for Poetry.

Publish with the checked-in script:

```bash
./publish.sh
```

The script:

- checks for uncommitted changes
- confirms the version
- removes old build artifacts
- builds the wheel and sdist locally
- fails before upload if built metadata contains direct URL requirements that PyPI rejects
- runs `poetry publish` only after metadata validation passes

After publishing, tag and push the release:

```bash
git tag v<version>
git push origin v<version>
```

## Troubleshooting

- An engine `must be configured explicitly` error: set that capability's `engine` in `models.json`.
- `AiProviderDependencyUnavailableError`: install the extra for the selected provider.
- Google auth errors: the OSS default is `providers.google.auth_method` set to `api_key`. If you switch to `service_account`, point `GOOGLE_APPLICATION_CREDENTIALS` at a valid local JSON credential file, and set `providers.google.project_id` and `providers.google.location`.
- Unexpected embeddings dimensions: leave `embeddings.dimensions` at `0` unless you intentionally want a non-default size.
- Google image generation or TTS failures in live tests often come from account or service state: a disabled cloud API, or missing paid-plan access. Check those before suspecting a library bug.
- `geo_residency: "US"` is a best-effort routing hint. Only providers that expose regional routing controls can honor it directly.

## License

This project is released under the MIT License.
