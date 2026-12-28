# Changelog

Notable changes per release, so consumers can gate on the package version.
Versions follow [semantic versioning](https://semver.org/); the authoritative
version lives in `pyproject.toml` (see the README release section).

## 4.33.0

### Added

- Speech calls carry a dollar cost. Text-to-speech on Google, ElevenLabs, Azure,
  and the older OpenAI models had none, and neither did speech-to-text through a
  voice client, so `total_usd` left them out. The README lists how each model is
  priced. Records already written do not change.
- The new Gemini 3.8 speech rates that Google starts on 2027-01-01 are on
  record. `get_model_pricing()` and new calls use them from that day (UTC).
  `AIModelPricing.upcoming` shows them before then, as `AIUpcomingRates`. Code
  that reads `DICT_MODEL_INFO` directly gets the old rates; call
  `get_model_pricing()` or `get_model_info()` instead.
- Gemini 3.8 speech calls record `provider_reported_model` and
  `provider_response_id`.

### Changed

- `use.pricing` in `get_model_catalog()` is set for speech models that had
  `null`. Its `unit` can be `character` or `minute`. The rate is then in
  `per_1m_characters_usd` or `per_minute_usd`, and `token_rates` is `null`.

### Fixed

- Speech that Gemini ends before the text does raises an error. It was returned
  as if it were whole. Blocked text raises `AiProviderRefusalError`, and any
  other early end raises `AiProviderRequestError`. A stream yields the audio it
  has first.

One speech model still has no cost: Azure publishes no price for the HD form of
the OpenAI voices.

## 4.32.1

### Fixed

- A Google speech call that gets no audio, or streamed audio in a format the
  library does not expect, raises `AiProviderRequestError` with `status_code`
  502. It raised a plain `RuntimeError`, which did not say the provider failed.
- A Gemini speech call whose text Gemini blocked raises
  `AiProviderRefusalError`.

Both are `RuntimeError`s, so existing handlers still catch them.

## 4.32.0

### Added

- `dialogue_to_voice()` on a voice client speaks a conversation in one request,
  each speaker in their own voice. It takes a list of `AIVoiceDialogueTurn` and
  a voice for each speaker. `stream_dialogue_chunks()` yields the audio as it
  arrives. Both have async twins. They work with `gemini-3.8-flash-tts` and
  `gemini-3.8-flash-lite-tts`, for up to two speakers. Other models raise
  `AiProviderCapabilityUnsupportedError`.
- `supports_multi_speaker` and `max_speakers` say whether a text-to-speech model
  can do this. They are on `AIVoiceCapabilities`, and on `use.speech` in
  `get_model_catalog()` for every text-to-speech model.

### Fixed

- A speech call on the Google engine counts as billed when Google returned the
  audio and the library could not convert it. The record had no billed call.

This release renames and removes nothing.

## 4.31.0

### Added

- `stream_audio_chunks()` on a voice client yields speech while the provider is
  still making it, so playback can start sooner. `astream_audio_chunks()` is the
  async twin. It works with `gemini-3.8-flash-tts` and
  `gemini-3.8-flash-lite-tts`, which return raw 24 kHz PCM. Other models raise
  `AiProviderCapabilityUnsupportedError`. Each stream writes a request cost
  record, also when the caller stops early.
- `AIVoiceCapabilities.supports_audio_chunks` says whether a model can do this,
  and `audio_chunk_format` names the format it returns.
- `use.speech` in `get_model_catalog()` says what each text-to-speech model can
  do, without building a client. It is `None` for other capabilities.

### Fixed

- `stream_audio()` on the Google engine speaks with `selected_voice` when you
  pass no voice. It used the first voice in the list.
- The Google engine now says `gemini-3.1-flash-tts-preview` retired on
  2026-12-18. It gave Google's earlier date, 2027-02-28.

`stream_audio()` still returns the audio whole on every engine. This release
renames and removes nothing.

## 4.30.0

### Added

- `AIBatchResultItem.uncharged` is `True` on a batch request that Claude
  declined and Anthropic does not bill. The item still holds the tokens the
  provider reported, so leave them out of a cost you work out yourself.
- `AiProviderRefusalError.usage` holds the tokens the provider bills for the
  declined request. It is `None` when the provider bills nothing.

### Fixed

- The record had the wrong cost for requests Claude declined, on the Claude API
  and on Bedrock. The provider bills one when Claude had started answering, or
  when its category is `bio`, `frontier_llm`, or `reasoning_extraction`. On the
  Claude API, `send_prompt()`, `asend_prompt()`, and `strict_schema_prompt()`
  recorded every refusal as free. All other calls, batches included, recorded
  every refusal as billed. The record now follows the provider's rule. A
  refusal in a category this release does not know counts as billed.

Requests to Claude on Bedrock now ask for the refusal's category, with
`additionalModelResponseFieldPaths: ["/stop_details"]`. The library adds it to
any paths you pass in `provider_options`. Bedrock takes ten paths, so if you
pass ten the library adds none and counts every refusal as billed.
This release renames and removes nothing.

## 4.29.0

### Added

- Voice clients write a request cost record for each call and keep it as
  `last_request_cost`: `text_to_voice()`, `stream_audio()`,
  `text_to_voice_with_emotion_prompt()`, and `speech_to_text()`. Before, a
  speech call was recorded only inside a caller's `request_cost_scope()`, and
  `speech_to_text()` was not recorded at all.
- `speech_to_text_with_fallback()` and its async twin write one record with a
  call for every engine they reached, failed ones included. Gemini calls carry
  a dollar cost. A model with no price on record counts in `unpriced_calls`.
- Transcriptions emit call events with the capability `speech_to_text`. The
  events and records hold the sizes of the audio and the transcript, never
  their content.
- `AITokenRates.audio_input_per_1m` is the rate for audio input where a model
  has one: $0.50 on `gemini-3.1-flash-lite` and $0.30 on
  `gemini-2.5-flash-lite`. `cached_audio_input_per_1m` is the rate for audio
  read from a cache: $0.05 and $0.03.
- When a voice client's `speech_to_text()` fails partway through long audio, the
  failed call counts as billed, and `unpriced_requests` says how many requests
  the provider had answered.
- A failed call records its `fallback_reason` even when the client raises the
  provider's own error, as Cloud Speech-to-Text does.
- `AITokenUsage.audio_input_tokens` and `cached_audio_input_tokens` hold the
  audio share of a Gemini call's input.

### Fixed

- Gemini completions priced audio attachments at the text rate on those two
  models, which understated their cost.
- `AISpeechToTextResult.output_tokens` left out Gemini's thinking tokens, which
  Google bills as output.
- Speech call events left out the caller's tags and the `request_id` that ties
  them to the request cost record.
- `strict_schema_prompt()` and `send_structured_prompt()` recorded an answer
  they could not use as free, though the provider bills it: one cut off at the
  token limit, or one that is not the JSON asked for. The failed call now
  carries its tokens and cost, and the error carries them as `usage`. On OpenAI
  Chat Completions and Bedrock, which ask again after invalid JSON, the cost
  covers every answer.
- A client with a model router left `last_request_cost` unchanged after those
  two calls. It now holds their record.

Where `emit_cost` is on, each speech call and transcription now also emits an
`ai_api_request_cost` event, so dashboards will show more requests.
This release renames and removes nothing.

## 4.28.0

### Added

- `get_batch_results()` and `run_batch()` write one request record with the
  cost of the whole batch, at Anthropic's batch rate of half the list price.
  Before, a batch wrote no record. The batch id is on the call as `batch_id`,
  on the record as a tag, and is the `request_id` unless `set_request_id()` set
  one. Each fetch adds a call with the full cost, so count one per `batch_id`.
- The library prices each batched request as the model that answered it.
  `AIBatchResultItem.provider_reported_model` names that model.
- `AIBatchResultItem.builtin_tool_uses` counts the built-in tools a request
  ran. Web searches add their regular fee, which has no batch discount.
- `unpriced_requests` on a call counts the batched requests its cost leaves
  out. It is on the per-call cost event too when it is above 0.
- A fallback chain and a router keep that record as their
  `last_request_cost`.

### Fixed

- A call the provider answered without reporting usage counted as free:
  `total_usd` 0 and `unpriced_calls` 0. It now counts in `billed_calls` and
  `unpriced_calls`. This covers images, speech, video, and any model that
  reports no usage. Their `total_usd` stays 0, so check `unpriced_calls` before
  you read 0 as free.
- `count_tokens()` recorded the counted tokens as a billed cost. Anthropic and
  AWS do not charge for it, so it now has no cost and writes no cost event.

Dashboards will show higher `billed_calls` and `unpriced_calls` for calls with
no usage, and less cost where a service counts tokens.
This release renames and removes nothing.

## 4.27.0

### Added

- `set_request_id()` sets the request id a service got from its own caller.
  Every request record the library opens in that context has it as
  `request_id`, and each provider call has it as `tag_request_id`. A routed
  call uses it too; the router's `route_id` stays a tag. A response cache hit
  uses it. An id passed to `request_cost_scope(request_id=...)` still wins.
  `reset_request_id()` restores the earlier id.
- `collect_request_cost_reports()` collects the report of every request that
  closes inside a block, failed requests and response cache hits included.
  It reads the record of a call that returns no result envelope (embeddings,
  images, speech, video) without opening `request_cost_scope()` around it.

This release renames and removes nothing. With no id set, request ids are
generated as before.

## 4.26.0

### Added

- Each provider call records which model answered. Two new fields sit beside
  `model` (the one asked for): `provider_reported_model`, the exact model the
  provider named in its answer, and `provider_response_id`, the provider's own
  id for the answer. Both are `null` when the provider reported none, and
  `model` is never copied into them.
- The fields are on each line item of the request record
  (`report.calls[n]`, and `calls` in the `ai_api_request_cost` event), on the
  `ai_api_call_cost` and `ai_api_call_output` events, and on the spans of
  calls that succeeded as `gen_ai.response.model` and `gen_ai.response.id`.
  Structured log records export both by default.
- The `openai`, `azure-openai`, `openai-compatible`, `openai-responses`,
  `claude`, and `google-gemini` engines report both, blocking and streamed.
  `bedrock` reports the AWS request id and no model, because Converse names
  none. OpenAI embeddings report the model.
- The README shows how to store each request record with a logging handler on
  the cost topic.
- A test fails when the request record gains a field that was not checked to
  hold no prompt text, answer text, or exception message.

This release renames and removes nothing. `model` and `model_version` keep
their values.

## 4.25.0

### Added

- `send_structured_output` works on the Claude 5 models on Bedrock: Fable 5.1
  and 5.2, Opus 5, 5.5, and 5.6, Sonnet 5, 5.5, and 5.6, and Haiku 5.5. The
  library refused them before calling AWS.
- Those nine models can classify on the `bedrock` and `anthropic` engines, and
  `get_model_catalog()` lists that use for them.
- The README gives AWS's limits for structured output: 12 optional fields, 16
  fields with more than one type, and about 90 seconds for the first call with
  a new schema.

### Changed

- Structured output on Bedrock waits up to 150 seconds for an answer, up from
  boto3's 60, because AWS can take about 90 to prepare a new schema. A
  `request_timeout_seconds` or `bedrock_client` you pass still decides.

`strict_schema_prompt` sends the same requests as before. On Claude 5 it still
sends a plain one, so it keeps taking images, the call's thinking level, and
schemas past those limits.

## 4.24.0

### Added

- Each model in `get_model_catalog()` has a `description` to show to a person,
  such as "Text-to-speech model optimized for quality" for `tts-1-hd`.
  `description_source` is `published` when the text is quoted from the page in
  `description_url`, and `library` when nothing usable is published and the
  text is this library's sentence for the capability. 162 of the 186 models
  have a quoted description. The other 24 are retired.
- Each use has a `purpose`: what its capability is for, the same sentence for
  every model.
- `descriptions_checked_on` on the catalog is the day the quotes were last
  compared with their pages. `scripts/check_model_descriptions.py` does the
  comparison.

## 4.23.1

### Fixed

- ElevenLabs transcription sends `scribe_v2`. `scribe_v1` stays deprecated,
  with no end date, and names `scribe_v2` as its replacement. Strict
  deprecations no longer block ElevenLabs transcription.
- The README lists both Google speech-to-text models: `gemini-3.5-flash-lite`
  by default, and `cloud-speech-to-text` for a service account.

## 4.23.0

### Added

- `get_model_catalog()` returns every engine and model the library supports,
  retired models included. Engines carry their provider, default model, and
  whether their models are known. Models carry their status, sunset date,
  replacement, and, for each capability, the engines that run them and the
  price. It needs no keys, no installed extras, and no network.
- Each engine's model list and default now live in `engine_models.py`, which
  imports no provider SDK. The lists and defaults are unchanged, and the names
  the engine modules export still import from there.

### Changed

- Bedrock image and video clients now fail at construction with
  `AiProviderConfigurationError`. AWS ended Nova Canvas and Nova Reel on
  2026-09-30 and names no replacement. Use the `openai` or `google-gemini`
  image engine and the `google-gemini` video engine.
- `zai.glm-4.7` and `zai.glm-4.7-flash` are deprecated: AWS ends both on
  2027-03-30. ElevenLabs `scribe_v1` is deprecated with no end date. Each logs
  a warning once per process. With strict deprecations on, each is refused, and
  for `scribe_v1` that means all ElevenLabs transcription.
- `gemini-embedding-001` stays active. Its record now carries 2028-05-14, the
  earliest day Google may shut it down, and its replacement.

### Fixed

- Retired and deprecated models are now caught on Bedrock images, Bedrock
  video, Nova Sonic, and speech to text. A retired model in a speech-to-text
  fallback chain moves the chain to the next engine.
- `ai_api_unified.__version__` stays a string. Turning on OpenTelemetry
  instrumentation replaced it with the module of the same name.
- The README said every Bedrock model except Nova can classify. Of the models
  the library lists for Bedrock, only Ergo, DeepSeek V3.2, Qwen, and GLM can.
  The code is unchanged.

## 4.22.0

### Added

- Models: `claude-opus-5-6` and `claude-sonnet-5-6`, and on Bedrock
  `us.anthropic.claude-opus-5-6` and `us.anthropic.claude-sonnet-5-6`. They
  cost the same as the 5.5 models, which stay available. No default model
  changes.
- Both 5.6 models can stop with `schema_enforcement_failed` when the output
  never matched a structured output schema or a strict tool. The `claude`
  engine raises `StructuredOutputValidationError` and hands over no finished
  turn or tool calls. The call is still metered, with the fee of any built-in
  tool that ran. A fallback chain that opts into `INVALID_OUTPUT` tries its
  next model.
- A stream learns of the failure only at its end. Text and thinking pieces
  already sent stay with the caller, who has to discard them, and a chain
  does not switch models once a piece has gone out.

### Upgrade note

- Thinking is always on for both 5.6 models, so `thinking="off"` runs at `low`.
  On Sonnet 5.5, `off` still turns it off.
- Claude Opus 5.6 needs 30-day data retention on the Anthropic account. Under
  zero data retention, keep `claude-opus-5-5`.

## 4.21.0

### Added

- Google Vertex settings fall back to the google-genai SDK's standard
  variables when the library's own are unset: `GOOGLE_GENAI_USE_VERTEXAI`
  (`true` or `1`) selects the Vertex service-account/ADC method,
  `GOOGLE_CLOUD_PROJECT` gives the project, and `GOOGLE_CLOUD_LOCATION`
  gives the location. `GOOGLE_AUTH_METHOD`, `GOOGLE_PROJECT_ID`,
  `GOOGLE_LOCATION` and `providers.google.*` in `models.json` always win.
  This covers every Google engine and the model-check probe, because they
  all read these settings through `EnvSettings`.

### Upgrade note

- A service that sets the standard variables but not the library's own can
  change behavior on upgrade. With `GOOGLE_GENAI_USE_VERTEXAI=true` it moves
  from the Gemini API key to Vertex. With `GOOGLE_CLOUD_LOCATION` set it uses
  that region instead of the library default. Set `GOOGLE_AUTH_METHOD` and
  `GOOGLE_LOCATION` before you upgrade to keep the old behavior.

## 4.20.4

### Fixed

- With input PII redaction on, the router's classifier now gets the
  redacted text. Before, it got the caller's original prompt or last
  message, so the classifier's provider saw personal data the answering
  model never did. This covers `send_prompt`, `send_conversation`, their
  async versions, and `classify_route`.
- `submit_batch` on Claude redacts each request's system prompt under input
  PII redaction, as it already did the prompt. Before, a system prompt
  that named a person reached Anthropic as written.
- Claude batch calls (`submit_batch`, `get_batch`, `get_batch_results`,
  `cancel_batch`) raise `AiProviderRequestError` with the provider's status
  when the Anthropic SDK reports a failure, as every other Claude call
  does. Before, they raised the SDK's own errors.

## 4.20.3

### Fixed

- Output PII redaction now covers what built-in tools returned. Before,
  under `output_only` or `input_output`, the library redacted only a turn's
  `text` and `thinking_text`, so a name in a search result, a fetched
  page's title, or a code run's output reached the caller. The library now
  redacts each source's URL and title and each built-in tool call's input
  (keys included), output, and file names, on the conversation turn and in
  the report `send_prompt_with_result` returns. It redacts a text file's
  contents too; images and other binary files keep their bytes, as media does under
  input redaction. `builtin_tool_uses` holds only counts, so it is
  unchanged.

## 4.20.2

### Fixed

- A fallback chain builds each model once when two calls reach it at the
  same time. Since 4.20.1 a pinned async call builds its model on a worker
  thread while the event loop keeps running other calls on the same chain,
  so both could build it at once. If one of those builds failed after the
  other succeeded, the chain marked the model as unbuildable and skipped it
  for the rest of the process. Each model now has its own build lock;
  builds of different models do not wait on each other, and a built model
  takes no lock.

## 4.20.1

### Fixed

- `UnifiedLlm` no longer blocks the event loop. It built its client on the
  loop on the first call, about 1.6 seconds in a fresh process and 0.4
  seconds for each new instance after that, during which every other
  request on that loop waited. The build now runs on a worker thread.
  Measured live, the longest freeze dropped from 1.6 s to 23 ms on a first
  turn and from about 0.4 s to 16 ms on later ones.
- An async call pinned to a model the fallback chain has not built yet
  builds it on a worker thread, through a router or a single chain alike.
- The async call path no longer looks up the provider organization on the
  event loop. The lookup can be a network call (OpenAI's account API), made
  once per client; it now runs on a worker thread, under a per-client lock so
  calls that start together make one lookup.
- The router's async calls no longer build a tier's client on the event
  loop: the first call routed to a tier builds it on a worker thread. Two
  calls that reach an unbuilt tier at once build it once.

## 4.20.0

### Added

- Python 3.14 support. `requires-python` is now `>=3.11,<3.15`, and CI tests
  3.11 through 3.14. Every extra installs on 3.14 from prebuilt wheels.
- Optional `task_type` for the Gemini embeddings client: set
  `embeddings.task_type` in `models.json` or pass
  `GoogleGeminiEmbeddings(task_type=...)`. `gemini-embedding-001` returns
  different vectors per task type, so a stored index stays valid only when
  queries and documents use the task type that built it;
  `gemini-embedding-2` accepts the field and returns the same vectors. The
  value goes to the API as given, for example `SEMANTIC_SIMILARITY`, on
  single, batch, and multimodal requests. When it is not set, requests have
  no `task_type`, as before. The response cache keys on it.

### Changed

- `send_prompt_streaming` and `asend_prompt_streaming` now stream under
  `input_only` PII redaction, with the prompt redacted before the stream
  opens, the same as streamed conversations since 4.19.0. They used to raise
  `AiProviderConfigurationError` whenever redaction was on. They still raise
  when redaction covers output.
- Under input PII redaction, the prompt calls (`send_prompt`,
  `asend_prompt`, `strict_schema_prompt`, `astrict_schema_prompt`, and
  `send_prompt_streaming`) now redact the system prompt, both the
  `system_prompt` argument and `other_params.system_prompt`. They redacted
  only the prompt before, so a name in the system prompt reached the
  provider. The caller's parameters stay unchanged.
- Conversation redaction covers three more fields under input redaction:
  `system` and `developer` messages in the history, a user, system, or
  developer message's `name` (the speaker; a tool's `name` stays), and the
  title, context, and file name of a PDF, image, or audio part, whose bytes
  stay as given. Redacted names keep to the characters each provider
  accepts, such as `REDACTED_NAME` for an OpenAI speaker and
  `[REDACTED NAME] resume` for a Bedrock document.
- The `similarity_score` extra allows `numpy>=2.2.6,<3` instead of exactly
  2.2.6, which has no 3.14 wheel.
- On Python 3.14 only, four dependencies start at a release with 3.14
  wheels, so nothing compiles from source: numpy 2.3.2, Pillow 11.3.0,
  PyYAML 6.0.3, and spaCy 3.8.16, excluding spaCy 3.8.20, which shipped no
  3.14 wheels. Python 3.11 to 3.13 keep their old minimums.

## 4.19.0

### Changed

- PII redaction now covers conversations. `send_conversation`,
  `asend_conversation`, and `send_structured_output` with `messages` used to
  raise `AiProviderConfigurationError` while redaction was on. Now the
  system prompt and the caller's messages (user text, text files and their
  names, and tool results, in every engine's format) are redacted before
  the call, and the model's own turns go back unchanged. With output redaction, the turn's `text` and `thinking_text`
  are redacted.
- `send_conversation_streaming` runs under `input_only` redaction. It still
  raises when redaction covers output, and so do the fallback and router
  clients.
- `ai_api_unified.adk.UnifiedLlm` answers in one response when redaction
  covers output.

## 4.18.0

### Added

- `ai_api_unified.adk.UnifiedLlm`, a Google ADK model class. An ADK agent
  calls models through ai-api-unified in the same process, with its routing,
  fallback, cost reporting, and allow and deny lists. Tool calls, streaming,
  thinking, output schemas, and model pins work. The class keeps nothing
  between calls: each turn's history travels in the ADK session, so a new
  instance on another server continues the conversation. Install the `adk`
  extra (google-adk 2.10.0 or later).
- `ai_api_unified.conversation_replay`: packs a conversation turn into one
  string and unpacks it, for callers that store history in their own format.
  Plain turns use the v2 encoding of ai-api-unified-http's conversation
  tokens. A turn holding bytes, such as Bedrock's encrypted reasoning, uses
  a v3 token that brings the bytes back unchanged.

## 4.17.0

### Fixed

- A streamed answer its caller leaves early is now recorded with a cost.
  OpenAI and Bedrock report a stream's tokens at its end, so these calls had
  none, though the provider bills them. The library estimates the tokens from
  the text sent and received. The line item and the cost event carry
  `estimated: true`, and the request report counts them in `estimated_calls`.
- OpenAI's prompt-cache writes are billed. From GPT-5.6 on they cost 1.25x the
  input rate (2.5x for a 12-hour entry), and the library priced them as plain
  input. The counts are in the new `cache_write_30m_tokens` and
  `cache_write_12h_tokens` fields.
- Long prompts now cost what the provider charges. Claude Haiku 5.5 charges 5x
  above 100K prompt tokens, Gemini 3.1 Pro charges 2x input and 1.5x output
  above 200K, and OpenAI from GPT-5.4 on does the same above 272K. The library
  had those prices and always used the base ones. `compute_completion_cost`
  follows the same rule, so pass it one request at a time and not a sum.
- Claude 5.x and Nova 2 Lite on Bedrock had no price, so their calls had no
  cost. Nova 1 cache reads and writes are priced too.
- The Google video engine works again. Google shut down every model it offered
  on 2026-10-22.
- A Veo video made on Vertex AI can be saved. The download failed before, after
  the video was billed.
- On `openai-responses`, GPT-6.2 and later never read the system prompt from
  the prompt cache, because OpenAI places the `instructions` field after the
  input for them. The library sends those models the system prompt as a
  developer message at the start of the input.

### Added

- Models: `gpt-6.3-astra`, `gpt-6.2-astra`, `gpt-6.2-sol`, `gemini-4-neon`,
  `gemini-nano-banana-3`, `gemini-omni-1.2-flash` (video), the Vertex AI Veo
  models `veo-3.1-generate-001`, `veo-3.1-fast-generate-001`, and
  `veo-3.1-lite-generate-001`, and, on Bedrock, `us.zai.glm-5.4`,
  `global.zai.glm-5.4`, `us.zai.glm-5.3`, and `global.zai.glm-5.3`.
- A Gemini Omni Flash video has a cost, recorded once, when it is saved.
- Thinking level `max` on Gemini 4 Neon and Hydrogen, sent as `XHIGH` when the
  installed `google-genai` has it.

### Changed

- Every OpenAI call is sent with `store: false`, so OpenAI does not keep it for
  later retrieval. It kept Responses API calls for 30 days before. If you read
  calls back by id or use `previous_response_id`, pass
  `provider_options={"store": True}`. A generated image in the history is
  replayed as image content, since its id no longer resolves.
- The default Google video model is `gemini-omni-1.2-flash`. It refuses settings
  it lacks, such as `seed`, `negative_prompt`, and `num_videos` above 1.
- `output_gcs_uri` on a Veo request needs `download_outputs=False`.
- The `veo-3.1-*-preview` models are retired and raise
  `AiProviderConfigurationError` when a client is built.
- New deprecation warnings, with each model's last day: `gemini-4-argon`
  (2026-12-15), `claude-opus-4-5` (2027-01-22), `us.deepseek.r1-v1:0`
  (2027-03-30), and `gpt-5.1` and `gpt-5.3-codex` (2027-04-01). Google moved
  `gemini-3.1-flash-tts-preview` up to 2026-12-18.
- `gpt-5.6-sol` costs $5 in and $30 out per 1M tokens, up from $4 and $20.
  `gemini-2.5-pro` and `gemini-3.5-flash` have the prices of the models that
  now answer them.
- Gemini 3.7 Flash no longer offers `minimal` thinking; Google refuses it.

## 4.16.1

### Fixed

- Nova 2 failed on every call at `high` thinking, because AWS rejects an
  output limit there and the library always sent one. It now leaves the limit
  out, and logs a warning if the caller set one. An answer at `high` can run to
  128K tokens; use `medium` to keep a limit.
- A Nova 2 call at `high` waits up to 60 minutes for the answer, as AWS
  recommends, and not the AWS SDK's 60 seconds. `request_timeout_seconds` and a
  caller's own `bedrock_client` still decide when given.
- `strict_schema_prompt` failed on Nova 2 unless thinking was set to `off`.
  The library starts the answer itself there, which Nova 2 refuses while it
  thinks. Such a call now runs with thinking off, as on Claude, and
  `last_thinking` says so.
- Azure deployments mapped to a model OpenAI has retired are no longer refused.
  Azure sets its own retirement dates, and still serves `gpt-4.1-nano`, for
  example.

### Changed

- These models no longer exist at their providers, and now raise
  `AiProviderConfigurationError` with a replacement when a client is built.
  Before, the first call failed: `gpt-5`, `gpt-5-mini`, `gpt-5-nano`,
  `gpt-image-1.5`, `gpt-image-1-mini`, `claude-sonnet-4-5`, and, on Bedrock,
  `amazon.nova-premier-v1:0` and
  `us.anthropic.claude-3-5-haiku-20241022-v1:0`.

## 4.16.0

### Added

- `send_conversation_streaming` and `asend_conversation_streaming` send text
  as the model writes it on the `openai`, `openai-responses`, `google-gemini`,
  and `bedrock` engines, and on Azure and the OpenAI-compatible engines.
  Before, only `claude` did, and the others sent the whole answer as one
  piece. `event.thinking` arrives the same way. The finished turn is the one
  `send_conversation` returns, so callers change nothing.
- `send_prompt_streaming` with built-in tools gains the same on
  `openai-responses`, `google-gemini`, and `bedrock`.

### Changed

These apply to streamed conversations, and to streamed prompts with built-in
tools, on the engines above.

- A fallback chain or router moves to another model only before the first
  event. A failure partway through an answer now reaches the caller. Before,
  these engines sent nothing until the answer was complete, so a chain could
  still switch.
- Bedrock needs the `bedrock:InvokeModelWithResponseStream` permission. A role
  with only `bedrock:InvokeModel` gets an `AiProviderRequestError` with status
  403. `send_conversation` is unaffected.
- OpenAI may refuse to stream some models for an organization it has not
  verified. `send_conversation` is the way around it.
- A stream that ends early raises `AiProviderRequestError`, and so does a turn
  that stopped in the middle of a tool call. When the provider reported the
  tokens, the call is still metered.
- `request_timeout_seconds` limits the wait for each piece, not the whole
  answer.
- A turn the caller stops reading early is metered with the tokens reported so
  far. OpenAI and Bedrock report them only at the end, so such a call shows no
  tokens.

### Fixed

- On Bedrock, a blank system prompt failed, because Converse refuses an empty
  text block. The request now leaves the block out.
- On Bedrock, `AITurnResult.text` left out text that arrived together with its
  citations.
- On `claude`, a turn Claude refused just as it started a tool call returned
  that call with empty input. It now raises `AiProviderRequestError`, as a
  tool call cut off by `max_response_tokens` does.

## 4.15.0

### Added

- Built-in tools: a model can use the tools its provider defines. Pass
  `builtin_tools=[...]` to `send_conversation`, `asend_conversation`,
  `send_conversation_streaming`, or `asend_conversation_streaming`, or set
  `AICompletionsPromptParamsBase(builtin_tools=[...])` on a one-shot prompt.
  The kinds the provider runs are `web_search`, `web_fetch`,
  `code_execution`, `file_search`, `image_generation`, `maps`, `mcp`,
  `tool_search`, and `advisor`. The kinds your code runs are `shell`,
  `text_editor`, `apply_patch`, and `memory`.
- `AIBuiltinTool.native_tool(...)` offers any other provider tool by its
  provider name.
- `completions.builtin_tools` in `models.json` holds an allow list and a deny
  list of `engine:kind` patterns. Deny wins, and with no list every tool is
  allowed. A denied tool is left out of `capabilities`, and a call that offers
  it raises `AiBuiltinToolDeniedError`. The top-level model lists cover the
  model an `advisor` runs.
- `completions.require.capabilities` accepts `builtin_tool:<kind>`.
- `capabilities.builtin_tools` lists the kinds a model has.
  `capabilities.builtin_tool_specs` describes each one: who runs it, its
  options, and whether it can share a turn with your own tools.
  `capabilities.supports_native_builtin_tools` says whether the engine takes a
  provider tool by name. The `claude`, `openai-responses`, `google-gemini`,
  and `bedrock` engines have built-in tools.
- `AITurnResult` and `AIPromptResult` report `builtin_tool_uses` (how many
  times each kind ran), `sources` (the pages the answer cites, as
  `AISource`), and `builtin_tool_calls` (each use with its input, output, and
  files).
- `send_prompt_streaming` returns an `AIPromptStream`, and
  `asend_prompt_streaming` an `AIAsyncPromptStream`. Both still yield the text
  pieces, and both report the same three fields once the stream has ended.
- `AIToolCall.builtin_tool` names the kind when the model asks your code to
  run a built-in tool.
- `AITool.defer_loading` keeps a tool out of the model's context until
  `tool_search` finds it.
- `AIRequestCostLineItem` reports `builtin_tool_uses`, `builtin_tool_usd`,
  `builtin_tool_unpriced`, and `turn_id`. The provider's fee for each use is
  part of `usd_cost` and `total_usd`. `AIRequestCostReport` sums the uses and
  the fees. The `ai_api_call_cost` event and the `calls` of the
  `ai_api_request_cost` event carry the same four fields.
- `AIFinishReason.PAUSED` (`"paused"`), for a Claude turn that is still
  paused after the library's 5 resumes.
- `AITurnResult.container_id`, the sandbox a Claude turn ran code in. The next
  call of an unfinished turn continues in it.
- `AiProviderRefusalError` and `AiProviderTurnPausedError`, both
  `RuntimeError`s, for a prompt that has no answer to return.

### Changed

- Claude's `pause_turn` stop reason reported `finish_reason` `"complete"`.
  The `claude` engine now resumes a paused turn, up to 5 times, and returns
  the whole turn. A turn it cannot finish reports `"paused"`. The resumed
  calls share one cost report.
- A request Claude declines raises `AiProviderRefusalError` on the prompt and
  structured paths, which raised a plain `RuntimeError`.
- The response cache never stores or serves a call that offers a built-in
  tool.
- The `prompt_injection` guardrail checks the output of the built-in tools your
  code runs on the `openai-responses` engine, as it checks other tool results.
- A fallback chain skips a candidate that cannot serve the call's built-in
  tools with the options set.
- `unpriced_calls` also counts a call that ran a built-in tool with no price
  on record.
- `strict_schema_prompt` raises `AiProviderCapabilityUnsupportedError` when
  its parameters offer a built-in tool.
- `provider_options` drops `mcp_servers`, which adds a provider's tools outside
  `builtin_tools`.

### Fixed

- A streamed call that the caller stops reading records its cost in the
  request's cost report. The report was built before the call ended, so the
  cost was missing.

## 4.14.1

### Fixed

- `speech_to_text` on the `google` and `openai` voice engines raises
  `AiProviderDependencyUnavailableError` when ffmpeg or ffprobe is missing, so
  a fallback chain tries its next engine. `google` raised `FileNotFoundError`
  and `openai` raised `RuntimeError`, which stopped the chain.

## 4.14.0

### Added

- The `openai` voice engine speaks with `gpt-realtime-2.1-mini` and
  `gpt-realtime-2.1`, the models OpenAI names to replace `tts-1`, `tts-1-hd`,
  and `gpt-4o-mini-tts`, which shut down on 2027-01-06. The library checks that
  each text was read as written, reads a piece that differs again, and raises
  `AiProviderRequestError` when it stays wrong.
- Voices Ballad, Cedar, Marin, and Verse, on those two models.
- Calls to those two models carry token counts and a dollar cost.

### Changed

- The `openai` voice engine's default model is `gpt-realtime-2.1-mini`. Name
  `tts-1-hd` to keep the earlier one until it shuts down, or when `base_url`
  points at a server without the Realtime API. With the new default:
  - The default audio format is WAV. It was FLAC. MP3, Opus, AAC, and FLAC need
    the `voice` extra and `ffmpeg`.
  - The voices Fable, Nova, and Onyx are not available.
  - The speaking rate goes up to 1.5. It went up to 4.0.
- The `openai` extra installs `websockets`.
- `compute_adjusted_speed` stays within the selected model's speaking rates.

## 4.13.0

### Added

- The speech model can be chosen. `AIFactory.get_ai_voice_client()` and
  `AIVoiceFactory.create()` take `model_name`, and `models.json` takes
  `voice.model`. It works on `openai`, `google`, and `elevenlabs`. On `azure`
  the voice decides the model, so a model name is refused.
- A model the engine does not list raises `AiProviderConfigurationError`. The
  same mistake in `voice.model` raises `AiProviderConfigurationValueError`.
- The allow and deny lists apply to voice, and a named OpenAI speech model
  goes through the configured-model check. On `azure` a rule such as
  `azure:neural_hd` refuses that family's voices when a call uses one, in SSML
  too.
- `gpt-4o-mini-tts` takes `text_to_voice_with_emotion_prompt`.
- `AIVoiceBase.model_name`: the model a voice client speaks with.

### Changed

- OpenAI's `tts-1`, `tts-1-hd`, and `gpt-4o-mini-tts` are marked deprecated.
  OpenAI shuts them down on 2027-01-06. Building the `openai` voice engine
  logs a warning, and raises when `strict_deprecations` is on.
- A voice engine's default model that the deny list names is refused. One
  missing from a non-empty allow list still works and logs a warning. The
  Google voice engine is `google` in both lists, not `google-gemini`.
- A configuration problem found while building a voice client, such as an
  `http://` base URL, raises `AiProviderConfigurationValueError`, as it does
  for the other capabilities. It is still an `AiProviderConfigurationError`.
- A models document passed on the call decides the voice engine and model by
  itself, as it does for completions. The `AI_VOICE_ENGINE` environment
  variable no longer overrides it or fills it in.
- Google speech models report no speaking-rate range. They published 0.25 to
  2.0 and ignored the rate.

### Fixed

- `atext_to_voice` raised `TypeError` on every voice engine. Without a voice
  or format it uses the client's own.
- A call without a voice on `azure` was sent as `en-US` whatever language the
  client's selected voice speaks. `selected_voice` now keeps the voice's
  locale, on every engine.
- ElevenLabs `text_to_voice` takes `speaking_rate`. It raised `TypeError`,
  although the engine published a range of 0.7 to 1.2. Its capabilities also
  list its audio formats now.
- `tts-1` and `tts-1-hd` no longer get delivery instructions, which they
  ignore.
- `models_sample.json` allows the voice and speech-to-speech engines it
  configures.

## 4.12.1

### Fixed

- Claude Opus 4.6 and Sonnet 4.6 on Bedrock answer with thinking on, which is
  the default. `send_prompt` and `send_prompt_streaming` on both, and
  `strict_schema_prompt` on Sonnet 4.6, sent a temperature that Claude
  rejects while thinking, so every call was a 400. The temperature and `topP`
  are now left out when thinking is on.
- `send_prompt` and `send_prompt_streaming` work on Claude 4.5 and 4.6 models
  on Bedrock with thinking off. They sent a temperature and a `topP`, which
  these models reject together. Claude now gets the temperature alone. On the
  4.5 models this also failed at the default thinking level when
  `max_response_tokens` was too small to think in.

## 4.12.0

### Added

- `AiModelRequiredError`: no model was named for an engine that has no
  default (`azure-openai`, `openai-compatible`), and none is configured for
  it. A server can answer it as a bad request, apart from a broken
  deployment.

### Changed

- That case raised `AiProviderConfigurationValueError`. The new type is also
  an `AiProviderConfigurationError` and a `ValueError`, so handlers for those
  two keep working. A handler that names `AiProviderConfigurationValueError`
  needs the new type to catch a missing model.

### Fixed

- Cases the 4.11.1 fixes missed:
  - A `deny` pattern that names a model now also applies to the default model
    of an image or video engine.
  - `azure-openai` and `openai-compatible` never take the process's
    `COMPLETIONS_MODEL_NAME` when a per-call `config` names no model.
  - A classifier built with a per-call `config` never takes the process's
    completions model or `classifier.thinking` for what the config leaves
    unset.
  - Claude's structured output accepts nullable objects, nullable strings
    with an unlisted `format`, and nodes that hold both `oneOf` and `anyOf`.

## 4.11.1

### Fixed

- An engine override with no model uses that engine's default model. Before,
  the factories filled in the configured model even when it belonged to
  another engine, so `get_ai_speech_to_speech_client(
  speech_to_speech_engine="openai-realtime")` on a Nova Sonic configuration
  asked OpenAI for `amazon.nova-2-5-sonic`. The fix covers completions,
  embeddings, classifiers, videos, and speech-to-speech, and a fallback that
  names an engine without a model.
  - `openai` and `openai-responses` still share a configured model, as do the
    Bedrock engines.
  - A model configured with no engine still goes to the engine the call names.
  - `azure-openai` and `openai-compatible` have no default model. Overriding
    to one of them without `model_name` now raises while the client is built.
  - A per-call `config` that names no completions model gets the engine's
    default, not the process's `COMPLETIONS_MODEL_NAME`.
- A `deny` pattern that names a model also applies when that model is the
  engine's default and the call named none. Before, only an engine-wide
  pattern such as `claude:*` matched a default.
- Structured output on Claude accepts schemas with keywords Claude rejects.
  `maxItems`, `minItems` above 1, `minimum`, `maximum`, and similar limits
  were a 400. They now move into the field's `description`, and `oneOf`
  becomes `anyOf`. A `response_model` still enforces every limit on the
  answer; a raw `response_schema` does not, so check the answer.
- Claude on Bedrock gets the same schema treatment, including
  `additionalProperties: false` on every object, which Bedrock requires. The
  other Bedrock models accept these keywords, so their schemas are sent
  unchanged.

## 4.11.0

### Added

- `observability_tags(tags)`, a context manager in `ai_api_unified.middleware`,
  adds caller tags to the calls made inside its block. Wrap one call to tag
  one call. Each tag appears as a `tag_<name>` field on every event those
  calls emit (input, output, error, and cost) and in the request's cost
  report. Tags are never sent to a provider and are not part of the
  response cache key. A call tagged inside a larger `request_cost_scope`
  keeps its tags in its own result's `cost.tags`; the request's shared
  report keeps only the request's tags.
- `validate_observability_tags(tags, *, extra_reserved_keys=())` checks
  tags against the rules `observability_tags` applies:
  - at most 20 tags
  - names are 1 to 64 lowercase letters, digits, or `_`
  - values are strings, numbers, or booleans, at most 128 characters as text
  - names the library sets itself (`RESERVED_OBSERVABILITY_TAG_KEYS`) are
    refused

  A broken rule raises `AiObservabilityTagError`, a `ValueError` whose `key`
  names the tag, so a service that takes tags from its own clients can
  refuse bad input by name.
- `tag_*` in `structured_field_allowlist` exports every `tag_<name>` field,
  since caller tag names are not known in advance.
- OpenTelemetry spans carry each allowed tag as `ai_api_unified.tag.<name>`.
  Tags never label metrics.

### Fixed

- A call's per-call purpose hint (`provider_options={"purpose": ...}`) now
  reaches its own result's `cost.purpose`, and `last_request_cost.purpose`
  when guardrails are on. Before, a call that joined a larger request, or
  ran with guardrails on, reported the purpose the context held instead.

## 4.10.1

### Fixed

- A Gemini model that Google does not serve (404) raises
  `AiProviderRequestError` with `status_code=404` while `get_client` builds
  the client, the same error a 404 raises on a request. 4.10.0 raised
  `AiProviderConfigurationValueError`, which a service such as the HTTP
  gateway reads as a deployment fault, so the gateway blamed the deployment
  for a caller's misspelled model name. The fallback reason is
  `MODEL_UNAVAILABLE`. `provider_engine` names the engine: its
  `PROVIDER_ENGINE_TOKEN`, or for the embeddings, images, videos, and voice
  engines, the name they report to observability. The factory and the
  router pass the error through unchanged, and the router still skips a
  classifier that raises it.
- `AIGoogleBase.get_client` keeps the type and status of any library error
  it raises, rather than only configuration errors.

## 4.10.0

### Added

- Classification engine `google-gemini-decisions`, on Google's Gemini
  Decisions API and its model `gemini-decision-1`. It answers choice (up to
  255 options), predicate, and score questions with calibrated
  probabilities, sync and async, and bills input tokens only, at $0.10 per
  1M. Only the Gemini Developer API serves it, so the engine authenticates
  with `GOOGLE_GEMINI_API_KEY` even when `GOOGLE_AUTH_METHOD` is
  `service_account`, and it needs `google-genai` 3.2.0 or later. An older
  SDK fails at construction with the upgrade command. The `google_gemini`
  extra still allows 2.25.0, so other Gemini engines do not have to move
  to google-genai 3.x. The engine takes a per-call key, has a startup model
  probe, and works as a router classifier or fallback with no model named.
- The README "Supported models" table lists the classification engines and
  their models, and its test checks the Decisions and Jev catalogs.

### Fixed

- A Google engine whose client cannot be built raises a provider error
  instead of a bare `RuntimeError`. A missing or refused Gemini key, a
  refused service account, or a model Gemini does not have (404) raises
  `AiProviderConfigurationValueError`, which the factory reports with the
  engine's name. Any other build failure raises `AiProviderRuntimeError`.
  The router can now skip such a classifier and use its default route;
  before, building the router crashed. Both types are still
  `RuntimeError` subclasses, so existing handlers keep working. The
  original error stays attached as the cause.

## 4.9.0

### Added

- The Google voice engine speaks `gemini-3.8-flash-tts` and
  `gemini-3.8-flash-lite-tts`. Cloud Text-to-Speech refuses these models,
  so the library calls the Gemini API through `google-genai`, with an API
  key or a service account. `text_to_voice_with_emotion_prompt` sends the
  prompt as the text's speech style, which the model follows and does not
  read aloud. The `google_gemini` extra needs `google-genai` 2.25.0 or
  later for that field.

### Changed

- `gemini-3.8-flash-tts` is the default Google text-to-speech model; it
  was `gemini-2.5-pro-tts`.

### Deprecated

- Google Cloud retires `gemini-2.5-pro-tts` and `gemini-2.5-flash-tts` on
  2027-06-15 and `gemini-3.1-flash-tts-preview` on 2027-02-28. New and
  inactive projects lose access on 2027-01-28. The library marks all three
  deprecated with `gemini-3.8-flash-tts` as the replacement, so selecting
  one warns, and `"strict_deprecations": true` refuses it. The check also
  runs at synthesis, so a model selected after construction is covered.
  They keep working through Cloud Text-to-Speech until Google's dates.

### Fixed

- The `wav_linear16_24000` voice format produces 24 kHz audio; it produced
  48 kHz.
- Voice audio conversion resamples from the audio's own rate, so audio a
  model returns at 24 kHz reaches the requested format at the right speed.

## 4.8.0

### Added

- `AiModelUnreachableError`, exported at the top level, for a configured
  model this deployment cannot call: no credentials, credentials the
  provider rejected, no base URL, or the engine's extra not installed. It
  has `engine`, `model`, and `detail` fields. The configured-model check
  raises it for an embeddings, images, videos, or speech-to-speech model
  and for an unreachable primary completions model. It subclasses
  `AiProviderConfigurationError`, the type raised there before, so
  existing handlers still catch it. A server can now answer it as its own
  failure (503).

### Fixed

- A pickled `AiModelDeniedError` keeps the cost report a request scope
  attached to it; the copy had `cost` set to `None`.

## 4.7.0

### Added

- OpenAI Realtime speech-to-speech: the `openai-realtime` engine
  (`AIOpenAIRealtimeSpeechToSpeech`, the `openai_speech` extra) with
  `gpt-realtime-2.1` (default), `gpt-realtime-2.1-mini`, `gpt-realtime-1.5`,
  and the deprecated `gpt-realtime-2` and `gpt-realtime`. It offers
  `semantic`, `server`, and `manual` turn detection, images, tools, typed
  input, and history, and takes per-call OpenAI keys. Opening waits for
  the provider to accept the settings. An interruption, spoken or typed,
  truncates the reply item at the point playback reached and deletes
  replies queued behind it. A failed response ends the session with the
  provider's error once its usage is counted. A tool call reaches the
  caller only from a finished function-call item in a response the caller
  did not interrupt, and arguments that are not a JSON object go back to
  the model to retry. The reply's final
  transcript arrives once its audio would have finished playing, and an
  interrupted reply has none. The `openai_speech` extra needs `openai`
  2.32.0 or later.
- `AISpeechSessionConfig.context_overflow` (`truncate` or `error`) and the
  `context_overflow_modes` capability field.
- Speech usage counts image tokens, cached input tokens per modality, and
  seconds of transcribed user speech. The session's cost prices each at
  its own rate: the pricing registry's `image` tier, the cached rates, and
  the per-minute `transcription` tier.
- Prices and lifecycle for the five OpenAI Realtime models.
- `scripts/try_speech_to_speech.py --engine openai-realtime` uses the
  engine's default model when `--model` is not given.

## 4.6.0

### Added

- Speech-to-speech capability fields that tell a client what each model
  does, so engines can differ while the session API stays the same:
  `native_input_sample_rates` and `native_output_sample_rates`,
  `turn_detection_modes` (preferred first), `supports_image_input`, and
  `idle_timeout_seconds` (295 on Nova Sonic).
- Every model accepts 8, 16, or 24 kHz audio. When a model takes or speaks
  other rates, the session converts at its edge with a standard-library
  windowed-sinc converter. Its filter removes what the lower rate cannot
  carry and passes speech flat to about 3 kHz at 8 kHz. It costs about 1%
  of a core per direction.
  `session.provider_config` shows the rates the model gets. The converter
  holds about 1.5 ms for look-ahead: `end_user_turn()` and a reply's
  `turn_end` deliver that tail, and an interruption drops it with the rest
  of the reply.
- `AISpeechSessionConfig.turn_detection` (`server`, `semantic`, `manual`),
  defaulting to the model's preferred mode, and
  `session.end_user_turn()` for push to talk in `manual` mode.
- `session.send_image(data, mime_type)` on models with
  `supports_image_input`.
- The README's speech-to-speech section has a table of what each model
  supports, and the supported-models test now covers speech-to-speech
  models.

### Changed

- Engines build their wire setup from `session.provider_config`, not from
  the caller's config.

## 4.5.1

### Fixed

- Every Anthropic request that waits for its whole response streams once its
  output budget passes `NONSTREAMING_MAX_TOKENS_THRESHOLD` (16,000), and
  returns the final message as `messages.create` does. Before, only structured
  requests did, so a conversation turn or a prompt with a larger
  `max_response_tokens` failed with the SDK's "Streaming is required for
  operations that may take longer than 10 minutes".

## 4.5.0

### Added

- Speech to speech, a new capability: live spoken conversations with one
  model. `AIFactory.get_ai_speech_to_speech_client()` returns an
  `AIBaseSpeechToSpeech`; `open_session(AISpeechSessionConfig)` starts a
  conversation that takes microphone PCM (`send_audio`), typed input
  (`send_text`), and tool results, and yields audio, transcripts, barge-in,
  tool calls, turn ends, and usage from `events()`. A session is reported
  as one observed call from open to close: one observability event, one
  OTel span, and one cost line timed over the whole conversation, in the
  request-cost scope that was active when it opened, tagged
  `speech_session_id` (`TAG_SPEECH_SESSION_ID`). `close()` returns
  after the report, from any task. A session a provider error ended is
  reported as a failed call; the error carries the session's `usage` and
  `reported_usd_cost`, so its spend still counts.
  `session.end_reason` says why it ended (`client`, `time_limit`, `idle`,
  `provider_closed`, `error`). A provider's own session limits end
  `events()` normally rather than raising. After the provider ends a
  session, sends raise `AISpeechToSpeechSessionClosedError`.
- The `nova-sonic` engine: Amazon Nova 2.5 Sonic (`amazon.nova-2-5-sonic`,
  default) and Nova 2 Sonic (`amazon.nova-2-sonic-v1:0`) on Bedrock, through
  the new `bedrock_speech` extra (AWS's async Bedrock SDK, Python 3.12+).
  Credentials come from boto3, so `aws login`, SSO, and per-call
  `AIAwsCredentials` all work. Both models are priced in the registry:
  speech tokens at the main rates, text tokens in a `text` tier.
- `models.json` gains a `speech_to_speech` section (`engine`, `model`;
  `SPEECH_TO_SPEECH_ENGINE`, `SPEECH_TO_SPEECH_MODEL_NAME`).
- `AiModelDeniedError`, a ValueError subclass the factory now raises when
  the models.json allow/deny policy refuses a model, so callers can tell a
  policy refusal from a broken configuration. The policy applies to
  completions (fallback chains included), embeddings, images, videos, and
  speech to speech; classifier and voice clients do not consult it.
- `scripts/try_speech_to_speech.py`: talk to the model through the
  microphone, or send a recorded question and save the spoken answer.

### Fixed

- The `bedrock` extra installs `botocore[crt]`, which boto3 needs to read
  `aws login` profiles; without it they failed with MissingDependencyException.

## 4.4.0

### Added

- Amazon Ergo on Bedrock (`engine: bedrock`): `us.amazon.ergo-1.0` (US
  Regions) and `global.amazon.ergo-1.0` (any enabled Region). 1M-token
  context, text only, with tool calls, structured output, streaming, and
  prompt caching. Priced in the registry per profile, cache writes included.
- A Bedrock call with no `max_response_tokens` sends at least 8192 tokens on
  Ergo, the minimum its model card asks for because reasoning shares that
  budget.
- Ergo's capabilities report `reasoning=True` with `thinking=None` (Converse
  ignores `reasoning_effort`) and a May 2026 `knowledge_cutoff_date`.

### Fixed

- Bedrock `send_prompt` and `send_prompt_streaming` no longer send their
  default `temperature` and `topP` to models that reject sampling parameters
  (Ergo, and the Claude 4.7+ and 5.x models already on that list).

## 4.3.0

### Added

- `speech_to_text_with_fallback` (and the async
  `aspeech_to_text_with_fallback`): transcribe audio bytes on an ordered list
  of engines (`openai`, `google`), each with an optional per-call key. A
  rejected key, rate limit, quota, outage, unknown model, or missing key moves
  to the next engine. The result names the engine and model that answered
  and the attempts that failed first. When every engine fails,
  `AiSpeechToTextFallbackError` lists each attempt.
- The `google` engine transcribes through a Gemini model with the audio
  attached inline when it authenticates with an API key, so a Gemini API key
  is enough. Service-account auth keeps Cloud Speech-to-Text.
- Takes browser recordings as they are (`audio/webm` with Opus, Safari's
  `audio/mp4`), refuses empty, oversized (`max_bytes`), or unsupported audio
  with `AiSpeechToTextInputError`, and reports audio seconds or token usage
  where the provider gives them.
- `list_speech_to_text_engines()` names the engines that support it.

## 4.2.1

### Security

- `provider_options` can no longer replace a request's content or model.
  Keys that carry them (`messages`, `system`, `model`, `modelId`, `prompt`,
  `input`, `instructions`, `contents`, `system_instruction`, `tools`,
  `tool_choice`, `toolConfig`) are dropped with a warning, at the top level
  and inside `extra_body`. They were merged after guardrails, redaction, and
  the model allow/deny policy had run, so a caller could send unchecked
  text or a denied model. Pin a model with the `model` option, which the
  policy checks; other `extra_body` keys still pass through.
- The configured-model check validates every `base_url` (the candidate's and
  each `*_BASE_URL_OVERRIDE` setting) the way the engines do before probing.
  A plain-http remote URL used to receive the process's provider key from
  the probe before the factory refused it. The probes also pass each
  provider's own host explicitly, so the SDKs never follow their base-URL
  variables (`OPENAI_BASE_URL`, `ANTHROPIC_BASE_URL`,
  `GOOGLE_GEMINI_BASE_URL`) unchecked; the Gemini engine does the same.
- The `provider_options` filter also covers: an `extra_body` that is any
  mapping (a non-mapping one is dropped), Bedrock
  `additionalModelRequestFields`, Gemini `http_options` (per-request host,
  headers, and body), Gemini `systemInstruction`, `tool_config`, and
  `cached_content`, legacy `functions`/`function_call`, Responses
  `previous_response_id`/`conversation`, `web_search_options`, and the
  credential headers in `extra_headers` (`Authorization`, `api-key`,
  `x-api-key`, `x-goog-api-key`, `OpenAI-Organization`, `OpenAI-Project`).

### Fixed

- An error raised after a billed provider call (a Claude tool call cut off
  at the token limit, an output guardrail block) now carries the call's
  cost as `exception.cost`. It raised after the engine's request scope had
  closed, so a caller charging failures (a spend limit) saw no cost.

## 4.2.0

### Added

- `AICompletionsCapabilitiesBase.accepts_conversation_images` (default
  True). False on OpenAI-compatible vendor models outside their image list
  and on Bedrock's open-weight families (DeepSeek, Qwen, GLM). Such a model
  refuses neutral image parts with `AiProviderCapabilityUnsupportedError`,
  and a fallback chain skips it for a history carrying images. Azure
  deployments keep accepting images.

### Fixed

- A streamed conversation through a fallback chain or router checks its
  input guardrails once, before routing, as a blocking one does. Before,
  each candidate re-ran (and paid for) the checks, and the router's
  classifier read input the checks had not yet seen.
- Conversation media:
  - A blank text part beside media is dropped; Anthropic and Bedrock refuse
    empty text blocks, and on Bedrock it no longer stands in for the text a
    document needs.
  - `google-gemini` refuses GIF, which the Gemini API does not take.
  - Bedrock refuses images over 3.75 MB and documents over 4.5 MB (the
    Converse limits); `claude` measures its 5 MB image limit on the base64
    size, as Anthropic does (prompt and conversation paths).
  - Base64 over the size limit is refused before it is decoded.
  - Image and PDF bytes are checked against the type's file signature, so
    data base64-encoded twice is refused with a clear error.
  - `image/jpg` is accepted as `image/jpeg`, and line-wrapped base64 is
    accepted.
  - A `filename` given as a `Path` is stored as a string.
- Guardrails read the file name of an image or PDF part, which reaches the
  model. Router classification and route previews read attached text
  files' content.

## 4.1.1

### Fixed

- Async stream cleanup no longer shuts down a connection another request is
  using. A `claude` stream's interrupter disarms itself before the stream
  closes (its connection goes back to the HTTP pool), and
  `aiter_in_thread` calls interrupters only while its worker is still
  reading. Before, a stream that had finished could, a few times in two
  hundred, kill an unrelated request on the reused connection.
- A streamed `claude` turn cut off (`max_tokens` or
  `model_context_window_exceeded`) while its last block is a tool call is
  refused, even when the cut input parses (an empty first delta parses as
  `{}`), as the blocking turn already was.
- `model_context_window_exceeded` maps to `LENGTH`, so a blocking turn cut
  off mid tool call by the context window is refused too, not returned as
  complete.
- A transport error while reading a `claude` stream (an `httpx` read
  timeout or dropped connection) raises `AiProviderRequestError` with a
  timeout or transport fallback reason, so a chain or router fails over,
  instead of escaping as the HTTP package's own exception.
- Bedrock Claude models that always think (Mythos, Fable) drop
  `temperature` (`thinking_on`); Mythos was sent one.

## 4.1.0

### Added

- Images, PDFs, and text files in conversation messages. A user message's
  `content` may be a list of `{"type": "text", "text": ...}` parts and media
  parts built with the new `media_part(data, mime_type, filename=...)`.
  Every engine translates it: `claude` and Bedrock as image and document
  blocks, `openai`, OpenAI-compatible, and Azure as `image_url` and `file`
  parts, `openai-responses` as `input_image` and `input_file`, and
  `google-gemini` as inline data. Text files become text headed with the
  file name. Works on `send_conversation`, `send_structured_output`,
  `send_conversation_streaming`, and their async twins.
- Such a history is provider-neutral, so fallback chains can move it across
  engine families and routers can route it. Guardrails read attached text
  files. Conversations carrying media skip the response cache.
- Limits: media on user messages only; 20 MB per part and per message. A
  list of text parts with no media is left as it is.

## 4.0.1

### Fixed

- A blocking `claude` turn (`send_conversation`, `asend_conversation`) that
  hits `max_response_tokens` while writing a tool call raises
  `AiProviderRequestError` naming the call, after the call is metered. The
  Messages API returns such a call with the input it parsed before the cut
  (seen live: a required field missing), so it was handed over as if
  complete. Streamed turns already refuse it. A turn cut off in text after
  a finished tool call is returned as before.

## 4.0.0

### Breaking

- The `anthropic` extra requires anthropic SDK 2.x (`>=2.0.0,<3.0.0`, was
  `>=0.116.0`). An application on anthropic SDK 0.x or 1.x must upgrade it
  before installing this release. The lock file already resolved 2.16.0.

### Added

- `send_conversation_streaming` and `asend_conversation_streaming` stream one
  conversation turn. They take `send_conversation`'s arguments and yield
  `AIConversationStreamEvent`s: `text` (and `thinking`) pieces as the model
  writes them, then one last event whose `turn` is the finished
  `AITurnResult`, with tool calls, replayable `raw_content`, usage,
  provider, route, and cost. `claude` streams natively, tool calls and
  thinking included. The other engines send the turn as one text piece,
  then the turn. Fallback chains and the router move to another model only
  before the first event. Streamed turns skip the response cache and the
  output guardrail checks, as `send_prompt_streaming` does, and a model pin
  (`provider_options["model"]`) raises `ValueError`.
- `AITurnResult.thinking_text`: the model's reasoning for the turn, on
  blocking and streamed turns. Bedrock fills it from `reasoningContent`
  blocks, `openai`-family chat engines from an OpenAI-compatible server's
  `reasoning_content`, and `claude` from thinking blocks. Claude Opus 4.7
  and later, Sonnet 5 and 5.5, Haiku 5.5, Fable, and Mythos omit thinking
  text by default, as do Gemini and the OpenAI Responses API. On those, set
  the new reserved `provider_options["include_thinking"]: True`, which asks
  for summarized thinking (`display: "summarized"`, `include_thoughts`, or
  a reasoning `summary`). A Responses summary needs a verified OpenAI
  organization.
- Gemini thought parts no longer join the answer `text`.
- `temperature` on `send_conversation`, `send_structured_output`,
  `send_conversation_streaming`, and their async twins (0 to 2). Each
  engine sends it through its own field: `temperature` on `openai`,
  `openai-responses`, and `google-gemini`; `inferenceConfig.temperature` on
  Bedrock (capped at 1.0). Calls drop it, with a one-time warning, on
  models that take only their default (OpenAI reasoning models, judged by a
  reasoning control or the model name), on Claude on Bedrock while it
  thinks or on Claude 4.7 and later, and on Nova 2 at high reasoning effort.
  `claude` never sends it: anthropic SDK 2.x sends API version 2026-10-21,
  which rejects sampling parameters on every model. A caller's own provider
  field wins. Results carry
  `temperature: AITemperatureResolution` (requested, applied, reason).
- Streamed conversations run in a copy of the caller's context, so a call
  made while the caller holds the stream (or after it stops early) gets its
  own guardrails, cache, and cost. A streamed turn carries the input
  guardrail flags, and an abandoned `claude` stream closes its connection.
  A chain or router stream the caller stops at its finished turn is metered
  as served. Guardrail check calls on a stream are metered as their own
  request, as on `send_prompt_streaming`.
- A streamed `claude` turn whose tool call input was cut off (the turn hit
  `max_response_tokens`) or is not a JSON object raises
  `AiProviderRequestError` naming the tool call, after the call is metered.
  It is never handed over with empty arguments.
- Cancelling or closing `asend_conversation_streaming` interrupts a
  `claude` stream's read at once, even while the provider is stalled: the
  socket is shut down (closing the response from another thread would not
  wake the read), and the worker thread closes the stream. Cleanup waits for
  the worker at most 5 seconds. Closing the async stream also closes the
  thread adapter at once, not when it is garbage collected.
- An invalid `temperature` is refused before any per-call thinking,
  include_thinking, or purpose setting is applied, so none leaks into later
  calls.
- When a caller's own provider temperature wins, `result.temperature.applied`
  records the value sent. Gemini structured output's own default (0.1) no
  longer counts as the caller's, so the call's `temperature` applies.
- An Azure OpenAI deployment is judged by the model it is mapped to, so a
  deployment of a reasoning model drops temperature whatever its name.
- `include_thinking` also works on always-on Claude models (Fable, Mythos,
  Opus 5.5) directly and on Bedrock, on Gemini with the caller's own
  `thinking_config`, and on OpenAI Responses with the caller's own
  `reasoning`, without overriding an explicit setting.
- A `claude` stream that ends before `message_stop` raises
  `AiProviderRequestError` instead of handing over a turn whose end is
  unknown.
- A streamed turn and its input guardrail checks are one request: the
  checks run when the caller takes the first event (before the provider
  stream opens), their classifier calls are in the turn's `cost`, and the
  turn carries the input flags. A check's classifier call is not cached or
  guarded again. This replaces the earlier limit, where check calls on a
  stream were metered as their own request.
- Fallback chain streams tag each try with its `candidate_index`, and a
  sibling that rejects a family-bound history raises the failure that moved
  the call, with the rejection as its cause, as blocking turns do.

## 3.45.0

### Added

- `AIFactory.get_route_classifier` takes `config`, `api_keys`, and
  `credential_id`, as `get_ai_completions_client` does. The main classifier
  (TypeSafe's Jev included) and the classifier fallbacks are built on the
  caller's keys and never read the environment's. A fallback whose provider
  has no key is left out with a warning; a main classifier without one
  routes every request to `default_tier`. The classify-only router carries
  the `credential_id`.

## 3.44.0

### Changed

- Guardrail checks bill the caller. On a completions client built with
  `api_keys`, the guardrail classifier runs on the caller's key for its
  provider (TypeSafe's Jev included), and OpenAI Moderation on the caller's
  `openai` key; with `backend: "auto"`, a caller's `openai` key makes
  Moderation available. Backends the caller has no key for, and Mistral,
  Azure AI Content Safety, Bedrock Guardrails, and Google Cloud Natural
  Language, keep the process's configuration. Caller classifiers and
  Moderation clients are cached per `credential_id` (at most 256). A
  classifier supplied with `set_guardrail_classifier` still serves every
  call.

## 3.43.0

### Added

- `AI_TOOL_CHOICE_ANY`: pass it as `tool_choice` to `send_conversation` and
  `asend_conversation` to require a call to one of the supplied tools without
  naming which. Each engine sends its own form: `"required"` on OpenAI chat
  and Responses, `{"type": "any"}` on Anthropic, `{"any": {}}` on Bedrock, and
  `ANY` mode with no names on Gemini. It needs at least one tool, and models
  that reject a forced tool choice reject it too. Its value is `"*"`, which no
  provider allows in a tool name.

## 3.42.0

### Changed

- The `openai` and `azure_openai` extras allow openai SDK 3.x
  (`>=2.0.0,<4.0.0`), and the `google-gemini` extra allows google-genai 3.x
  (`>=2.10.0,<4.0.0`). Both SDKs moved to `httpx2` at 3.0.0. Applications
  on current SDKs can install the library; those on 2.x are not moved.
- The Gemini Developer API client pins API version `v1beta`. google-genai
  3.0.0 changed its default to `v1`, which drops preview models, the
  `-latest` aliases, and context caching. The SDK's
  `GOOGLE_GENAI_API_VERSION` variable overrides the pin. Vertex AI is
  unchanged.

### Fixed

- Errors the openai and google-genai SDKs raise unwrapped from `httpx2`
  (timeouts, refused connections, HTTP status errors) are caught and typed
  as `httpx` ones were: OpenAI embeddings retries, Gemini transport errors,
  and the Gemini outage check.
- The OpenAI Decisions classifier reads its response with the openai SDK's
  own HTTP package (`httpx2` from 3.0.0).

## 3.41.0

### Changed

- The `anthropic` extra allows anthropic SDK 1.x and 2.x
  (`>=0.116.0,<3.0.0`, was `<1.0.0`). An application that needs a current
  anthropic SDK can now install the library alongside it. From 1.0.0 the SDK
  is built on `httpx2`, which installs next to `httpx` under its own import
  name; the library's other SDKs keep using `httpx`.

### Fixed

- `httpx2` status and transport errors map to `AiProviderRequestError` with
  their status and fallback reason, as `httpx` errors do.

## 3.40.0

### Added

- `providers.voyage`, `providers.elevenlabs`, and `providers.typesafe` in
  models.json, each with only `credential_ref`. Every credential provider
  can now name where a caller's key is kept, and `credential_refs()` lists
  them. The JSON Schema is regenerated.

## 3.39.0

### Added

- Per-call AWS credentials for the Bedrock engines: completions (every
  Bedrock token), Titan embeddings, Nova Canvas images, and Nova Reel
  videos. `api_keys["aws"]` is `AIAwsCredentials` or a dict of its fields.
  The engine builds every AWS client from one session made from them, never
  the process's credential chain, and the model check probes with them.
- `AIAwsCredentials`, exported from `ai_api_unified.ai_credentials`; its
  repr shows no value and it refuses pickling.
- `providers.aws.credential_ref`.

## 3.38.0

### Added

- Per-call keys for every capability. `get_ai_embedding_client`,
  `get_ai_images_client`, `get_ai_video_client`, and `get_ai_voice_client`
  take `config`, `api_keys`, and `credential_id`, as completions does. The
  client is built with the caller's key and never reads the environment's,
  its model check probes with that key, and `credential_id` keeps its cache
  entries apart.
- Engines that take a per-call key: OpenAI embeddings and voice, Gemini
  embeddings, images, videos, and voice, Voyage, ElevenLabs, and Azure
  Speech. New credential providers `azure_speech`, `voyage`, `elevenlabs`,
  and `typesafe`; the `jev` classifier now takes a per-call key too.
- `providers.azure_speech.credential_ref`.

### Changed

- An images or videos engine that is passed an `api_key` it cannot use
  raises `TypeError`. Before, the base class dropped it and the engine ran
  on the environment's key.

## 3.37.0

### Added

- Azure OpenAI completions: the `azure-openai` engine on Azure's v1 API,
  with key or Entra ID auth (`azure_openai` extra), deployment-to-model
  pricing from `providers.azure_openai.deployments`, per-call keys under the
  `azure_openai` credential provider, and a model check that reports a
  deployment as unverifiable.
- Call metadata `pricing_provider` and `pricing_model` name the cataloged
  model a call is priced as, for an engine whose model name is not
  cataloged. Cost events and request reports read them. The Azure engine
  sets them per client, so a configuration change never reprices an
  existing client's calls.

## 3.36.0

### Added

- OpenTelemetry spans and metrics. With the new `otel` extra and
  `opentelemetry: true` in the observability settings, each provider call
  gets a `CLIENT` span and GenAI semantic convention metrics
  (semantic-conventions-genai v0.1.0): inference, embeddings, or generic
  duration; per-call token histograms; token counters; and streaming time to
  first chunk. Failed and canceled calls set `error.type` and log the spec's
  exception event with the exception type only. No prompt, response, or
  exception message is recorded. Off by default. The application owns the
  SDK and exporters.
- `otel` extra: `opentelemetry-api` only. The `dev` extra adds
  `opentelemetry-sdk` for the tests.

## 3.35.0

### Added

- Structured log fields. `structured_fields: true` in the observability
  settings reduces each observability and cost event's message to its name and
  adds safe values as `ai_api_unified.*` record fields, which OpenTelemetry's
  logging handler exports. `otel.event.name` carries the event name.
  `record.args` still holds the full payload. Off by default.
- `structured_field_allowlist` names more payload fields to export. In
  structured mode, caller, session, workflow, config, and request ids, tags,
  and any field not known to be safe are left out unless listed. The ids on router, response
  cache, and guardrail events follow the same list.
- Middleware timing and audit events carry their values as record fields.
  Their messages are unchanged.

### Changed

- Importing the library no longer configures the root logger. It called
  `logging.basicConfig(level=INFO)`, which added a stderr handler and set the
  level before the application could. The voice modules no longer log through
  the root logger, which has the same effect. The `ai_api_unified` logger now
  has a `NullHandler`. **An application that relied on the old behavior must
  configure logging to see library output, warnings included.**
- Logs for failed provider calls, response validation, redaction, and audio
  processing no longer include the exception message or traceback, which can
  quote a prompt or response. They give the exception type and any status,
  code, request id, and raise location. Raised exceptions are unchanged.

## 3.34.0

### Added

- Async on Bedrock completions. `asend_prompt`, `asend_structured_output`,
  and `asend_conversation` (and the `asend_prompt_with_result` envelope)
  work on the `bedrock` engine; boto3 has no async client, so each runs the
  synchronous call on a worker thread. `capabilities.supports_async` is now
  `True` for Bedrock models, so an async fallback chain or router tier no
  longer skips them, and `completions.require` with `async` accepts them.
- Per-call timeouts on Bedrock. `request_timeout_seconds` on `send_prompt`,
  `send_structured_output`, and `send_conversation` runs the call on a
  runtime client built with that botocore `read_timeout`. Each distinct
  timeout gets one client, kept for reuse, at most eight per engine. An
  engine built with a caller-supplied `bedrock_client` still raises
  `AiProviderCapabilityUnsupportedError` for the parameter.
- Async embeddings on every engine. `agenerate_embeddings` and
  `agenerate_embeddings_batch` work on `openai`, `google-gemini`, and
  `titan`, running the synchronous call on a worker thread; `voyage` keeps
  its native async client. `AIEmbeddingsCapabilitiesBase.supports_async`
  now defaults to `True`.

### Changed

- The `google-gemini` completions engine sends a model the catalog does not
  list as given, as the OpenAI and Claude engines do, with a conservative
  128K-token context window. Before, it replaced the model with
  `gemini-3.8-flash` and logged a warning, so a typo or a new model id was
  answered by another model. A name Gemini does not serve now fails with
  Gemini's error.

## 3.33.0

### Added

- Router classifier fallbacks. `AIRouterClassifierConfig.fallbacks` (and
  `fallbacks` in the `classifier` section of `models.json`) lists classifiers
  tried in order when the one before raises, times out, refuses, or names no
  known tier. Each takes `engine`, `model`, `base_url`, `timeout_seconds`, and
  `min_confidence`. When none gives a tier, the request goes to
  `default_tier`, as before. A fallback on the same provider as a classifier
  before it is refused at load, and one on the provider of the main
  classifier that actually runs is left out at build. Fallbacks go through
  the configured-model check, need a `model` except on `openai-decisions`
  and `jev`, and are not built when classification is turned off. Both `AiRouterCompletions` and
  `AiRouteClassifier` (`AIFactory.get_route_classifier`) use them.
- `AIRouteDecision.classifier` and the `routed` log name the classifier that
  picked the tier (`engine:model`), or `None` when none did.
  `classifier_usd` sums every attempt. `classifier_failed` logs name the next
  classifier tried.
- The `jev` classification engine: TypeSafe's Jev model through its System
  One API, with `TYPESAFE_API_KEY`. Choice questions with confidence and
  probabilities; `jev-latest`, `jev-1.14.0`, and `jev-1.13.0` priced at
  $0.042 per 1M input tokens. A `typesafe` extra names its only dependency,
  httpx, which is already a core dependency.

### Fixed

- A classifier fallback with no `model` uses its own engine's default. It no
  longer inherits the main classifier's `classifier.model`.

Without `fallbacks`, the router behaves as in 3.32.0.

## 3.32.0

### Added

- Per-caller provider keys. `AIFactory.get_ai_completions_client` and
  `get_ai_classifier_client` take `api_keys` (`{provider: key}` for
  `openai`, `anthropic`, `google`, `openai_compatible`) and a non-secret
  `credential_id`. Every client the call builds uses those keys and none
  reads a key from the environment; an engine whose provider has no key
  fails to build.
- The Anthropic, OpenAI, OpenAI-compatible, and Gemini engine constructors
  and the OpenAI Decisions classifier take an optional keyword `api_key`.
- A per-call models document: the factory's `config` argument (an
  `AIModelsConfig`, a dict, or JSON text) stands in for `models.json` in the
  sections the factory resolves (`completions`, `router`, `classifier`,
  `allow`, `deny`, `model_check`).
- `providers.<name>.credential_ref` in `models.json` for `openai`,
  `anthropic`, `google`, and `openai_compatible`: the name of a secret in
  the application's own store. The library carries it and never resolves it.
- The configured-model check memo, the fallback cooldown keys, and the
  response cache key include the `credential_id` of a client built with
  per-call keys.

Nothing changes for a call that passes none of the new arguments: keys come
from the environment, and the memo, cooldown, and cache keys are the same.

## 3.31.0

### Added

- Anthropic: `claude-sonnet-5-5`, `claude-haiku-5-5`, and `claude-fable-5-2`
  on the `claude` engine, and their `us.anthropic.*` profiles on Bedrock,
  with 1M context and registry pricing. Haiku 5.5 carries its >100K-token
  price tier, and Sonnet 5.5 its 0.05x cache-read rate. Sonnet 5.5 and Fable
  5.2 reject a forced `tool_choice`, so it raises `ValueError` before the
  request. On Bedrock, Haiku 5.5 joins the no-prefill, no-sampling-parameter,
  and 1-hour-cache groups.
- OpenAI: `gpt-6.1-sol` and `gpt-6.1-terra`, with the >272K price tier.
  `gpt-image-2.6-sunburst` and `gpt-image-2.6-flare` on the images engine.
- Gemini: `gemini-4-carbon`, `gemini-4-argon`, and `gemini-4-hydrogen`, with
  thinking levels, implicit caching, and registry pricing.
  `gemini-nano-banana-2.1` on the images engine.

### Changed

- Defaults: Gemini completions move from `gemini-3.7-flash` (deprecated) to
  `gemini-3.8-flash`. Gemini images move from `gemini-3.1-flash-image`
  (deprecated) to `gemini-nano-banana-2.1`. OpenAI images move from
  `gpt-image-2` (shutdown 2027-02-10) to `gpt-image-2.5-sunburst`.
- Gemini 3.8 Flash and Gemini 4 offer thinking levels low, medium, and high.
  These models return an error for `minimal`.
- The `openai` (Chat Completions) engine raises `ValueError` when tools are
  sent to `gpt-6-astra` or a `gpt-6.1-*` model. Those models accept tool
  calls only on the Responses API, so use the `openai-responses` engine.

### Deprecated

- `claude-sonnet-4-5` (shutdown 2026-11-30), `gemini-2.5-pro` and
  `gemini-2.5-flash` (2026-12-01), `gpt-4o`, `gpt-4o-mini`, `gpt-4.1`, and
  `gpt-4.1-mini` (2027-01-14), `gpt-image-2` (2027-02-10), `gpt-5.4-nano`
  (2027-04-01), `gemini-3.1-flash-lite` (2027-05-07), and with no date
  `gemini-3.7-flash`, `gemini-3.5-flash`, and `gemini-3.1-flash-image`.

### Removed

- Retired after their shutdown: `o4-mini`, `gpt-4.1-nano`, and `gpt-image-1`
  (2026-10-23), and `gpt-5.1-codex-max` (2026-07-23). Building an engine
  with one raises `AiProviderConfigurationError`.

## 3.30.0

### Added

- `classify_route` and `aclassify_route` on `AiRouterCompletions`: the tier
  a request routes to, how it was chosen, its confidence and thinking level,
  and the tier's candidates in order, as an `AIRouteDecision`. The router
  picks the tier as a call would, and builds and calls none of the
  candidates. The classifier call is billed, and its cost is on the
  decision as `classifier_usd`.
- `AiRouteClassifier`, a router that only classifies, built by
  `AIFactory.get_route_classifier()`. Its tier candidates are never built,
  so they skip the engine-token check and the configured-model check, and
  may name something the library has no engine for, such as
  `harness:pi-lean/claude:claude-sonnet-5`. The caller runs the candidates
  itself. The config must name a `default_tier`.

## 3.29.1

### Fixed

- Gemini tool-use turns with the response cache on no longer fail after
  Gemini has billed the call. `raw_content` parts now hold
  `thought_signature` as base64 text, so the turn serializes to JSON, and
  google-genai decodes the text back to bytes on replay.
- The response cache skips storing a result it cannot serialize and
  returns the result to the caller. Before, a serialization error raised
  out of the call.

## 3.29.0

### Added

- `AiFallbackReason.RUN_FAILED`, for a harness run that ended without
  finishing its task. Off by default in `fallback_on`, and it starts no
  cooldown.
- `exception.cost`: the `AIRequestCostReport` of the request an exception
  ended, failed tries included, so a caller sharing one client across
  tasks gets each failed request's spend.
- Reported costs: an engine that calls no model itself records the dollars
  a remote service reported, through `provider_reported_usd_cost` and
  `provider_reported_cost_source` on its result summary or
  `reported_usd_cost` and `reported_cost_source` on
  `AiProviderRequestError`. The line item and the per-call cost event use
  them in place of registry pricing. `AiProviderRequestError` also takes
  `usage`.
- `route_confidence` on `AITurnResult`, `AIStructuredOutputResult`, and
  `AIPromptResult`: the router classifier's confidence in its tier pick.
- The fallback chain sets the `candidate_index` observability tag while
  each candidate runs: the candidate's position in the chain's
  configuration.

## 3.28.0

### Added

- The prompt-injection check judges tool results by their own standard
  (`prompt_injection.tool_results`). Each new tool result in a
  conversation is checked alone, with a question that treats instructions
  addressed to the assistant as suspect; Azure Prompt Shields reads it as a
  document. `threshold` and `action` can differ from the check's.
- `AiGuardrailBlockedError.source` (`request` or `tool_result`) and
  `.tool_call_ids`, and `AITurnResult.guardrail_flagged_tool_calls`, so a
  caller can drop or redact the results that fired and resend.
- `scripts/try_tool_result_checks.py`: a safe evaluation that sends
  harmless canaries and controls to the check's backend only.

### Fixed

- Tool results from Gemini (`function_response`), Bedrock (`toolResult`),
  and the OpenAI Responses API (`function_call_output`) were not read by
  any guardrail check: their text sits under keys the checks did not look
  at. Every engine's shape is now read.

### Changed

- Tool results from earlier turns are no longer re-checked on every turn;
  each is checked on the turn it is first sent.

## 3.27.0

### Changed

- The Vertex location defaults to `global` instead of `us-central1` when
  `providers.google.location` (`GOOGLE_LOCATION`) is unset (#45). Vertex
  serves the Gemini 3.x models, including the engine default
  `gemini-3.7-flash` and the default image model `gemini-3.1-flash-image`,
  only from the global location; `us-central1` answered 404 on
  `generateContent` for every one of them while `models.get` answered 200,
  so the zero-config Vertex path failed out of the box. An explicit
  location is kept as configured. API-key auth is unaffected.

### Fixed

- A 404 from Vertex in a regional location now says that the location does
  not serve the model and names the setting to change, in both the
  `RuntimeError` and the typed `AiProviderRequestError`.

## 3.26.1

### Fixed

- Google service-account mode now uses the key file that
  `GOOGLE_APPLICATION_CREDENTIALS` names in `.env`. The Google SDK reads
  that variable only from the process environment, so a path set in `.env`
  was ignored and the client fell back to whatever Application Default
  Credentials the machine had, often another account, which Vertex
  rejected with 403. The library now loads the key itself and passes it to
  the Gemini client (completions, embeddings, images, video) and the
  Text-to-Speech and Speech-to-Text clients. A path that is missing or is
  not a service account key raises `AiProviderConfigurationValueError`.
  With no path set, Application Default Credentials are used as before.

## 3.26.0

### Fixed

- The factory no longer reports a provider's configuration error as an
  unsupported engine (#47). A retired model, a missing key, or an invalid
  base URL raised while a completions, embeddings, classifier, images, or
  video client was being built used to surface as `Unsupported
  <CAPABILITY> engine: '<engine>'`, hiding the real cause and the
  replacement model the registry names. It now raises the provider's own
  message, with the capability and engine added. A genuinely unknown
  engine keeps the old message.

### Added

- `AiProviderConfigurationValueError`: the error for that case. It
  subclasses both `AiProviderConfigurationError` and `ValueError`, so an
  existing `except ValueError` keeps catching it.

## 3.25.0

### Added

- Guardrail backends for four more providers' moderation services:
  `mistral_moderation` (Mistral `/v1/moderations`), `azure_content_safety`
  (Content Safety `text:analyze`, and Prompt Shields for
  `prompt_injection`), `bedrock_guardrails` (`ApplyGuardrail` against a
  guardrail in the account, with `PROMPT_ATTACK` for `prompt_injection`),
  and `google_moderation` (Cloud Natural Language `moderateText`). Each
  maps its scale to 0 to 1 and honors its harm categories by default.
  `backend: "auto"` now takes the first configured provider before the
  classifier; with none of the new settings present it resolves exactly
  as in 3.24.0. Provider settings live under `settings.backends`; keys
  are `MISTRAL_API_KEY`, `AZURE_CONTENT_SAFETY_KEY` (and
  `AZURE_CONTENT_SAFETY_ENDPOINT`), and `GOOGLE_CLOUD_LANGUAGE_API_KEY`.
  `prompt_injection` accepts `classifier`, `azure_content_safety`, and
  `bedrock_guardrails` only.

## 3.24.0

### Added

- Guardrails: the `guardrails` middleware entry checks requests and answers
  on completions, structured-output, and conversation calls (input only on
  streams). `prompt_injection` and `harmful_content` are model-backed:
  OpenAI Moderation (free) for harmful content when `OPENAI_API_KEY` is
  set, else the configured classifier with a fixed question. `custom`
  checks are local rules (`patterns`, `terms`) or a classifier `question`.
  A firing check blocks (`AiGuardrailBlockedError`, never failed over) or
  flags (`guardrail_flags` on result envelopes and
  `client.last_guardrail_flags`, a `guardrail_flags` tag on the provider
  call, one log line). `on_error` decides whether a check that cannot run
  blocks or allows. Records name the check, never the content.
- `AiGuardrailBlockedError`, `GuardrailsSettingsModel`, `reset_guardrails`,
  `set_guardrail_classifier`.

## 3.23.0

### Added

- Response cache: the `response_cache` middleware entry returns a stored
  answer to an identical request without reaching the router, classifier,
  or provider. Covers completions, structured output, conversations,
  embeddings, and classifications, each with its own TTL
  (`settings.operations`), never streaming, media, batches, or voice. Off
  unless configured. Per call: `provider_options["cache"]`,
  `other_params.cache`, or the `cache_mode()` context manager, with `on`,
  `off`, and `bypass`. Result envelopes and `AIClassificationResult` gain
  `cache_hit` and `usd_saved`; a hit emits an `ai_api_request_cost` event
  with the same fields and a zero total.
- Inspection: `response_cache_stats()`, `response_cache_entries()`, and
  `response_cache_clear()` show the cache from inside the process
  (counters, live entries as metadata only, never content).
  `scripts/try_response_cache.py` demonstrates the cache live.
- `CacheStore`: the three-method store (`get`, `set` with a TTL, `delete`)
  behind the response cache and the fallback cooldowns, with the in-memory
  `InMemoryCacheStore` (LRU, TTL, thread-safe) as the default.
  `AIFactory.set_cache_store(...)` swaps in an application's own store for
  the whole process; a failing store is a miss, never an error.

### Changed

- Fallback cooldowns keep their benches in the cache store instead of a
  private dict. Behavior is unchanged with the default store; with a shared
  store, one process's bench applies to all.
- `provider_options["cache"]` is now a reserved key and never reaches the
  provider. `AIRequestCostReport` gains `cache_hit` and `usd_saved`, also on
  the `ai_api_request_cost` event.

## 3.22.0

### Added

- Per-environment overrides in `models.json`: an `environments` map of
  partial configs, and `AI_MODELS_ENV` (process environment or `.env`) to
  pick one. It is deep-merged over the file before validation (objects
  merge; lists and values replace), so any setting can differ by
  environment, router tiers and `require` included. An unknown name is a
  load error listing the defined environments. `AIModelsConfig.environment`
  records the one applied, and every factory-built client carries it as
  the `config_env` tag. The JSON Schema, `models_sample.json`, and
  `env_template` show the section.

## 3.21.0

### Added

- An async form of every remaining call: `asend_prompt_streaming` (an
  async iterator), `acount_tokens`, `astrict_schema_prompt`,
  `apreview_route`, the five batch calls (`asubmit_batch`, `aget_batch`,
  `aget_batch_results`, `acancel_batch`, `arun_batch`),
  `agenerate_embeddings_multimodal`, `agenerate_images` and
  `agenerate_image_files`, the video calls (`agenerate_video`,
  `asubmit_video_generation`, `aget_video_generation_job`,
  `await_for_video_generation`, `adownload_video_result`), and the voice
  calls (`atext_to_voice`, `astream_audio`, `aspeech_to_text`,
  `aspeech_to_text_from_file`, `atext_to_voice_with_emotion_prompt`).
  They run the blocking call on a worker thread in the caller's context,
  so cost scopes, tags, pins, and fallback carry over; fallback chains and
  routers inherit them.
- `aiter_in_thread(iterator)`: consumes a blocking iterator on one worker
  thread and yields its items on the event loop.

## 3.20.0

### Added

- `provider_options["route_ceiling"]` on router calls: the most demanding
  tier a call may use. A classified, default, or floored pick above it is
  lowered to it (route method `ceiling`), and escalation after a failed
  tier stops there. It wins over the follow-up ratchet; a `route_floor`
  above it raises `ValueError`; a `route` override and a model pin are not
  affected. Route previews honor it.

## 3.19.0

### Added

- The configured-model check covers embeddings, images, and videos: the
  factory probes the configured model with the same provider's probe
  (OpenAI, Gemini, Bedrock), memoized as for completions. A missing model
  raises `ValueError` naming `embeddings.model`, `images.model`, or
  `videos.model`; an unreachable one raises `AiProviderConfigurationError`.
  `model_check.mode: "off"` skips it. Voyage, voice, and engine-default
  models are not probed.
- Configuration identity on every client the factory builds: embeddings,
  images, videos, voice, and classifier clients get a `config_id` (hashed
  from capability, engine, model, and embedding dimensions),
  `config_version`, and `service`, and their calls and request cost reports
  carry them as tags. `AIVoiceBase` gains `set_config_identity` and
  `config_id`.

## 3.18.0

### Changed

- Embeddings, images, videos, and voice raise `AiProviderRequestError` for a
  provider failure, with `status_code`, `fallback_reason`, and
  `account_wide` set by the same rules the completions engines use. Before,
  they raised the SDK's exception or a `RuntimeError` wrapped around it.
  The mapping (`ai_provider_error_mapping.py`) reads the exception's cause
  chain, so a provider error wrapped in the client's own `RuntimeError` is
  still found; the original stays on `__cause__`. `AiProviderRequestError`
  subclasses `RuntimeError`, so `except RuntimeError` keeps working. A
  caller catching an SDK exception type directly (for example
  `openai.APIStatusError` from an images call) should catch
  `AiProviderRequestError` instead.
- Request cost line items for a failed media call now carry its
  `fallback_reason`.

## 3.17.0

### Added

- Conversation and structured results carry the full envelope:
  `AITurnResult` and `AIStructuredOutputResult` gain `provider`,
  `route_tier`, `route_method`, `model_pin`, and `cost` (the call's own
  `AIRequestCostReport`), and `provider_engine` and `model_name` are now
  filled on every call, not only when a fallback chain served it.
  `thinking` comes from the call's own ledger, so concurrent calls on one
  client no longer read each other's level.
- Per-call model pins on `send_conversation`, `send_structured_output`,
  and their async twins through the reserved `provider_options["model"]`,
  with the same rules as `send_prompt_with_result(model=...)`. A pin also
  overrides the router's `route` and `route_floor` options.

### Changed

- `provider_options["model"]` is now a reserved key and never reaches the
  provider request. A caller that used it to swap the SDK's model directly
  now gets a pinned call, which is metered and logged under the model that
  answered.

## 3.16.0

### Added

- Result envelope: `client.send_prompt_with_result(prompt, ...)` and
  `asend_prompt_with_result` return an `AIPromptResult` with the text and
  the provider, engine, and model that answered, the router tier and
  method, the thinking level, the token usage, and the cost
  (`total_usd`, and the full `AIRequestCostReport` as `cost`). Every field
  describes that call alone, also inside a caller's `request_cost_scope()`
  and under concurrent calls on one client. `send_prompt` is unchanged.
- Per-call model pins: `send_prompt_with_result(prompt, model="engine:model")`
  skips routing and starts on the named model, keeping fallback, metering,
  logging, and redaction. A fallback chain tries its own candidates after
  the pin; a router runs the pin on the tier that holds it (else the
  default chain) without escalating; a single configured model is the
  pin's fallback. Pinned calls log a `MODEL PIN` line and carry the
  `model_pin` and `route_method: model_pin` tags. The models.json
  allow/deny policy applies to pinned models.

## 3.15.0

### Added

- Route preview: `client.preview_route(prompt | messages, ...)` returns an
  `AIRoutePreview` with the tier and how it was chosen (with the
  classifier's confidence), the engine, model, and thinking level that
  would answer first, the estimated input tokens, and the estimated cost:
  `usd_input` and `usd_max` (input plus `max_response_tokens` of output),
  with the rates' source and date. Nothing is sent to the answering model.
  A router runs its classifier for the preview (billed, and reported as
  `classifier_usd`); a fallback chain previews its first candidate that is
  not resting; a plain engine previews itself. `bool_count_tokens=True`
  uses the provider's token count instead of the local estimate.

## 3.14.0

### Fixed

- Gemini cost was under-reported whenever the model thought. Gemini reports
  thinking tokens (`thoughts_token_count`) apart from the answer
  (`candidates_token_count`) and bills both at the output rate, but the
  engine counted the answer only. With thinking on by default since 3.5.0,
  a gemini-2.5-flash call at `low` recorded 3 output tokens and $0.000012
  instead of 418 and $0.00105. Output tokens are now the sum, on every
  Gemini completions path (prompt, async, streaming, structured output,
  conversations). Per-call cost events and request reports from 3.5.0
  through 3.13.0 understate Gemini spend.

### Added

- Thinking tokens are reported separately where the provider breaks them
  out (Gemini today): `provider_reasoning_tokens` on per-call events,
  `reasoning_tokens` on `AITokenUsage` and on request line items. They are a
  subset of output tokens and change no cost.
- Request line items carry the rates' provenance, `pricing_source` and
  `pricing_effective_date`, as the per-call cost events already did; both
  appear in the `ai_api_request_cost` event's `calls` list.
- Cost attribution by service, tenant, and purpose:
  - `service` at the top of models.json, stamped on every client the
    factory builds;
  - `tenant` as a standard tag the application sets on its observability
    context;
  - `purpose` as a per-call hint, `provider_options["purpose"]`, removed
    before the request reaches the provider (router and fallback chains
    pass it through);
  - `AIRequestCostReport.service`, `.tenant`, and `.purpose`, the same
    fields on the `ai_api_request_cost` event, and `tag_service`,
    `tag_tenant`, `tag_purpose` on every per-call event.
- `push_observability_tags()` adds tags to the current observability
  context and returns the token that restores it.

## 3.13.0

### Added

- Thinking levels on Amazon Nova 2 (Lite and Pro) on Bedrock, through
  `reasoningConfig` in `additionalModelRequestFields`: `off` sends
  `type: disabled`; `low`, `medium`, and `high` send `maxReasoningEffort`;
  `minimal` and `max` apply the nearest level and record both. At `high`,
  temperature, topP, and topK are removed, as Nova 2 requires.
- `providers.openai_compatible.thinking_control` declares an
  OpenAI-compatible server's thinking control: `reasoning_effort` (low,
  medium, high), `enable_thinking` (vLLM and SGLang chat templates, an
  on/off switch sent as `extra_body.chat_template_kwargs`), or `none`
  (default). A vendor subclass can fix it with `THINKING_CONTROL`.

### Changed

- Default level medium now turns reasoning on for Nova 2 models, which had
  no mapped control before; `completions.thinking: off` restores the old
  behavior.
- The forced-tool-choice and assistant-prefill rules that turn thinking
  off on Bedrock apply to Claude only, where the API requires them.

### Security

- No secret was committed. GitGuardian flagged the models.json path tuple
  `("google", "auth_method")` in `scripts/migrate2json.py` as an
  "authentication tuple"; the line is marked `ggignore`. The live test's fake
  Anthropic key no longer looks like a real key, and `credentials/` (where
  `env_template` suggests service-account files go) is gitignored.

## 3.12.0

### Added

- `classifier.thinking` in models.json and `thinking=` on
  `AiStructuredOutputClassifier`. A structured-output classifier that
  builds its own client (the router's included) now classifies with
  thinking `off` by default; an always-on model applies its nearest level,
  which is recorded. A classifier handed an existing client keeps that
  client's level unless `thinking=` is passed.
- `AIBatchRequestItem.thinking`: each Anthropic batch request now gets the
  same thinking mapping as a single call (default the client's level), and
  `AIBatchJob.thinking` records each request's resolution by `custom_id`.
  Batches used to omit thinking fields entirely.

### Changed

- A provider's own thinking field in `provider_options` (`thinking`,
  `output_config.effort`, `reasoning_effort`, `reasoning`,
  `thinking_config`, or the Bedrock fields under
  `additionalModelRequestFields`) still decides that call, but the layer
  now adds no thinking field of its own beside it, records the call with
  `applied` empty and reason `provider_option` (it used to record the
  configured level as applied), and logs one WARNING per client and field
  naming the neutral `thinking_level` option
  (`ai_thinking_event=provider_option`).
- The router's classifier spends no thinking tokens by default (it used to
  run at the completions level, medium unless configured).

## 3.11.0

### Added

- models.json holds everything but secrets. New sections:
  - `providers`: `openai` (`base_url`, `user`), `anthropic` (`base_url`,
    `admin_base_url`, `user`), `google` (`auth_method`, `project_id`,
    `location`, `base_url`), `aws` (`region`), `openai_compatible`
    (`base_url`, `structured_output`, `context_window`), and
    `azure_speech` (`region`);
  - `middleware`: the PII redaction and observability list the middleware
    YAML held, validated entry by entry the same way;
  - `videos.bedrock_output_s3_uri` and top-level `strict_deprecations`.
- The schema covers the new sections, and `config_schema validate` checks
  the middleware entries in models.json too.
- `scripts/migrate2json.py` moves the new keys and embeds the YAML that
  `AI_MIDDLEWARE_CONFIG_PATH` names.

### Deprecated

- The environment keys these fields replace: `OPENAI_BASE_URL_OVERRIDE`,
  `OPENAI_USER`, `ANTHROPIC_BASE_URL_OVERRIDE`,
  `ANTHROPIC_ADMIN_BASE_URL_OVERRIDE`, `ANTHROPIC_USER`,
  `GOOGLE_AUTH_METHOD`, `GOOGLE_PROJECT_ID`, `GOOGLE_LOCATION`,
  `GOOGLE_GEMINI_BASE_URL_OVERRIDE`, `OPENAI_COMPATIBLE_BASE_URL`,
  `OPENAI_COMPATIBLE_STRUCTURED_OUTPUT`, `OPENAI_COMPATIBLE_CONTEXT_WINDOW`,
  `MICROSOFT_COGNITIVE_SERVICES_REGION`, `BEDROCK_VIDEO_OUTPUT_S3_URI`,
  `AI_STRICT_DEPRECATIONS`, and `AI_MIDDLEWARE_CONFIG_PATH`. One still set
  is accepted and wins over the file, with one warning per key naming the
  models.json field (`ai_config_event=deprecated_selection_key`).
  `AWS_REGION` is not deprecated: AWS hosts set it themselves, so it wins
  without a warning, and `providers.aws.region` serves when it is unset.

### Changed

- `env_template` lists secrets only. The README documents models.json
  fields in place of the deprecated keys.
- A base-URL validation error names the models.json field as well as the
  environment key.

## 3.10.0

### Added

- Published JSON Schemas for both configuration files, generated from the
  pydantic models that load them: `models.schema.json` for models.json and
  `middleware.schema.json` for the middleware YAML. They ship in the
  package under `ai_api_unified/schemas/` and are published from the repo;
  `models_sample.json` references its schema with `"$schema"`, and the
  middleware example with a `yaml-language-server` line. Where a loader
  accepts several spellings, the schema accepts each.
- `python -m ai_api_unified.config_schema validate FILE...` checks
  models.json or middleware files the way the library loads them and exits
  1 on any error; `print models|middleware` and `write` (regenerate the
  shipped files) round it out.
- models.json accepts a top-level `"$schema"` key.

### Changed

- `completions.thinking` is validated when models.json loads, so a
  misspelled level fails there instead of at the first client build.

## 3.9.0

### Added

- Config identity. Every completions client the factory builds records a
  `config_id`, a 12-character hash of the routing configuration (primary,
  fallbacks, trigger reasons, router, cooldown, thinking), and the
  optional top-level `config_version` label from models.json. Both ride
  on every call as the `config_id` / `config_version` observability tags
  (so every input, output, and cost event and the request cost report
  carry them), on the router's `routed` record, and as `config_id` on the
  `tier_exhausted`, `failover`, `served_by_fallback`, and
  `chain_exhausted` records. Read them as `client.config_id` and
  `client.config_version`. Caller-set tags win.
- Startup requirements: `completions.require` in models.json (or the
  factory's `require=`) declares what every route (the default chain and
  each router tier) must offer: `capabilities` its primary must support,
  and `second_provider` (a model on a provider other than the primary's).
  Checked once at build from each engine's model table, without building
  a client. `mode: "warn"` (default) logs `requirement_unmet`; `"strict"`
  raises. Export `AIConfigRequirements`.
- `request_cost_scope(..., dict_default_tags=...)` for tags a request
  carries unless the caller's own tags set them.

## 3.8.0

### Added

- Router options, all off by default:
  - `thinking` per tier. A tier without one uses the router's level; a
    per-call level still wins.
  - `classifier.min_confidence` (0 to 1). A pick below it goes one tier up
    (route method `low_confidence`). A classifier that reports no
    confidence keeps its pick. Also read from the top-level `classifier`
    section of models.json.
  - `provider_options["route_floor"]` on structured-output and
    conversation calls: the pick is raised to at least that tier (route
    method `floor`). An override or a tool-shaped history is never moved.
  - `followup: "ratchet"`: a follow-up turn of a plain conversation never
    goes below the tier that served the client's previous call. Exact
    with one client per conversation; a shared client passes
    `route_floor` instead.
  - `on_exhausted: "any"`: once no tier above can serve, the router tries
    the tiers below the pick, nearest first, logging `tier_descended`
    (WARNING) and `direction: down` on `tier_exhausted`.
- `classifier_costly` (WARNING, once at build) when the classifier's input
  rate is at or above the cheapest priced tier primary's.

### Changed

- `tier_exhausted` records carry `direction` (`up` or `down`).
- A tier that cannot be built logs "moving to" instead of "escalating
  to", since with `on_exhausted: "any"` the next tier may be lower.

## 3.7.0

### Added

- Cooldowns for fallback chains and router tiers. A candidate that fails
  with a trigger reason now rests for a period keyed to the reason (30 s
  for `unavailable`, `rate_limited`, `timeout`; 5 min for
  `quota_exhausted`, `model_unavailable`; 1 h for `auth_rejected`; none
  for `invalid_output`), and requests during the rest start at the next
  candidate instead of paying its retry backoff again. A resting
  candidate is tried last, never dropped, so a cooldown cannot fail a
  request that would otherwise be served. Benches are per process, shared
  by every chain and tier, end when the candidate serves a request, and
  are dropped when the engine's credentials change. Configure with
  `completions.cooldown` in models.json (`true`, `false`, or
  `{"enabled": ..., "seconds": {...}}`) or the factory's `cooldown=`.
  New log events `candidate_cooldown` (WARNING), `candidate_recovered`
  (INFO), `candidate_resting` (DEBUG). Exports `AIFallbackCooldownPolicy`
  and `AiCandidateCooldowns`. ADR-0023.

### Changed

- On by default: a chain that used to start every request at a failing
  primary now starts at the next candidate for the rest period. Set
  `"cooldown": false` to keep the old behavior.
- A provider outage at startup no longer stops the client. The Gemini
  engine's init-time `models.get` treats a 5xx, a 429 rate limit, a
  timeout, or a refused connection as an outage: it logs a WARNING and the
  build goes on. A bad key, a denial, an unknown model, or a daily quota
  still raises. Every other engine already built without calling its
  provider, so a primary that is down at startup now serves through its
  chain and is retried each time its rest ends.
- The `served_by_fallback` log names the candidate whose failure started
  the failover, which is no longer always the starting one.

## 3.6.0

### Changed

- The configured-model check now verifies that each model can be reached,
  not only that it exists. A new status, `unreachable`, covers a missing
  key, a key the provider rejects as invalid, a missing base URL for an
  OpenAI-compatible server, and a missing extra. In `prune` mode an
  unreachable fallback, tier model, or classifier is dropped with a
  WARNING (`ai_model_check_event=model_unreachable`); `strict` raises on
  it; an unreachable primary raises `AiProviderConfigurationError`.
  Before, these were `unverifiable` and kept, so a fallback with a bad
  key surfaced only at the first failover. A 403 permission denial on
  the catalog call stays `unverifiable`, since it may not cover inference.
- The check runs on every completions client build, including a lone
  primary with no chain or router. It used to run only when a chain or
  router was configured.
- Check results are memoized per engine, model, base URL, and a one-way
  hash of the engine's credential settings, so a rotated key or an edited
  `models.json` re-probes exactly the models it affects, and nothing else
  is probed twice. A transient probe error is no longer memoized.
- Bedrock client-side errors other than missing credentials (a bad
  region, an unreachable endpoint) are now `error` instead of
  `unverifiable`, so they are retried on the next build.
- The missing-primary error names `completions.engine` /
  `completions.model` in models.json instead of the deprecated `.env`
  keys. ADR-0022.

## 3.5.1

### Security

- Downloaded video files stay inside the output directory. The OpenAI
  engine named the file after the job id from the provider response
  without sanitizing it, so a malicious or compromised endpoint (for
  example a gateway behind `OPENAI_BASE_URL_OVERRIDE`) could return an id
  such as `../../.ssh/authorized_keys` and overwrite a file outside
  `VIDEO_OUTPUT_DIR`. All three video engines (OpenAI, Gemini, Bedrock Nova
  Reel) now share one guard: characters other than letters, digits, `.`,
  `-` and `_` become `_`, a name made only of dots raises `ValueError`, and
  the resolved path must sit inside the output directory. Ordinary job ids
  keep the same filenames as before.

## 3.5.0

### Added

- Thinking levels. Configuration and code state how much a model should
  think as one provider-neutral level, `off`, `minimal`, `low`, `medium`,
  `high`, or `max` (`AIThinkingLevel`), and each engine applies it through
  its provider's own control: Anthropic adaptive thinking and
  `output_config.effort` (or `budget_tokens` on pre-4.6 models), OpenAI
  `reasoning_effort` (Chat) and `reasoning.effort` (Responses), Gemini
  `thinking_level` (3.x) or `thinking_budget` (2.5), and the same Claude
  fields under Bedrock's `additionalModelRequestFields`. Set it with
  `completions.thinking` in `models.json`, the `thinking=` factory
  argument, `client.thinking_level`, per call with
  `other_params.thinking` (text methods) or
  `provider_options={"thinking_level": ...}` (conversation and structured
  methods). `capabilities.thinking` lists the standard levels a model honors
  exactly; a model that cannot honor the requested level applies the nearest
  one it supports (ties go lower) and records both on `result.thinking` /
  `client.last_thinking` (`AIThinkingResolution`), on the observability
  events (`thinking_requested`, `thinking_applied`, `thinking_exact`), and
  in an `ai_thinking_event` log line. A forced `tool_choice`, an assistant
  prefill, or a `max_tokens` too small for a thinking budget turns thinking
  off on models that allow it, with the reason recorded.

### Deprecated

- The `.env` model-selection keys (`COMPLETIONS_ENGINE`,
  `COMPLETIONS_MODEL_NAME`, `COMPLETIONS_FALLBACKS`, `EMBEDDING_ENGINE`,
  `IMAGE_MODEL_NAME`, `AI_VOICE_ENGINE`, and the rest of the keys
  `models.json` replaced in 3.2.0). A key still set in the process
  environment or `.env` is accepted and overrides the file, and the library
  logs one warning per key naming the `models.json` field and the migrator
  (`poetry run python scripts/migrate2json.py --comment-env`;
  `ai_config_event=deprecated_selection_key`). `env_template` and the
  README no longer list them; `models_sample.json` documents every
  selection. The thinking level has no `.env` key at all.

### Changed

- **The default thinking level is `medium` on every model with a thinking
  control.** Models whose thinking was off unless a caller passed a
  provider-specific option (Claude Opus 4.7/4.8 and Sonnet 4.6 with
  adaptive thinking, Claude 4.5 and older with a 4096-token budget, Gemini
  2.5 with an 8192-token budget, OpenAI reasoning models at
  `reasoning_effort: medium`) now think at medium by default, which raises
  their output tokens, latency, and cost. Set `completions.thinking` to
  `"off"` in `models.json` to keep the previous behavior where the model
  allows it. A caller's own provider option (`thinking`,
  `reasoning_effort`, `thinking_config`) still wins over the level.

## 3.4.0

### Added

- Billed failures are costed. A structured answer that is not valid JSON,
  not a JSON object, or fails the response model now raises
  `StructuredOutputValidationError` (a `ValueError`, so existing handlers
  keep working) carrying the discarded answer's `usage`, `raw_text`, and
  `finish_reason`; `StructuredResponseTokenLimitError` gains `usage`. The
  observed-call runtime reads the usage off the exception, so the request's
  line item is billed and priced, `billed_calls` and `wasted_usd` count it,
  and the per-call cost event fires with `outcome: "error"` and
  `error_type` (successful calls carry `outcome: "ok"`). A new
  `on_billed_error` hook on `AiApiObservabilityMiddleware` (non-abstract)
  carries it.
- `AiFallbackReason.INVALID_OUTPUT`, off by default: with it in
  `fallback_on`, the chain tries the next model and the router escalates on
  bad structured output, and each discarded answer is a wasted line item on
  the request's cost report.

## 3.3.0

### Added

- Per-request cost. A request (a router or fallback call, a plain engine
  call, or a caller's `request_cost_scope()`) records one line item per
  provider call it makes: the classifier, each failed attempt, each
  fallback, and each escalation. `client.last_request_cost` returns an
  `AIRequestCostReport` with `total_usd`, `classifier_usd`, `wasted_usd`
  (billed answers nobody used), `billed_calls`, `failed_calls`,
  `unpriced_calls`, `served_by`, and the `calls` list
  (`AIRequestCostLineItem`). The ledger is kept whether or not the
  observability middleware is enabled. With `emit_cost` on, the outermost
  scope emits one `ai_api_request_cost` event on the cost topic; per-call
  cost events are unchanged and gain `tag_request_id`. The router's
  classifier call now carries the `route_id` tag, and the routed log's
  `classifier_usd_cost` comes from the same pricing as the classifier's cost
  event (cache tokens included). ADR-0020 amends ADR-0014 and ADR-0016.

## 3.2.0

### Added

- `models.json`: one file for every model selection. `AI_MODELS_CONFIG`
  names it (a path to `.json`, `.yaml`, or `.yml`, or inline JSON); unset
  means `./models.json` when it exists; blank turns the file off. Sections:
  `allow` and `deny` (model policy), `completions` (engine, model,
  fallbacks, fallback_on, retry_policy), `classifier`, `router`,
  `model_check`, `embeddings`, `images`, `videos`, `voice`, and
  `geo_residency`. Every `.env` selection key keeps working and overrides
  the file (precedence: factory argument, process environment, `.env`,
  file, default), so a deployment can pin one value without editing the
  file. Secrets, AWS region, base-URL overrides, and the middleware config
  path stay in `.env`. `models_sample.json` documents every section.
- Allow and deny lists over models. Entries are `engine:model` globs
  (`claude:*`, `*:gpt-4*`, a bare `bedrock` means `bedrock:*`); deny wins
  over allow and an empty allow list allows everything. A denied fallback,
  tier, or classifier model is pruned exactly like a missing one, with
  `configured ... is denied by policy pattern '...' and will be ignored`
  (`ai_model_policy_event=model_denied`); a dropped tier routes to the next
  higher surviving tier. A denied primary, or an explicit request for a
  denied completions, embeddings, image, or video model, raises
  `ValueError` naming the pattern.
- `AI_MODEL_CHECK_TIMEOUT_SECONDS` (or `model_check.timeout_seconds` in the
  file) bounds each existence probe.
- `scripts/migrate2json.py` generates `models.json` from the current
  directory's `.env`: each selection key lands in its section, a router
  file named by `COMPLETIONS_ROUTER_CONFIG` is embedded, structural
  defaults (model check mode and timeout, `fallback_on`, `on_exhausted`)
  come from `models_sample.json`, the allow and deny lists start empty, and
  secrets stay in `.env`. `--comment-env` comments the moved keys out.

## 3.1.0

### Added

- Configured-model check. When a fallback chain or a router is configured,
  the factory verifies every model it names (the completions LLM, each
  chain candidate, each tier candidate, and the router's classifier) with
  one free metadata call per model, in parallel, memoized for the life of
  the process so a model is probed once however many clients reference it.
  A model the provider reports missing is pruned from the effective
  configuration with a WARNING (`ai_model_check_event=model_missing`:
  "configured model X is not available and will be ignored"); a router
  tier left with no models is dropped and requests for it go to the next
  higher surviving tier, never a lower one (`router_tier_pruned`). A
  missing classifier model degrades the router to its default route. The
  primary completions model cannot be pruned: when it is missing the
  factory raises. Models the probe cannot ask about (no credentials, no
  extra, an auth rejection, a server without a model catalog) are kept and
  logged at INFO as `model_unverifiable`; a probe error keeps the model
  and logs `model_check_error`. `AI_MODEL_CHECK` selects `prune`
  (default), `strict` (raise on any missing model), or `off`.
  `AIFactory.last_model_check_report()` returns the results.
- Probes: OpenAI and Responses `models.retrieve`; the Decisions API's
  fixed model set plus `models.retrieve`; OpenAI-compatible servers'
  `/models` list (unverifiable when the server has none); Anthropic
  `models.retrieve`; Gemini `models.get` on the raw id (the Gemini engine
  substitutes its default for an unknown id, which the probe catches);
  Bedrock `get_foundation_model`, or `get_inference_profile` for geo-prefixed
  ids, in `AWS_REGION`.
- `tests/test_configured_models_nonmock.py`: a live test that checks every
  model named by your own `.env` and router config.

## 3.0.0

A major release: classification becomes a capability of the library, and a
complexity-based model router sits above completions. Existing completions,
embeddings, images, videos, and voice APIs are unchanged; the major bump
marks the new public surface (`AIBaseClassifier`, `AiRouterCompletions`,
and their configuration) and the new default classifier behavior when
`OPENAI_API_KEY` is set.

### Fixed

- Settings that `EnvSettings` does not declare as fields (`COMPLETIONS_FALLBACKS`,
  `COMPLETIONS_FALLBACK_ON`, `COMPLETIONS_RETRY_POLICY`, and the new
  `CLASSIFIER_*` and `COMPLETIONS_ROUTER_*` keys) were only read from the
  process environment, never from `.env`: pydantic-settings stores undeclared
  `.env` keys lowercased and `get_setting` looked them up by their upper-case
  name. `.env` values now resolve as documented.

### Added

- Model routing. `AIFactory.get_ai_completions_client(router=...)`, or the
  `COMPLETIONS_ROUTER_CONFIG` setting (a JSON file path or inline JSON),
  returns an `AiRouterCompletions` that classifies each request's latest
  user text with a classification engine and sends it to the tier of
  models the classifier names. A config is an ordered list of tiers,
  ascending capability, each an `engine:model` chain; the chain is an
  `AiFallbackCompletions`, so provider failures, engine families, and
  same-account skips behave as without a router. The configured
  completions LLM (and its fallback chain) is the default route. Tier
  names easy, medium, and hard carry built-in descriptions.
- Routing policy: a tier's chain exhausted on a trigger reason escalates
  to the next tier up (`on_exhausted: escalate`, or `raise`). The
  classifier never fails a call: no classifier, a classifier error, or a
  refusal routes to `default_tier` or the default route and logs why.
  Engine-shaped histories (tool turns) skip the classifier and stay in a
  tier of their family. Per-call control: `provider_options={"route":
  "<tier>" | "default"}` or `client.for_tier(name)`.
- Routing decisions are always logged on
  `ai_api_unified.completions.ai_router_completions` with an
  `ai_router_event` field: `routed` (every call; tier, method, classifier
  engine and model, confidence, probabilities, latency, classifier tokens
  and cost), `classifier_unavailable`, `classifier_failed`,
  `tier_exhausted`, `tier_unbuildable`. Route tags (`route_id`,
  `route_tier`, `route_method`) ride on every downstream engine event.
- `COMPLETIONS_ROUTER_CLASSIFIER` (`engine:model`, or `none`) picks the
  router's classifier; otherwise the classification factory's resolution
  applies (`CLASSIFIER_ENGINE`, then `openai-decisions` when
  `OPENAI_API_KEY` is set).

- Classification as a capability. `AIFactory.get_ai_classifier_client()`
  (settings `CLASSIFIER_ENGINE`, `CLASSIFIER_MODEL_NAME`) returns an
  `AIBaseClassifier` with `classify_choice`, `classify_predicate`, and
  `classify_score`, plus async twins, all returning an
  `AIClassificationResult`. The first engine family classifies through
  structured output: the registry maps `openai`, `openai-responses`,
  `openai-compatible`, `claude`, `google-gemini`, `bedrock`, and
  `anthropic` to `AiStructuredOutputClassifier`, which wraps that
  completions engine and asks it for a one-field enum answer. Bedrock
  vendor models without structured output are not offered. Every call runs
  the PII middleware, truncates the input to `capabilities.max_input_chars`
  (head and tail), and is metered: structured-output classifiers inherit
  the wrapped engine's cost events and tag them `classifier_role`; a call
  that cannot be metered logs `classifier_unmetered`.
- `openai-decisions`: classification through OpenAI's Decisions API
  (`POST /v1/decisions`, model `gpt-6-luna`), with native choice, predicate,
  and score answers and their probabilities. It is the default classifier
  when `CLASSIFIER_ENGINE` is unset and `OPENAI_API_KEY` is set. The call
  goes through the SDK's generic `post`, so the pinned 2.x SDK serves it.
  Cost events price it under the new registry key `decisions/gpt-6-luna`
  ($0.10 per 1M input tokens, output free); a response without `usage` is
  estimated from the request text and reported as `token_source=estimated`.
  The model router that consumes classifiers lands in the next PR of this
  feature.

## 2.35.1

### Fixed

- OpenAI reports exhausted prepaid credits as a 429 with
  `code: credit_balance_exhausted` (and `type: insufficient_quota`). Only
  the `insufficient_quota` code was recognized, so that response classified
  as `RATE_LIMITED`: the engine backed off and retried before the fallback
  layer moved on, and the same-account skip did not apply. It now
  classifies as `QUOTA_EXHAUSTED`.
- `AiFallbackCompletions.price_per_1k_tokens` was a method that called the
  base class's property as a function, so it raised `TypeError`. It is now
  a property, like the base, priced at the candidate that served the most
  recent call.

## 2.35.0

### Added

- Model fallback within an engine family on a conversation that already
  holds engine-shaped history. Such a turn used to be pinned to one
  candidate, so with the chain `claude:opus, claude:sonnet, google-gemini`
  a 529 from Opus after a tool call failed the turn though Sonnet reads the
  same history. The turn now tries the family's later candidates in chain
  order, under the same reason set and same-account skip as any call;
  candidates of other families are left out of that turn without being
  built. The next turn starts again at the family's first candidate.
- When a sibling then fails with no trigger reason (it may reject a block
  only its producer can replay, such as a signed thinking block), the
  client raises the failure that moved the call, with the sibling's error
  chained as `__cause__`, and logs `candidate_rejected_history`.
- `served_by_fallback` now reports `fallback_from` as the candidate the
  call started on, which on a family-bound turn may not be the primary.

## 2.34.0

### Added

- `AiFallbackReason.TIMEOUT`: the caller's deadline passed before the
  provider answered. It is off by default; add `timeout` to
  `COMPLETIONS_FALLBACK_ON` or `fallback_on` to treat a provider that hangs
  under load as an outage. It is neither transient (no in-engine backoff
  on top of the SDK's own timeout retries) nor account-wide (a hung model
  says nothing about the account's other models). Pair it with a short
  `request_timeout_seconds` and `retry_policy="none"`; the README explains
  why.
- Gemini now maps the SDK's unwrapped httpx transport errors
  (`httpx.TransportError`: a timeout, a refused connection, a reset
  mid-response) to `AiProviderRequestError`, so a Gemini timeout or failed
  connection reaches the fallback layer like the other engines' do.

### Changed

- A client-side timeout's `fallback_reason` is now `TIMEOUT` rather than
  `None`. Callers that inspect the reason see the change; the fallback
  layer's default behavior does not change.

## 2.33.0

### Added

- `AiFallbackReason.AUTH_REJECTED`: the provider rejected the credentials or
  the account. Set for 401 and 403 on every engine, for Anthropic
  `authentication_error` and `permission_error` (including a disabled
  organization), for Gemini's "API key not valid" 400, and for Bedrock
  `AccessDeniedException`, `UnrecognizedClientException`,
  `InvalidSignatureException`, and `ExpiredTokenException`. Before this
  release these errors carried no reason, so a revoked key failed the call
  instead of moving to the next provider.

- After a `QUOTA_EXHAUSTED` or `AUTH_REJECTED` failure, the fallback client
  skips the call's later candidates on the same account (same engine and
  `base_url`) and logs `candidate_skipped`. A chain such as
  `claude:sonnet, claude:haiku, google-gemini:...` no longer spends a
  request on Haiku when the Anthropic spend cap is reached. Failures scoped
  to one model keep the sibling candidates: Gemini quotas, and Bedrock
  `ServiceQuotaExceededException` and `AccessDeniedException` (model access).
  `AiProviderRequestError.account_wide` carries the scope.

### Changed

- `AUTH_REJECTED` is in the default fallback set
  (`unavailable,rate_limited,quota_exhausted,auth_rejected`). To keep a
  rejected key failing loudly, set `COMPLETIONS_FALLBACK_ON` or
  `fallback_on` without it.
- Anthropic's workspace spend cap ("You have reached your specified
  workspace API usage limits") is now `QUOTA_EXHAUSTED`. It arrives as a 400
  `invalid_request_error`, which was read as a malformed request, so a
  reached cap failed every call instead of failing over.
- OpenAI `billing_hard_limit_reached` (a 400) is now `QUOTA_EXHAUSTED`.
- Engines with their own retry schedule (Bedrock, Gemini, OpenAI
  `strict_schema_prompt`) stop retrying on `AUTH_REJECTED`, and Bedrock no
  longer backs off on `UnrecognizedClientException`,
  `InvalidSignatureException`, or `ExpiredTokenException`.

## 2.32.1

### Fixed

- Model fallback sent the turn after a failover back to the primary and it
  failed with a 400 (#65). The `openai` engine saved a text-only assistant
  turn with the SDK's empty fields (`annotations: []`), the router did not
  recognize those as OpenAI-shaped, and Anthropic rejected the unknown key.
  Two fixes: the `openai` engine now drops empty SDK fields when it saves a
  turn, so a text-only turn replays as plain `{"role", "content"}` on any
  engine; and the router treats an assistant message carrying any OpenAI
  SDK field (`annotations`, `refusal`, `audio`, `function_call`,
  `tool_calls`) as OpenAI history. The router also recognizes Responses API
  message items, which carry both a `type` and a `role`, as
  `openai-responses` history rather than Anthropic content blocks.
- Two more cases of the same bug, found while fixing it. A message with a
  `name` key counted as provider-neutral; OpenAI accepts `name`, Anthropic
  and Bedrock reject it, so a neutral message may now carry only `role`
  and `content`. And an assistant message with a key no engine family
  lists (for example `reasoning_content` from an OpenAI-compatible server)
  routed to the primary with fallback on; it now stays on the candidate
  that served the previous call. A parametrized test now saves a text turn
  from each of the five engines through its real serialization and checks
  that the router recognizes it.

## 2.32.0

### Added

- Model fallback. `AIFactory.get_ai_completions_client(fallbacks=...)`, or
  the `COMPLETIONS_FALLBACKS` setting (`engine:model` pairs, in order),
  returns an `AiFallbackCompletions` that retries a failed request on the
  next candidate. The primary is built up front as before; each fallback
  is built the first time a request needs it, and one that cannot be built
  is logged and skipped. A request moves on only when the engine raises
  `AiProviderRequestError` with a `fallback_reason` in the configured set:
  `UNAVAILABLE`, `RATE_LIMITED`, and `QUOTA_EXHAUSTED` by default, set with
  `fallback_on` or `COMPLETIONS_FALLBACK_ON`. `MODEL_UNAVAILABLE` is off by
  default. Every other exception propagates. Conversations fail over while
  the history is provider-neutral; after that the turn goes to a candidate
  of the engine family that shaped the history, so one client can serve
  conversations on different engines. Streams fail over only before the
  first chunk; batches, token counting, and capabilities always use the
  primary; cost helpers price at the candidate that served the last call.
- `AITurnResult` and `AIStructuredOutputResult` gained `provider_engine` and
  `model_name`, set by a fallback client to the candidate that served the
  call; `AiFallbackCompletions.last_route` reports it for calls that return
  a string.
- `provider_options={"fallback": "none"}` keeps one call on the primary.
  The wrapper removes the key before the options reach an engine.
- `AiFallbackCompletions.build_tool_result_message` accepts `messages=` so
  the tool result takes the shape of the engine that produced the history.
- Every engine implements the `_raise_request_error` hook, so a fallback
  client can classify the raw SDK error a streaming call raises at its
  first chunk.
- Fallback log events on `ai_api_unified.completions.ai_fallback_completions`:
  `failover` (ERROR), `served_by_fallback` (WARNING), `chain_exhausted`
  (ERROR), `candidate_unbuildable` (ERROR), and `candidate_skipped`
  (WARNING), each with an `ai_fallback_event` field and the candidates and
  reason involved.
- Exports: `AiFallbackCompletions`, `AIFallbackCandidate`,
  `DEFAULT_FALLBACK_REASONS`.

## 2.31.0

### Added

- `AiFallbackReason` and `AiProviderRequestError.fallback_reason`: a
  provider-neutral signal that says whether a different model might serve
  a failed request. Values are `UNAVAILABLE` (5xx, overloaded, model not
  ready, failed connection), `RATE_LIMITED` (transient 429),
  `QUOTA_EXHAUSTED` (billing, credit, or quota used up), and
  `MODEL_UNAVAILABLE` (unknown, retired, or out-of-region model). Each
  engine sets it from the provider's own error codes: Anthropic error
  types, OpenAI error codes, Bedrock Converse codes, and Gemini messages.
  Validation and authentication errors, client-side timeouts, and refusals
  carry `None`. `is_transient` reports whether the same model may recover.
  This is the signal a fallback layer acts on; the layer itself ships
  separately.

### Changed

- Engines that run their own retry schedule (Bedrock `send_prompt` and
  `strict_schema_prompt`, the Gemini backoff loop, and the OpenAI
  `strict_schema_prompt` loop) stop retrying as soon as an error classifies
  as `QUOTA_EXHAUSTED` or `MODEL_UNAVAILABLE`, and raise
  `AiProviderRequestError` (a `RuntimeError` subclass, as before) instead
  of a plain `RuntimeError` when a transport error exhausts the schedule.
  Gemini `send_prompt` and `strict_schema_prompt` now raise the typed error
  too, as the conversation and structured-output paths already did.

## 2.30.0

### Added

- `AIPromptCacheHint` and `AIPromptCacheRetention`: one provider-neutral way
  to ask for prompt caching. The hint marks the system prompt and tool
  definitions as a stable prefix. Pass it on `other_params.prompt_cache`
  (`send_prompt`, `asend_prompt`, `send_prompt_streaming`,
  `strict_schema_prompt`), as `prompt_cache=` on `send_conversation`,
  `send_structured_output`, and their async variants, or on
  `AIBatchRequestItem.prompt_cache`. Each engine maps it to its own control:
  - `claude`: a `cache_control` breakpoint on the system block; conversation
    turns also turn on automatic caching of the growing history.
  - Bedrock: a `cachePoint` after the system block on Claude and Nova models.
  - `openai` and `openai-responses`: `prompt_cache_key`, plus 24-hour
    retention on the models OpenAI offers it for.
  - `google-gemini`, `openai-compatible`, and other Bedrock models ignore it,
    as do `claude` and `openai` when `base_url` points at a gateway rather
    than the provider's own API host.
  `EXTENDED` retention asks for the longer cache (1 hour on Anthropic and
  Bedrock, 24 hours on OpenAI) only on models that accept it.
- `AICompletionsCapabilitiesBase.implicit_prompt_caching` and
  `supports_prompt_cache_hint` report, per model, whether the provider
  caches on its own and whether the engine honors the hint. Gemini 2.5 and
  3.x report implicit caching; on Gemini 3.x that cache becomes durable (up
  to 24 hours, no storage fee) on 2026-10-15.
- `AIBatchResultItem` reports `provider_cached_input_tokens`,
  `provider_cache_write_5m_tokens`, and `provider_cache_write_1h_tokens`, so
  cached Anthropic batches show their cache reads and writes.

### Fixed

- Bedrock billed every cache write at the 5-minute rate. It now reads the
  per-TTL split Converse reports in `usage.cacheDetails`.

## 2.29.1

### Fixed

- Bedrock `strict_schema_prompt` failed on Claude 4.6 and later. It sends an
  assistant pre-fill (a JSON code fence) with a matching stop sequence, and
  those models reject a pre-fill with a 400; Claude 4.7 and later also
  reject the `temperature` it sets. Each model now gets a request it
  accepts:
  - Claude Opus 4.6, which has native structured output on Bedrock, uses
    Converse `outputConfig`, like the open-weight models already did;
  - Claude Sonnet 4.6, Claude 4.7 and later (including the Claude 5
    family), and DeepSeek R1 send a plain request with no pre-fill and no
    stop sequence, and the JSON is extracted from the reply, whether bare,
    fenced, or surrounded by prose;
  - Claude 4.7 and later get no `temperature`.
  Nova and Claude 4.5 and older keep the pre-fill request. DeepSeek R1's
  `strict_schema_prompt`, which raised a capability error in 2.29.0, now
  works.

## 2.29.0

### Added

- `openai-compatible` completions engine for any server that speaks the
  OpenAI Chat Completions protocol (vLLM, Ollama, LiteLLM, and hosted
  vendors with an OpenAI-compatible endpoint). It is configured with
  `OPENAI_COMPATIBLE_BASE_URL` (required), `COMPLETIONS_MODEL_NAME`
  (required), `OPENAI_COMPATIBLE_API_KEY` (optional),
  `OPENAI_COMPATIBLE_STRUCTURED_OUTPUT` (`json_schema` or `json_object`),
  and `OPENAI_COMPATIBLE_CONTEXT_WINDOW`, and it accepts the factory
  `base_url` argument.
- `AiOpenAICompatibleCompletions`, the base for vendor engines. A subclass
  sets class attributes for its API key and base-URL settings, default
  endpoint, model catalog and context windows, image-input and reasoning
  models, structured-output mode, and pricing-registry label.
- DeepSeek, Qwen, and GLM (Z.ai) models hosted on Amazon Bedrock, through
  the existing Bedrock engine and your AWS account. None of these calls
  reach the model makers' own services. Cataloged with context windows,
  capability flags, and on-demand pricing from the AWS Price List API:
  `deepseek.v3.2`, `us.deepseek.r1-v1:0`, `qwen.qwen3-next-80b-a3b`,
  `qwen.qwen3-235b-a22b-2507-v1:0` (us-east-2 and us-west-2 only),
  `qwen.qwen3-coder-next`, `qwen.qwen3-32b-v1:0`, `zai.glm-5`,
  `zai.glm-4.7`, and `zai.glm-4.7-flash`. All are text-only and support
  streaming. All except DeepSeek R1 support tool calls and schema-enforced
  structured output (verified live). None supports `count_tokens`.
- `bedrock` completions engine name, an alias for the Bedrock engine that
  does not name a model family (`COMPLETIONS_ENGINE=bedrock`).

### Changed

- The compatible engine differs from `openai` where compatible servers
  differ: it sends `max_tokens` instead of `max_completion_tokens`,
  `strict_schema_prompt` uses `response_format` instead of the legacy
  `functions` parameter, `json_object` mode puts the schema in the system
  prompt, organization identity reports none, and observability events
  carry the vendor label instead of `openai`.
- Bedrock `send_structured_output` sent the JSON schema as a dict, which
  botocore rejects before the request leaves the client, so it failed on
  every model. It now sends the JSON string Converse requires. A new test
  runs requests through botocore's own parameter validation.
- Bedrock `send_prompt` and `strict_schema_prompt` read only the first
  content block, so a reasoning model that puts its reasoning block first
  returned empty text. They now join every text block.
- Bedrock `strict_schema_prompt` on the DeepSeek, Qwen, and GLM models uses
  native structured output, since those models reject the stop sequence the
  existing path sends. DeepSeek R1, which also rejects the assistant
  prefill and has no native structured output, raises a capability error.
- A Bedrock "model identifier is invalid" error now adds that the model may
  not be offered in the configured region and names `AWS_REGION`.
- Tests no longer default to a hard-coded AWS profile; they use
  `AWS_PROFILE` when set and placeholder credentials otherwise. The dev
  dependencies add `botocore[crt]`, which `aws login` profiles need.
- Internal: the `openai` engine gained class attributes for the token field,
  registry label, and vendor display name, a `_build_capabilities` hook,
  and `AIOpenAIBase` gained `API_KEY_SETTING` and `_resolve_api_key`. The
  `openai` and `openai-responses` engines behave as before.

## 2.28.0

Model sweep, verified 2026-09-25 against the live models APIs of Anthropic,
OpenAI, and Google and against the AWS Bedrock model cards.

### Added

- Anthropic (`claude`): `claude-opus-5-5` ($4 / $20, cache reads $0.20) and
  `claude-fable-5-1` ($10 / $50, cache reads $0.25), both 1M context.
- OpenAI (`openai`, `openai-responses`): `gpt-6-astra`, `gpt-6-sol`,
  `gpt-6-luna`, `gpt-5.6-sol`, `gpt-5.6-terra`, and `gpt-5.6-luna`, all with
  a 1.05M context window, reasoning capabilities, and a `context>272k`
  pricing tier (2x input, 1.5x output above 272K input tokens).
- OpenAI images: `gpt-image-2`, `gpt-image-2.5-flare`,
  `gpt-image-2.5-sunburst`, `gpt-image-1.5`, and `gpt-image-1-mini`.
- Google Gemini: `gemini-3.8-flash` and `gemini-3.7-flash`; Gemini images
  `gemini-3.1-flash-image`, `gemini-3.1-flash-lite-image`, and
  `gemini-3-pro-image`; Cloud TTS `gemini-3.1-flash-tts-preview`.
- Bedrock: `us.amazon.nova-2-lite-v1:0` and the Claude 5.x inference
  profiles `us.anthropic.claude-fable-5-1`, `us.anthropic.claude-opus-5-5`,
  `us.anthropic.claude-opus-5`, and `us.anthropic.claude-sonnet-5`.
- Voyage: `voyage-4-large`, `voyage-4`, `voyage-4-lite`, `voyage-code-4`,
  `voyage-3.5`, and `voyage-3.5-lite`, each accepting 256/512/1024/2048
  output dimensions.
- ElevenLabs: `eleven_v3` (now generally available) and `eleven_flash_v2_5`
  as selectable models.

### Changed

- Engine defaults move one generation behind the newest cataloged model:
  `claude` `claude-opus-4-8` -> `claude-opus-5`; `openai` `gpt-5.4-mini` ->
  `gpt-5.6-luna`; `google-gemini` `gemini-3.5-flash` -> `gemini-3.7-flash`.
  Embedding defaults are unchanged because vectors from different models
  cannot be compared.
- The Gemini images engine now generates through `generate_content` with the
  native Gemini image models, defaulting to `gemini-3.1-flash-image`. It
  previously called Imagen 4 through `generate_images`, and Imagen 4 was
  withdrawn from the Gemini API on 2026-08-17, so every call to the old
  default failed with a 404. Gemini image models return one image per
  request, so `num_images` issues one request per image. `person_generation`
  is sent only in Vertex AI mode because the Developer API rejects it.
- OpenAI images default to `gpt-image-2` (was `gpt-image-1`, which shuts
  down 2026-10-23).
- OpenAI speech-to-text uses `gpt-transcribe` instead of `whisper-1`, which
  shuts down 2027-02-26.
- `claude-sonnet-5` is priced at $2 / $10. The launch rate became the
  standard price after Anthropic canceled the scheduled increase to $3 / $15.
- Bedrock Nova v1 context windows now match the model cards (128K Micro,
  300K Lite and Pro, 1M Premier, 200K for Claude 3.5 Haiku). The previous
  values were about 32 times too large, so the context guard never fired.
- `send_conversation(..., tool_choice=...)` raises `ValueError` before any
  request on `claude-opus-5-5` and `claude-fable-5-1` (native and Bedrock).
  Both models return a 400 for any forced tool choice.
- The image and video engines now apply the registry lifecycle policy at
  construction, as the completions and embeddings engines already did.

### Retired and deprecated

- Retired, so construction raises `AiProviderConfigurationError`: OpenAI
  `sora-2` and `sora-2-pro` (the Videos API shut down 2026-09-24 with no
  replacement), `dall-e-2`, `dall-e-3`; Google `imagen-4.0-*` (2026-08-17),
  `veo-3.0-generate-001`, `veo-3.0-fast-generate-001`,
  `veo-2.0-generate-001` (2026-06-30), and the `gemini-3-pro-image-preview`
  and `gemini-3.1-flash-image-preview` previews (2026-06-25). The OpenAI
  video engine remains registered so existing configurations get that
  explanation instead of an opaque 404.
- Deprecated, warning once per process: `o4-mini`, `gpt-4.1-nano`, and
  `gpt-image-1` (shutdown 2026-10-23); `gpt-image-1-mini` and
  `gpt-image-1.5` (2026-12-01); `gemini-2.5-flash-image` (2026-10-02).

## 2.27.0

### Removed

- `ai_api_unified.middleware.impl.middleware_extensibility_poc` is gone, along
  with its test. It was a 372-line feasibility spike for hard-wired SSN
  last-4 detection, dead since the PII redaction middleware shipped: nothing
  under `src/` imported it, no `__init__` exported it, and only its own test
  loaded it. Its own docstring said it was "not wired into the production
  middleware flow" while it shipped in every wheel. Production SSN redaction
  is unaffected and lives in the `middleware-pii-redaction` extra.

  This is a minor rather than a major bump: the module sat under
  `middleware/impl/`, outside the public surface the README documents, which
  is the stable base interfaces and the factories. Anyone importing it
  directly was reaching past that boundary into a module labeled a
  proof of concept.

### Changed


- Packaging metadata now states maturity and provenance: a
  `Development Status :: 5 - Production/Stable` classifier, audience and topic
  classifiers, and a `[project.urls]` table pointing at the repository, issues,
  and changelog. The PyPI page previously carried no status and no links.
- Added a GitHub Actions CI workflow. It runs the full mocked suite and the
  version-sync test on Python 3.11, 3.12 and 3.13, plus ruff and black. The
  repository had no automated checks before this.
- Added `CONTRIBUTING.md` and `SECURITY.md`.
- 18 tests in `test_google_gemini_nonmock.py` and `test_model_switch_nonmock.py`
  now carry the `nonmock` marker. They call live provider APIs, but nothing
  excluded them from `-m "not nonmock"` runs except an absent API key, so on
  a machine holding credentials they ran inside the mocked suite and billed
  real calls on every run. The 38 tests in `test_pii_redactor_nonmock.py` stay
  unmarked deliberately: Presidio runs locally, they reach no provider, and
  they belong in the mocked suite.
- `tests/conftest.py` no longer forces one developer's personal AWS SSO
  profile onto every run. It hardcoded that profile name and set
  `AWS_PROFILE` to it whenever the variable was unset, so the mocked suite
  raised `ProfileNotFound` on any machine without it, a fresh clone
  included. The profile is now used only when botocore can see it, with
  placeholder credentials as the fallback, and an explicitly chosen
  `AWS_PROFILE` still wins.
- Configured `per-file-ignores` for `E402` under `tests/`, where
  `pytest.importorskip` for an optional extra must precede the imports it
  guards. Those seven errors were the only thing standing between the existing
  lint command and a green CI job.
- Renamed `docs/middleware-extensibility-pattern-pii-poc.md` to drop `-poc`,
  marked it as delivered design history, and reworded the Titan
  `generate_embeddings_batch` docstring, which described the library itself as
  a POC. The PII redaction middleware it plans ships today as the
  `middleware-pii-redaction` extra.

Beyond the removal above, no functional change: no behavior of any engine,
factory, or middleware changed in this release.

## 2.26.1

- The `google_gemini` extra no longer states a protobuf range. It pinned
  `protobuf>=3.20.2,<5.0.0dev`, which made the extra uninstallable in any
  application already on protobuf 5 or later: pip reported
  `ResolutionImpossible`. protobuf is required here only transitively, by
  `google-api-core`, `google-cloud-speech`, `google-cloud-texttospeech` and
  `proto-plus`, each of which enforces its own range. This library imports
  protobuf nowhere, so any range it declared could only conflict with theirs.
- The `googleapis-common-protos` entry is gone for the same reason. It was
  never imported here, `google-api-core` and `grpcio-status` both require it,
  and the stated floor of `>=1.63.0` sat below the `>=1.69.2` that
  `google-api-core` actually requires.
- Installs are verified against protobuf 4.25.8, 5.29.5, 6.33.6 and 7.36.1.
- The lock moved across the protobuf and gRPC chain: protobuf 4.25.8 to 6.33.6
  and `grpcio-status` 1.62.3 to 1.84.0, which had been held 19 minor versions
  behind `grpcio` by the old ceiling, since 1.63 and later require protobuf
  5.26 or newer.

## 2.26.0

- Every completions engine now honors the `provider_options` contract in
  `AIBaseCompletions`: "engines ignore keys they do not understand." None of
  them did. Each forwarded the caller's keys to its SDK, which failed inside
  the caller's process before any request was sent — Gemini into
  `GenerateContentConfig`, which forbids extra fields; anthropic, openai, and
  openai-responses as keyword arguments to a `create()` that declares no
  `**kwargs`; bedrock into botocore's client-side parameter validator. That
  broke the cross-provider fallback `provider_options` exists to serve: a
  caller tuned for one engine could not keep its options when failing over.
- `_split_provider_options` now filters merge keys through a new
  `_known_provider_option_keys` hook before returning them. Dropped keys are
  logged at warning level, so an ignored option stays discoverable.
- Each engine derives its accepted keys from its SDK rather than a hardcoded
  list: Gemini from `GenerateContentConfig`'s pydantic fields and their
  camelCase aliases, anthropic and the two openai engines from the `create()`
  signature, bedrock from the `bedrock-runtime` Converse input shape. An SDK
  that adds an option keeps working without an edit here, the lesson of the
  2.25.2 block-list regression.
- An engine whose SDK cannot be introspected forwards every key unchanged,
  and logs why. Dropping a caller's option on a guess is worse than passing it
  through and letting the SDK speak.
- The signature walk and its per-class cache live once on `AIBaseCompletions`.
  An engine whose options are keyword arguments implements only
  `_sdk_option_method`, handing back the unbound SDK method and a log label.
  The cache is keyed on the owning class through `__dict__`, so
  `AiOpenAIResponsesCompletions`, which subclasses `AiOpenAICompletions`,
  resolves its own options rather than inheriting the parent's.
- The reserved `retry_policy` key still splits out ahead of the filter.
- Minor rather than patch: an option a caller passes today is now dropped and
  logged instead of raising, which is a behavior change on a public argument.

## 2.25.3

- The bedrock engine now reads the Converse `ContentBlock` members from the
  installed `bedrock-runtime` service model instead of a hardcoded list.
  2.25.2 froze the 12 members present in botocore 1.43.40; botocore 1.43.80
  added `toolAddition` and `toolRemoval`, so on a current boto3 the engine
  raised `ValueError` for content blocks Converse accepts — the same
  in-process rejection 2.25.2 set out to remove. The member set resolves once
  per process and falls back to the built-in list when the model cannot be
  read.
- `tests/test_multi_engine_conversation_api.py` asserted the hardcoded list
  equalled the service model, so the mocked suite went red on any boto3
  upgrade rather than only when the library was wrong. It now checks that the
  resolved set matches the installed model, that the fallback names only real
  members, that a member a newer SDK adds passes through, and that an
  unreadable model falls back rather than breaking the send path.

## 2.25.2

- The bedrock engine now accepts the same documented `{role, content}` messages
  shape 2.25.1 fixed on google-gemini. It forwarded the caller's list straight
  to the Converse API, which requires `content` as a list of blocks, so botocore
  rejected a bare string client-side before the request left the process. This
  is the same defect as the Gemini one, on a second engine.
- `_normalize_messages` on the bedrock engine wraps string content as
  `[{"text": ...}]`. Converse already names the assistant role `assistant`, so
  only the content wrapping differs. Content that is already a list of Converse
  blocks passes through untouched, keeping a history built from
  `extend_messages_with_turn` and `build_tool_result_message` valid, and
  anything else raises a `ValueError` naming both helpers. The block test is
  that every key is a Converse `ContentBlock` member, not that some key is: an
  Anthropic block is `{"type": "text", "text": ...}`, which carries `text` but
  is rejected by botocore on the unknown `type` key, so a looser test would
  forward another engine's history into the failure this fix removes.
- All five completions engines are now covered by
  `TestDocumentedShapeAcrossProviders`, which sends the documented shape
  through each engine and validates what reaches the SDK against that
  provider's own client-side validator where one ships — the google-genai
  pydantic request model and the botocore Converse parameter validator. An
  engine whose wire shape diverges from the documented contract fails there
  rather than in a caller's process.
- Audited and unchanged: anthropic, openai, and openai-responses all accept
  string content natively, so they keep the identity default.

## 2.25.1

- The google-gemini engine now accepts the `{role, content}` messages shape
  that `AIBaseCompletions` documents and calls provider-neutral. It previously
  forwarded the caller's list straight to google-genai, which requires
  `{role, parts: [...]}`, so the call died on a pydantic `ValidationError`
  inside the caller's process before reaching the network. Cross-provider
  fallback could not work: the same caller code could drive Claude but not
  Gemini.
- The translation lives in a new `_normalize_messages` hook on
  `AIBaseCompletions`, which returns the caller's list unchanged. Every
  conversation and structured-output surface routes through it —
  `send_conversation`, `asend_conversation`, `send_structured_output`, and
  `asend_structured_output` — so an engine whose wire shape differs overrides
  one method and all four surfaces follow. Engines whose shape is already
  `{role, content}` keep the default and are unaffected.
- Gemini's override maps `content` to `parts` and renames the `assistant` role
  to `model`. Entries already carrying `parts` pass through untouched, so a
  history mixing caller-written messages with `extend_messages_with_turn` and
  `build_tool_result_message` output stays valid. Everything else raises a
  `ValueError` naming both helpers: an entry with neither string `content` nor
  `parts` belongs to another engine, and forwarding it would reach google-genai
  and raise the same in-process `ValidationError` this fix exists to prevent.
- `asend_prompt` and `send_prompt` take a string and were never affected.

## 2.25.0

- `list_model_names` on the google-gemini completions engine now checks the
  static model catalog against the provider's live `models.list` before
  answering. The catalog differs per auth path (Gemini API vs Vertex),
  project, and region, so the hardcoded `GEMINI_MODEL_SPECS` list could name
  models the current credentials cannot call. Observed live: the Gemini API
  no longer lists the 2.0-family spec entries, and a Vertex project answered
  404 for a spec entry the static list presented as callable.
- How much that check verifies depends on the auth path, and the docstring
  now says so. The Gemini API publishes `supported_actions`, so entries that
  cannot `generateContent` are dropped. Vertex publishes none — the SDK's
  Vertex converter does not map the field — and its publisher catalog is
  not scoped to `GOOGLE_LOCATION`, so there this is a name-presence check and
  a globally-listed model can still answer 404 in the configured region.
- The configured model is always listed, so `model_name` never goes missing
  from its own engine's list: the engine sends every request against
  `model_name`, so a list that omitted it would contradict the engine's own
  configuration.
- **Reading `list_model_names` on this engine can now make a blocking network
  call**, where every other engine returns a static literal. Callers should
  read it off the event loop, as the HTTP service already does. Both outcomes
  are cached per client instance and keyed on the configured model, so the
  cost is one round trip per TTL window (15 minutes on success, 1 minute
  after a failure) rather than one per read. A listing that succeeds but
  names none of the spec entries is a stable mismatch rather than a transient
  fault, so it takes the full window instead of re-querying every minute. A
  transient failure retries once, which absorbs a rate-limit blip without the
  multi-second sleep the completions retry budget would spend on a call that
  has an instant static fallback.
- When the listing call fails (offline, restricted credentials, mocked SDK),
  the property returns the full static list unchanged and logs the reason.
  That outcome is cached only for the short failure window, so a recovered
  provider is picked up quickly while a provider that cannot answer at all
  stops costing a round trip per read. A listing that succeeds but names none
  of the spec entries also serves the static list, under the full window as
  described above.
- **The Gemini 2.0 family is retired**: `gemini-2.0-flash`,
  `gemini-2.0-flash-001`, `gemini-2.0-flash-lite`, and
  `gemini-2.0-flash-lite-001` are removed from `GEMINI_MODEL_SPECS` and move
  from DEPRECATED to RETIRED in the pricing registry. Probed 2026-08-26:
  `models.list` no longer names any of them and `generateContent` answers 404
  for each, so their scheduled 2026-06-01 sunset has passed in fact. This
  matters most for the static list, which is what callers are served when the
  live catalog cannot be reached — a dead entry there would be advertised
  as callable on the one path that cannot check it.
- Constructing a client on a retired model now fails instead of warning and
  quietly falling back to the default model, so a pinned
  `COMPLETIONS_MODEL_NAME=gemini-2.0-flash` stops billing a different model
  than the one requested. Constructing the class directly raises
  `AiProviderConfigurationError` naming the replacement
  (`Model 'gemini-2.0-flash' (google) is retired; withdrawn on 2026-06-01;
  use 'gemini-2.5-flash' instead.`). Going through
  `AIFactory.get_ai_completions_client`, that message is currently replaced
  with `Unsupported COMPLETIONS engine`, which is a pre-existing masking bug
  in `_translate_config_exception` that also hid the 1.5 retirements; it is
  tracked separately and not changed here, since it affects every engine and
  capability. The call still fails fast either way.
- No deprecated completions model remains cataloged, so the client-level
  lifecycle test now covers the retired branch, and the deprecated branch
  stays covered at the registry level in `test_model_pricing.py`.
- `AIGoogleBase.list_models` gains optional `required_action`,
  `bool_strip_resource_prefix`, and `bool_propagate_errors` parameters, so the
  completions engine reuses that pager instead of carrying a second copy.
  Default behavior is unchanged for existing callers.

## 2.24.0

- Prompt-cache **writes** are now priced and billed. Priming a cache costs more
  than base input, so cost events previously under-reported cache-heavy
  workloads (a call writing 20k tokens to cache under-reported by ~67%).
- `AITokenRates` gains `cache_write_5m_per_1m` and `cache_write_1h_per_1m`. The
  premium depends on cache lifetime, so rates are stored per TTL rather than
  blended. Populated for all 9 Anthropic models at the documented 1.25x (5m)
  and 2x (1h) of base input.
- `compute_token_cost()` accepts `cache_write_5m_tokens` and
  `cache_write_1h_tokens`. Cache writes add to the cost rather than being
  carved out of `input_tokens` — unlike cache reads, providers report them
  separately from the prompt count. An unset rate falls back to the base input
  rate rather than to free.
- Observability result summaries carry `provider_cache_write_5m_tokens` and
  `provider_cache_write_1h_tokens`, extracted from Anthropic's per-TTL
  `usage.cache_creation` split (falling back to the aggregate
  `cache_creation_input_tokens` as 5-minute) and Bedrock's
  `cacheWriteInputTokens`. Cost events emit `cache_write_5m_tokens` and
  `cache_write_1h_tokens`.
- A call that reports only cache writes is now costed instead of being skipped
  as no-usage.
- `compute_completion_cost()` (the public real-cost API) accepts the same
  cache-write arguments, and `AITokenUsage` on `AITurnResult` /
  `AIStructuredOutputResult` carries `cache_write_5m_tokens` /
  `cache_write_1h_tokens`, so result objects agree with the cost stream.
- An unknown future cache TTL tier reconciles against the aggregate write count
  and bills at the 5-minute rate instead of billing as free.
- Free-by-design and not-yet-rated are recorded distinctly. OpenAI and Google
  carry an explicit zero cache-write rate (OpenAI writes are free; Google bills
  explicit-cache storage per hour rather than per written token), so their
  writes bill as free. An absent rate means charged-but-unrated and falls back
  to the base input rate; the five Bedrock completions entries (hosted Claude
  plus the four Nova models) are in that state, pending an authoritative AWS
  cache-write rate.

## 2.23.0

- Fixed OpenAI text-to-speech: every `text_to_voice` and `stream_audio` call
  raised `AttributeError` because pydantic's MRO skipped
  `AIOpenAIBase.__init__`. The voice constructor now invokes that shared
  initializer, so the inherited surface (`async_client`, organization lookup,
  `OPENAI_USER` caller attribution) works.
- Fixed OpenAI `stream_audio` passing an unsupported `stream=True` argument;
  streaming now uses the SDK's `with_streaming_response` API.
- Fixed a latent `AttributeError` in OpenAI `speech_to_text` rate-limit
  backoff (`time.sleep` called on the `time` function).
- Added `AIFactory.get_ai_voice_client(voice_engine=None, base_url=None,
  retry_policy=None)`; `AIVoiceFactory.create()` gains the same optional
  arguments and stays callable with none. The `base_url` and `retry_policy`
  arguments apply to the `openai` engine and are rejected with
  `AiProviderCapabilityUnsupportedError` on engines that cannot honor them.
- Voice caller attribution now flows through
  `AIVoiceBase._resolve_legacy_caller_id()`: OpenAI attributes to
  `OPENAI_USER` (falling back to `default_user`), other voice engines stay
  unattributed unless the application sets an observability context.
- A present-but-blank `COMPLETIONS_RETRY_POLICY` or `OPENAI_USER` is now
  treated as unconfigured across all engines instead of raising or silently
  dropping attribution; explicit blank constructor arguments still raise.
- Fixed `get_default_voice()` dropping `language`, `locale`, `accent`, and
  `gender` from the returned selection, which mislabeled synthesis language
  on Azure and Google.

## 2.22.0

- `claude-opus-4-1` is now RETIRED (Anthropic withdrew it 2026-08-05) with
  `claude-opus-5` as its replacement. Requesting it raises
  `AiProviderConfigurationError` at construction instead of emitting a
  deprecation warning. Callers still on it must switch models.
- Retired registry entries keep the pricing they carried while active, so
  cost enrichment can still price usage recorded before the withdrawal
  date. Lifecycle enforcement is independent of whether rates are present.
- Lifecycle messages now read a sunset date as history for retired models
  ("withdrawn on <date>") and as a schedule for deprecated ones
  ("scheduled for withdrawal on <date>").

## 2.21.0

- Catalog the latest models served by all three major completions
  providers (verified against each provider's live models API on
  2026-08-03), with registry pricing and capability entries:
  - Anthropic: `claude-opus-5` and `claude-sonnet-5` (both 1M context;
    Sonnet 5 priced at list rates, introductory pricing noted through
    2026-08-31). `claude-opus-4-1`'s recommended replacement is now
    `claude-opus-5`.
  - OpenAI: `gpt-5.5`, `gpt-5.4-mini`, `gpt-5.4-nano`, and `gpt-5.2` are now
    in the model list and context-window table (they were previously priced
    in the registry but not selectable).
  - Google Gemini: the 3.x generation — `gemini-3.6-flash`,
    `gemini-3.5-flash`, `gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`,
    and `gemini-3.1-pro-preview` (tiered >200K pricing) — with a
    reasoning-capable Gemini 3 capabilities branch.
- Engine defaults move to one generation behind the newest cataloged
  model: OpenAI `gpt-4o-mini` -> `gpt-5.4-mini`, Gemini
  `gemini-2.5-flash` -> `gemini-3.5-flash` (default and unknown-model
  fallback). The Claude default stays `claude-opus-4-8`, already one
  generation behind `claude-opus-5`. `env_template` now lists per-engine
  model choices including the new generation.
- Fix: `AiOpenAICompletions()` constructed with no arguments previously
  used the literal `"4o-mini"` (an invalid model ID) and never consulted
  `COMPLETIONS_MODEL_NAME`; the signature default is now empty so the
  environment setting and the `gpt-5.4-mini` fallback apply.

## 2.20.0

- Per-engine API base-URL overrides for `claude`, `openai`,
  `openai-responses`, and `google-gemini`, so provider traffic can route
  through an LLM gateway, an egress proxy, a recording proxy, or any
  OpenAI-compatible server: `ANTHROPIC_BASE_URL_OVERRIDE`,
  `OPENAI_BASE_URL_OVERRIDE`, `GOOGLE_GEMINI_BASE_URL_OVERRIDE`, or a
  `base_url` argument on the factory and engine constructors for per-client
  routing.
- Overrides must be https unless they target `localhost`, `127.0.0.1`, or
  `::1`; anything else raises `AiProviderConfigurationError` before a
  credential leaves the process. The resolved value is passed to each SDK
  explicitly, so the SDKs' own `OPENAI_BASE_URL` / `ANTHROPIC_BASE_URL` /
  `GOOGLE_GEMINI_BASE_URL` variables cannot take effect unvalidated.
- Organization-identity lookups (2.18.0/2.19.0) now derive from the resolved
  base URL, so finops attribution follows the gateway instead of calling the
  vendor directly. Exception: the Anthropic Admin API key grants org-wide
  read/write, so it does not follow `ANTHROPIC_BASE_URL_OVERRIDE`; set
  `ANTHROPIC_ADMIN_BASE_URL_OVERRIDE` to route that lookup too.
- The deprecated `OPENAI_BASE_URL` is now validated by the same https rules,
  closing a path where a process-wide value set by other tooling could send
  the API key to a plaintext host.
- Engines whose SDK cannot honor an override (Bedrock-routed, `titan`,
  `voyage`, voice) raise `AiProviderCapabilityUnsupportedError` when passed
  `base_url` rather than ignoring it.

## 2.19.0

- Organization identity for finops attribution now covers every provider to
  what its platform supports: `openai`/`openai-responses` resolve org id and
  name from the account API (`/v1/me`, regular key) with a response-header
  fallback; Bedrock-routed engines resolve the AWS account id via STS and
  the account alias as org_name when `iam:ListAccountAliases` permits;
  `google-gemini` attributes by the configured `GOOGLE_PROJECT_ID` (the
  Developer API exposes no caller identity). `voyage` and `titan` report
  none.
- New `client.get_org_info_capability()` returns
  `AIProviderOrgInfoCapability` (`supports_org_id`, `supports_org_name`,
  `requirement`) so consumers can introspect what the configured engine can
  resolve before calling. New sources: `account_api`, `configuration`.
- Org-identity caching (success cache; enrichment-only negative cache with
  on-demand retry) moved into the shared base, one implementation for all
  providers.

## 2.18.0

- Organization-level finops attribution, v1 on the `claude` engine: cost
  events carry `org_id` and `org_name`. With `ANTHROPIC_ADMIN_KEY` set (an
  Admin API key), both fields resolve from the Admin API; without it, the
  org id alone is captured from one free `count_tokens` response header.
  Resolution runs once per client, is cached, and fails open — cost events
  omit the fields when identity is unavailable. The call-context model gains
  `provider_org_id` / `provider_org_name`, and engines implement one
  resolver hook to supply identity (other providers report none yet).
- Public `client.get_org_info()` on every client returns
  `AIProviderOrgInfoBase` (`org_id`, `org_name`, `source`:
  `admin_api | response_header | none`; providers subclass it, v1
  `AIProviderOrgInfoAnthropic`). Unlike fail-open cost enrichment, the
  explicit call raises `AiProviderRequestError` with `status_code` when
  resolution fails, and retries after a failed background attempt.

## 2.17.0

- New `voyage` embeddings engine (extra: `voyage`, auth: `VOYAGE_API_KEY`)
  serving Voyage AI's models: `voyage-3` (default), `voyage-3-lite`,
  `voyage-3-large`, `voyage-code-3`, `voyage-finance-2`, `voyage-law-2` —
  with per-model dimensions, input-token limits, and registry pricing so
  cost events work like completions. Identical public surface to the other
  embeddings engines (same signatures and `{"embedding", "text",
  "dimensions"}` return shape); a consumer swaps providers by changing only
  the engine name. Batch calls chunk internally at Voyage's 128-text cap.
- Provider-neutral `input_type` retrieval hint ("query" | "document") added
  to `generate_embeddings` / `generate_embeddings_batch`; the `voyage`
  engine forwards it, other engines accept and ignore it.
- Async embeddings variants `agenerate_embeddings` /
  `agenerate_embeddings_batch`, gated by the new
  `AIEmbeddingsCapabilitiesBase.supports_async` flag (currently `voyage`).
- The `voyage` engine honors `retry_policy="none"` and wraps provider
  failures in `AiProviderRequestError` with `status_code`, matching the
  completions clients. Missing SDK raises the typed dependency error naming
  the `voyage` extra.

## 2.16.0

- Audio dependencies (`pydub`; `audioop-lts` on Python 3.13+) moved out of
  the base install into the `voice` extra. Text-only installs such as
  `ai-api-unified[anthropic]` no longer pull audio packages, and importing
  the library or constructing completions clients never triggers pydub's
  import (or its SyntaxWarning/ffmpeg RuntimeWarning noise). The `azure_tts`
  and `elevenlabs` extras include the audio dependencies; Google and OpenAI
  voice consumers install `[<provider>,voice]`. Voice features without the
  audio dependencies raise `AiProviderDependencyUnavailableError` naming the
  extra. Migration: add `voice` to your extras if you use Google or OpenAI
  voice/TTS/STT.

## 2.15.0

The 2.14.0 capability-gated surface lands on every engine whose underlying
API supports it; the remaining gaps stay unimplemented and raise the typed
capability error.

- `openai` (Chat Completions) and `openai-responses`: full support —
  `send_conversation` tool loops (tools, forced `tool_choice`, strict
  functions), `send_structured_output` via the `json_schema` response format
  (schema-guided mode), async variants on a lazy `AsyncOpenAI`, extended
  `send_prompt` parameters, `retry_policy` (SDK `max_retries=0`), and
  status-coded `AiProviderRequestError`.
- `google-gemini`: full support — function-declaration tools with forced
  calling, raw-JSON-schema structured output via `response_json_schema`,
  async variants on `client.aio` (single attempt; pair with caller backoff),
  extended `send_prompt` parameters (per-request `http_options` timeout),
  `retry_policy` gating the engine backoff loop, and typed request errors.
  Gemini tool-call ids are the function name (the API carries no call ids).
- Bedrock-routed engines: partial per underlying API support —
  `send_conversation` via Converse `toolConfig` on Nova and Claude families,
  `send_structured_output` via Converse `outputConfig` only on models AWS
  lists (Claude 4.5+), `max_response_tokens` mapping, `retry_policy`
  collapsing the engine schedule, and status-coded errors from `ClientError`.
  Unimplemented (no underlying support): async variants (boto3 has no
  official async client) and per-call timeouts.
- New engine-agnostic replay helper `extend_messages_with_turn(messages,
  turn)` appends a model turn in each engine's wire shape, so one tool loop
  runs unchanged across engines (implemented on claude too).
- README gains a feature-support-by-engine matrix.

## 2.14.0

Engine-agnostic completions features for workflow-service call shapes, fully
implemented on the native `claude` engine and capability-gated elsewhere.
Feature support is declared on `client.capabilities`
(`supports_tool_use`, `supports_structured_output`, `supports_async`);
unsupported calls raise `AiProviderCapabilityUnsupportedError`.

- `send_structured_output` (and `asend_structured_output`): single-shot
  structured extraction with `system_prompt`, multi-turn `messages`, a raw
  JSON Schema `response_schema` alternative to pydantic `response_model`,
  `provider_options`, `request_timeout_seconds`, and `max_response_tokens` up
  to the context limit (the `claude` engine streams and accumulates large
  budgets internally). Results carry parsed `data`, token `usage`, and a
  normalized `finish_reason` (`complete | length | tool_use | refusal`) so
  callers distinguish truncation from refusal in code.
- `send_prompt` gains optional `system_prompt`, `max_response_tokens`, and
  `request_timeout_seconds`; omitting them leaves behavior unchanged.
- Tool-use conversations: `AITool`, `AIToolCall`, `AITokenUsage`,
  `AITurnResult`, `send_conversation` / `asend_conversation` (one turn per
  call; the caller owns the loop and executes tools), forced `tool_choice`,
  strict tools, replayable `raw_content`, and `build_tool_result_message`.
- Async variants (`asend_prompt`, `asend_structured_output`,
  `asend_conversation`) on engines whose SDK has an async client, starting
  with `claude` (lazy `AsyncAnthropic`).
- Retry policy: `retry_policy="none"` (constructor), `COMPLETIONS_RETRY_POLICY`
  (environment), or `provider_options={"retry_policy": "none"}` (per call)
  disables Anthropic SDK retries. HTTP failures raise
  `AiProviderRequestError` carrying `status_code` for uniform 429/5xx/529
  classification.
- Observability: `set_observability_context` accepts arbitrary string `tags`
  emitted as `tag_<name>` fields on every event, including cost-topic events.
  Token usage is available on every new result object without parsing logs.

Earlier releases predate this changelog; see git tags and the README feature
sections for their contents.
