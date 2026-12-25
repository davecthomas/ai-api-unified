# Repository guidelines

- TEST SELECTION POLICY: during development run only impacted tests via
  `poetry run python scripts/run_impacted_tests.py` (areas map in
  `tests/area_map.py`; new test files must be added there). Run the FULL
  mocked regression suite (`poetry run pytest -q -m "not nonmock"`) before
  committing load-bearing changes and always before a release — `publish.sh`
  enforces the release gate.
- Keep code formatted with `black` using the default settings.
- Use US English for all documentation and comments.
- When adding examples or new modules, place them under `src/ai_api_unified/`.
- Tests should live in the `tests/` directory and avoid network calls by mocking where possible.
- All code should include type hints for every variable, parameter, and return value.

## Model catalog updates

Do all of this in any PR that adds, deprecates, or retires a model, and before
any version bump that changes `engine_models.py` or the pricing registry.
`get_model_catalog()` publishes this data, so a model missing a step ships
incomplete.

1. Put the model id in `src/ai_api_unified/engine_models.py`, and its price,
   status, end date, and replacement in
   `src/ai_api_unified/pricing/pricing_registry.py`.
2. Collect the provider's description of the model. Open the provider's page
   for it (the `_URL_*` constants at the top of
   `src/ai_api_unified/model_descriptions.py` name each provider's pages) and
   copy one or two sentences that say what the model is for or how good it is.
   Copy the words exactly, without Markdown. Do not reword, and do not write a
   description yourself. Add the quote to that provider's table in
   `model_descriptions.py`.
3. If the provider publishes nothing usable (only the model's name, or only
   that it is retired), add the model to
   `FROZENSET_MODELS_WITHOUT_PUBLISHED_DESCRIPTION` instead. The catalog then
   describes it by its capability.
4. For a new capability, add its sentence to `_DICT_CAPABILITY_PURPOSES` in
   `src/ai_api_unified/model_catalog.py`.
5. Run `poetry run python scripts/check_model_descriptions.py`. It reads every
   provider page again. Replace each quote it reports as gone with the page's
   current words, and look up each model it lists as having no quote. When it
   passes, set `DATE_DESCRIPTIONS_CHECKED` in `model_descriptions.py` to today.
6. Run `poetry run pytest tests/test_model_catalog.py -q`. It fails when a
   model has neither a quote nor an entry in the frozenset.
7. Update the supported-models lists in `README.md` and add the change to
   `CHANGELOG.md`.
