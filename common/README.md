# Structured output tests

Tests any OpenAI-compatible endpoint. Two suites:

* `schema`: 29 JSON Schemas with prompts that ask for violations, sent in `response_format` through `create()`.
* `datasets`: the four datasets of this repo through `chat.completions.parse()`, scored against the ground truth.

## Test another model

1. Add it to `common/models.toml`:

    ```toml
    [[models]]
    name = "my-model"                        # label in results and reports
    model = "org/my-model"                   # id sent to the server (default: name)
    base_url = "http://localhost:8000/v1"    # default: base_url at the top of the file
    [models.modes]                           # optional; without it there is one mode that sends nothing extra
    off = { chat_template_kwargs = { enable_thinking = false } }
    on = {}
    ```

    Modes are extra request-body fields. Thinking parameters differ between servers, so check the `Reasoning` column of the report to see what a mode did.
    The API key is read from the environment variable named by `api_key_env`.

2. Run it from the repo root:

    ```sh
    python -m common run --model my-model --samples 2 --dataset pii_extraction   # quick check
    python -m common run --model my-model
    python -m common report
    ```

`report` covers every model in the config by default. It overwrites `docs/structured-output.md` and writes `logs/<name>-structured.log`; use `--out`, `--logs` and `--model` to change that.

## Results

Raw responses are stored in `results/<name>/` in the repo root (`*.jsonl`, ignored by git).

* A run continues where the last one stopped. Move the file away to start over.
* Each sample size has its own file, and `report --samples` must match the size used in `run`.
* A mode whose parameters changed is refused, so one file never mixes settings. Use a new mode name.
* A schema the server rejects counts as a result. Any other error, such as a wrong key or a server that is down, stops the run.
* The report shows a dataset only once all of its samples are finished.

## Files

| File | Purpose |
| ---- | ------- |
| `models.toml`, `config.py` | models, endpoints and modes |
| `openai_client.py` | requests and retries |
| `data_loader.py`, `schema.py` | datasets, prompts and schemas of the `datasets` suite |
| `schema_cases.py` | schemas and prompts of the `schema` suite |
| `runner.py` | what each suite sends; `run_benchmark()` for `app/main.py` |
| `store.py` | result files and resuming |
| `evaluator.py`, `report.py` | metrics, report and logs |

`app/main.py` runs the four datasets once with the settings from the environment variables (see the [main README](../README.md)) and stores nothing. Its `overall_accuracy` covers only the samples that could be scored; `Repo accuracy` in the report covers all samples.
