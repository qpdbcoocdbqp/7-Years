# 7-Years
Benchmark for LLM collection. Playing with [7 Years](https://www.youtube.com/watch?v=LHCob76kigA)

* **About 7 Years**

> 7 Years·Lukas Graham
>
> Lukas Graham (Blue Album)

## Reference

* [cleanlab/structured-output-benchmark](https://github.com/cleanlab/structured-output-benchmark)
* [alexzhang13/rlm](https://github.com/alexzhang13/rlm)


## Subject

| Subject           | Dataset             |
| ----------------- | ------------------- |
| Structured Output | data_table_analysis |
| Structured Output | financial_entities  |
| Structured Output | insurance_claims    |
| Structured Output | pii_extraction      |

## Usage

Run from the repo root.

### Several models

Add the models to [common/models.toml](common/models.toml), then:

```sh
python -m common run --model gemma   # one model; without --model: all
python -m common report              # overwrites docs/structured-output.md, writes logs/
```

Details: [common/README.md](common/README.md). Results: [docs/structured-output.md](docs/structured-output.md).

### One model from environment variables

Copy `.env.example` to `.env`, fill it in, then:

```powershell
$env:PYTHONPATH = "."
python app/main.py
```

| Variable | Meaning |
| -------- | ------- |
| `LOCAL_OPENAI_BASE_URL`, `LOCAL_OPENAI_API_KEY`, `LOCAL_OPENAI_MODEL` | local endpoint; used when `LOCAL_OPENAI_BASE_URL` is set |
| `OPENAI_API_KEY`, `OPENAI_MODEL` | OpenAI API; used otherwise |
| `SAMPLE_SIZE` | samples per dataset (default 30, `-1` for all) |
| `MAX_WORKERS` | parallel requests (required) |
| `TEMPERATURE` | sampling temperature (required) |

---

## Feature

* [Recursive Language Models (RLMs)](docs/rlm.md)

## Conclusion

* `chat.completions.parse` not working for Hermes-Agent
