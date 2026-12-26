"""Send the requests: the two stored suites of `python -m common`, and run_benchmark() for app/main.py."""
import os
import time
from concurrent.futures import ThreadPoolExecutor

import openai
from tqdm import tqdm

from .data_loader import DataLoader, load_benchmark_data
from .evaluator import lenient_parse, score_group
from .openai_client import Client
from .schema import get_schema
from .schema_cases import CASES, VARIANTS
from .store import RESULTS, Store, path_for

DATASETS = tuple(DataLoader.DATASET_MAPPING)
SAMPLES = 30


def _load(dataset, samples, system_prompt=None):
    """(messages of each sample, ground truths)"""
    tasks, truths, _, system = load_benchmark_data(dataset, sample_size=samples, system_prompt=system_prompt)
    return [[{"role": "system", "content": system}, {"role": "user", "content": task}] for task in tasks], truths


def _run(model, suite, jobs, path):
    """jobs: (mode, case, variant, send), where send(client) returns a record."""
    store = Store(path, model, suite)
    todo = [j for j in jobs if j[:3] not in store.done]
    print(f"{model.name} {suite}: {len(jobs) - len(todo)}/{len(jobs)} already done", flush=True)
    if not todo:
        return
    api = openai.OpenAI(base_url=model.base_url, api_key=os.getenv(model.api_key_env) or "none", timeout=900, max_retries=0)
    client = Client(api, model.model)
    client.warm_up()
    group = None
    for n, (mode, case, variant, send) in enumerate(todo, 1):
        if (mode, case) != group and suite == "datasets":
            group = (mode, case)
            print(f"{time.strftime('%H:%M:%S')} {model.name} {mode} {case}", flush=True)
        store.add(mode, case, variant, send(client))
        if n % 10 == 0 or n == len(todo):
            print(f"{time.strftime('%H:%M:%S')} {model.name} {suite}: {n}/{len(todo)}", flush=True)


def run_schema(model, results=RESULTS):
    params, jobs = model.params["schema"], []
    for mode in model.suites["schema"]:
        for case, (schema, prompt) in CASES.items():
            rf = {"type": "json_schema", "json_schema": {"name": case, "strict": True, "schema": schema}}
            for variant, extra in VARIANTS.items():
                messages = [{"role": "user", "content": prompt + extra}]
                jobs.append((mode, case, variant, lambda c, a=(messages, rf, params, model.modes[mode]): c.create(*a)))
    _run(model, "schema", jobs, path_for(model, "schema", results))


def run_datasets(model, samples=SAMPLES, datasets=DATASETS, results=RESULTS):
    params, jobs = model.params["datasets"], []
    data = {d: _load(d, samples)[0] for d in datasets}
    for mode in model.suites["datasets"]:
        for d, samples_messages in data.items():
            for i, messages in enumerate(samples_messages):
                jobs.append((mode, d, i, lambda c, a=(messages, get_schema(d), params, model.modes[mode]): c.parse(*a)))
    _run(model, "datasets", jobs, path_for(model, "datasets", results, samples))


def run_benchmark(benchmark_name, schema, sample_size=None, use_local_api=False, system_prompt=None,
                  model=None, temperature=0.0, max_workers=5) -> dict:
    """One dataset, configured by environment variables and not stored. A failed request counts as a failed sample."""
    if use_local_api:
        api = openai.OpenAI(base_url=os.getenv("LOCAL_OPENAI_BASE_URL", "http://localhost:8000/v1"),
                            api_key=os.getenv("LOCAL_OPENAI_API_KEY") or "local-key")   # never empty: the SDK would send OPENAI_API_KEY
        model = model or os.getenv("LOCAL_OPENAI_MODEL")
    else:
        api = openai.OpenAI()   # reads OPENAI_API_KEY and OPENAI_BASE_URL
    model = model or "gpt-4"
    client = Client(api, model, attempts=1)   # the SDK retries
    print(f"Start {benchmark_name} benchmark")
    print("load dataset")
    samples, truths = _load(benchmark_name, sample_size, system_prompt)
    print(f"load {len(samples)} samples")

    def send(messages):
        try:
            return client.parse(messages, schema, {"temperature": temperature, "max_tokens": None})
        except Exception as e:
            return {"error": str(e)}

    with ThreadPoolExecutor(max_workers) as pool:   # map() keeps the order of the samples
        replies = list(tqdm(pool.map(send, samples), total=len(samples), desc="send task"))
    records = [{"variant": i, **r} for i, r in enumerate(replies)]

    g = score_group(records, benchmark_name, truths, schema, lenient_parse)
    judged = g["parsed"] - g["judge_errors"]
    accuracy = g["repo"] / judged if judged else 0.0   # over judged samples; "Repo accuracy" in the report is over all samples
    print(f"Overall accuracy: {accuracy:.2%}")
    return {
        "benchmark_name": benchmark_name, "model": model, "sample_size": len(samples), "success_number": judged,
        "overall_accuracy": accuracy, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "statistics": [{"field": k, "accuracy": sum(v) / len(v) if v else None} for k, v in g["fields"].items()]}
