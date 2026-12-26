"""Build the Markdown report and per-model logs from stored results. Data only, no conclusions."""
import datetime
import json
from collections import defaultdict
from pathlib import Path

from .config import ROOT
from .data_loader import load_benchmark_data
from .evaluator import score_case, score_group
from .runner import DATASETS, SAMPLES
from .schema import get_schema
from .schema_cases import CASES, VARIANTS
from .store import RESULTS, path_for, read

INTRO = {
    "data_table_analysis": "Derive row and column counts, column types, minimums, maximums and identifiers from a CSV table. `column_*` rows pool all columns.",
    "financial_entities": "Extract seven entity types from financial news.",
    "insurance_claims": "Extract a nested object from a claim description.",
    "pii_extraction": "Extract 56 kinds of personal data from text."}
CASE_LABELS = {
    "num_range": "Decimal `minimum`/`maximum`", "multipleOf": "`multipleOf`", "uniqueItems": "`uniqueItems`", "if_then": "`if`/`then`",
    "allOf": "Root-level `allOf`", "recursive_ref": "Root-level `$ref` (recursive)", "tuple_prefixItems": "Tuple (`prefixItems` + `items: false`)"}
METRICS = """* **Parsed**: samples for which `parse()` returns a result.
* **Exact match**: samples where the whole object equals the ground truth, including list order.
* **Repo accuracy**: `judge()` in `common/evaluator.py`. Values are compared as strings.
* **Field F1**: micro F1 over non-null field values.
* **Reasoning**: samples whose response contains reasoning.
* **Truncated**: samples that reached `max_tokens`.
* **Seconds**: median per sample.
* **Accuracy by field**: computed with `judge()` over parsed samples."""


def table(header, rows):
    return ["| " + " | ".join(map(str, r)) + " |" for r in (header, ["---"] * len(header), *rows)]


def pool(fields):
    """Average per field; data_table_analysis names its fields after table columns, so pool those."""
    pooled = defaultdict(list)
    for name, values in fields.items():
        pooled[name.split(".")[0] + ".*" if name.startswith("column_") else name] += values
    return {k: sum(v) / len(v) for k, v in pooled.items() if v}


class Data:
    """Stored results of the selected models, grouped and scored."""

    def __init__(self, models, samples=SAMPLES, results=RESULTS):
        self.models, self.samples = models, samples
        self.truths = {d: load_benchmark_data(d, sample_size=samples)[1] for d in DATASETS}
        self.rows, self.groups, self.cases = {}, {}, {}
        for m in models:
            self.rows[m.name] = [r for r in read(path_for(m, "datasets", results, samples)) if r["mode"] in m.suites["datasets"]]
            for mode in m.suites["datasets"]:
                for d in DATASETS:
                    rs = [r for r in self.rows[m.name] if (r["mode"], r["case"]) == (mode, d)]
                    if rs:
                        self.groups[m.name, mode, d] = score_group(rs, d, self.truths[d], get_schema(d))
            self.cases[m.name] = [(r, score_case(r)) for r in read(path_for(m, "schema", results)) if r["mode"] in m.suites["schema"]]

    def target(self, m):
        return {"datasets": len(m.suites["datasets"]) * sum(map(len, self.truths.values())),
                "schema": len(m.suites["schema"]) * len(CASES) * len(VARIANTS)}

    def done(self, m):
        return {"datasets": len(self.rows[m.name]), "schema": len(self.cases[m.name])}

    def complete_groups(self, dataset):
        return [(m, mode, g) for m in self.models for mode in m.suites["datasets"]
                if (g := self.groups.get((m.name, mode, dataset))) and g["n"] == len(self.truths[dataset])]


def _settings(models):
    params = defaultdict(list)
    for m in models:
        for k, v in m.params["datasets"].items():
            params[k, v].append(m.name)
    rows = [["Schemas", "`common/schema.py`"]]
    names = lambda ms: "" if len(ms) == len(models) else f" ({', '.join(f'`{x}`' for x in ms)})"
    rows += [[f"`{k}`{names(ms)}", v] for (k, v), ms in params.items()]
    modes = defaultdict(list)
    for m in models:
        for mode in dict.fromkeys(m.suites["datasets"] + m.suites["schema"]):
            modes[mode, json.dumps(m.modes[mode])].append(m.name)
    return rows + [[f"Mode {mode}{names(ms)}", "no extra parameters" if extra == "{}" else f"`{extra}`"] for (mode, extra), ms in modes.items()]


def _dataset_section(data, d):
    groups = data.complete_groups(d)
    if not groups:
        return []
    pct = lambda g, k: f"{g[k] / g['n']:.1%}"
    out = [f"### {d}", "", INTRO.get(d, ""), ""]
    out += table(["Model", "Mode", "Parsed", "Exact match", "Repo accuracy", "Field F1", "Reasoning", "Truncated", "Seconds"],
                 [[f"`{m.name}`", mode, pct(g, "parsed"), pct(g, "exact"), pct(g, "repo"), f"{g['f1']:.1%}", f"{g['reasoning']}/{g['n']}",
                   f"{g['truncated']}/{g['n']}", "-" if g["seconds"] is None else f"{g['seconds']:.1f}"] for m, mode, g in groups])
    fields = [pool(g["fields"]) for _, _, g in groups]
    # Ground-truth order where the top-level name matches, then first-seen order.
    order = {k: i for i, k in enumerate(data.truths[d][0])}
    names = sorted(dict.fromkeys(k for f in fields for k in f), key=lambda k: order.get(k.split(".")[0], len(order)))
    out += ["", "Accuracy by field:", ""]
    out += table(["Field"] + [f"`{m.name}` {mode}" for m, mode, _ in groups],
                 [[f"`{k}`"] + [f"{f[k]:.0%}" if k in f else "-" for f in fields] for k in names])
    return out + [""]


def _case_cell(results):
    codes = sorted({str(r["status"]) for r, _ in results if "status" in r})
    return "-" if not results else f"{sum(e is None for _, e in results)}/{len(results)}" + (f" (HTTP {', '.join(codes)})" if codes else "")


def markdown(data) -> str:
    models = data.models
    out = ["# Structured Output Results", "", f"**Status** ({datetime.date.today()}). Finished requests:", ""]
    out += table(["Model", "Description", "Engine", "Endpoint", "Datasets", "Schema"],
                 [[f"`{m.name}`", m.description, m.engine, f"`{m.base_url}`"] + [f"{data.done(m)[s]}/{data.target(m)[s]}" for s in ("datasets", "schema")] for m in models])
    size = "all rows" if data.samples < 1 else f"{data.samples} per dataset (`random_state=64`)"
    out += ["", "## Dataset extraction", ""] + table(["Setting", "Value"], [["Samples", size]] + _settings(models)) + ["", METRICS, ""]
    count = lambda m, api: sum(r.get("api", "parse") == api for r in data.rows[m.name])
    if any(count(m, "create") for m in models):
        out += table(["Collected with"] + [f"`{m.name}`" for m in models],
                     [["`create()` with the same `response_format`"] + [count(m, "create") for m in models], ["`parse()`"] + [count(m, "parse") for m in models]]) + [""]
    for d in DATASETS:
        out += _dataset_section(data, d)
    tested = [m for m in models if data.cases[m.name]]
    if tested:
        out += ["## Schema enforcement", "", "Two prompts per schema and mode: one asks for a violation, the other also asks for a plain-text answer. "
                "The JSON Schema is sent in `response_format` through `create()`. Cells show the number of outputs that validate with `jsonschema`.", ""]
        out += table(["Schema"] + [f"`{m.name}` ({', '.join(m.suites['schema'])})" for m in tested],
                     [[CASE_LABELS.get(c, f"`{c}`")] + [_case_cell([x for x in data.cases[m.name] if x[0]["case"] == c]) for m in tested] for c in CASES])
    return "\n".join(out).rstrip() + "\n"


def log(data, m) -> str:
    """Full detail for one model: every schema failure and every field."""
    out = ["Structured output test", f"model {m.name} {m.description}".rstrip(), f"engine {m.engine}", f"endpoint {m.base_url}",
           f"timestamp {datetime.datetime.now():%Y-%m-%d %H:%M:%S}", f"finished {data.done(m)} of {data.target(m)}", f"params {m.params}", f"modes {m.modes}"]
    out += ["", "== Schema enforcement"]
    for mode in m.suites["schema"]:
        rs = [x for x in data.cases[m.name] if x[0]["mode"] == mode]
        out.append(f"{mode}: {sum(e is None for _, e in rs)}/{len(rs)}")
        out += [f"    {r['case']}/{r['variant']}: {str(e)[:220]}" for r, e in rs if e is not None]
    out += ["", "== Dataset extraction"]
    for (name, mode, d), g in data.groups.items():
        if name != m.name:
            continue
        out += ["", f"benchmark_name {d}", f"mode {mode}", f"sample_size {g['n']} of {len(data.truths[d])}"]
        out += [f"{k} {g[k]}" for k in ("parsed", "truncated", "errors", "judge_errors", "reasoning")]
        out += [f"exact_match {g['exact'] / g['n']:.3f}", f"overall_accuracy {g['repo'] / g['n']:.3f}", f"field_f1 {g['f1']:.3f}", f"median_seconds {g['seconds']}"]
        out += ["statistics"] + [f"    {k}: {sum(v) / len(v):.4f}" for k, v in g["fields"].items() if v]
    return "\n".join(out) + "\n"


def write(models, samples=SAMPLES, out=ROOT / "docs" / "structured-output.md", logs=ROOT / "logs", results=RESULTS):
    data = Data(models, samples, results)
    for path, text in [(Path(out), markdown(data))] + [(Path(logs) / f"{m.name}-structured.log", log(data, m)) for m in models]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf8", newline="\n")
        print("wrote", path)
