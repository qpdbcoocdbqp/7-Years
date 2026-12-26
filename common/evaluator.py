"""Compare responses with the ground truth or the JSON Schema."""
import json
import re
import statistics
from collections import defaultdict
from functools import partial
from typing import Any

import jsonschema
import pyarrow as pa
import pyarrow.compute as pc

from .data_loader import FLAT_TRANSFORMS
from .schema_cases import CASES


def judge_function(true_one: pa.Table, fits: pa.Table) -> pa.Table:
    mapper = fits.join(true_one, keys=["key"], join_type="full outer", right_suffix="_true")
    mapper = mapper.append_column(
        "is_correct", pc.equal(mapper.column("val"), mapper.column("val_true"))
        )
    mapper_id = mapper.group_by(["idx"]).aggregate([
        ("is_correct", "sum")
        ]).sort_by([("is_correct_sum", "descending")]).column("idx")[0]    
    result = mapper.filter(pc.equal(pc.field("idx"), mapper_id)).select(["key", "is_correct"])
    del mapper, mapper_id
    return result

def judge(true_dict: dict, fit_dict: dict, flat_transform: Any=None) -> pa.Table:
    if flat_transform is not None:
        fits = flat_transform([fit_dict]).to_pylist()
        true_list = flat_transform([true_dict]).to_pylist()
    else:
        fits = [fit_dict]
        true_list = [true_dict]

    fits = pa.concat_tables([
        pa.Table.from_arrays(
            [
                [i] * len(item),
                list(item.keys()),
                list(map(str, item.values()))
            ],
            names=["idx", "key", "val"]
        )
        for i, item in enumerate(fits)]
        )
    true_list = [
        pa.Table.from_arrays(
            [
                list(item.keys()),
                list(map(str, item.values()))
            ],
            names=["key", "val"]
        )
        for item in true_list
        ]
    fit_judge_function = partial(judge_function, fits=fits)
    judge_df = pa.concat_tables(list(map(fit_judge_function, true_list)))
    del fits, true_list, fit_judge_function
    return judge_df


def schema_error(record, schema):
    """None if the response is JSON that validates against the schema, else the reason."""
    if "error" in record:
        return record["error"]
    try:
        value = json.loads(record["content"] or "")
    except ValueError as e:
        return f"not JSON: {e}"
    validator = jsonschema.Draft202012Validator(schema, format_checker=jsonschema.FormatChecker())
    e = next(validator.iter_errors(value), None)
    return e and f"{'/'.join(map(str, e.path))}: {e.message}"


def score_case(record):
    return schema_error(record, CASES[record["case"]][0])


def strict_parse(record, schema):
    """The JSON value if parse() accepts the response, else None."""
    if "error" in record or record["finish"] == "length":
        return None
    try:
        value = json.loads(record["content"] or "")
        if not isinstance(schema, dict):
            schema.model_validate_json(record["content"])
    except ValueError:   # includes pydantic.ValidationError
        return None
    return value


def lenient_parse(record, schema):
    """The value run_benchmark() scores: the parse() result with missing optional fields set to None or,
    for a dict schema, JSON that may be surrounded by other text. None if there is no such value."""
    if "error" in record or record["parse_error"]:
        return None
    content = record["content"] or ""
    if content and not isinstance(schema, dict):
        return schema.model_validate_json(content).model_dump()
    try:
        return json.loads(content)
    except ValueError:
        fenced = re.search(r"```json\s*(.*?)\s*```", content, re.DOTALL)
    try:
        return json.loads(fenced[1] if fenced else content[content.find("{"):content.rfind("}") + 1])
    except ValueError as e:
        print(f"Error processing response: {e}\nRaw content: {content}")


def leaves(value, path=()):
    """(path, value) for every non-null leaf. Lists of plain values ignore order."""
    if isinstance(value, dict):
        for k, v in value.items():
            yield from leaves(v, path + (k,))
    elif isinstance(value, list):
        for i, v in enumerate(value):
            yield from leaves(v, path + (i if isinstance(v, (dict, list)) else "*",))
    elif value is not None:
        yield path, value


def score_group(records, dataset, truths, schema, parse=strict_parse) -> dict:
    """Metrics for one model, mode and dataset. parse(record, schema) returns None for a failed sample."""
    tp = n_pred = n_true = 0
    parsed = exact = repo = judge_errors = 0
    fields = defaultdict(list)
    for r in records:
        truth, value = truths[r["variant"]], parse(r, schema)
        want = set(leaves(truth))
        n_true += len(want)
        if value is None:
            continue
        parsed += 1
        exact += value == truth
        got = set(leaves(value))
        tp, n_pred = tp + len(got & want), n_pred + len(got)
        try:
            rows = judge(truth, value, FLAT_TRANSFORMS[dataset]).to_pylist()
        except Exception:   # judge() cannot flatten some valid outputs, such as empty lists
            judge_errors += 1
            continue
        repo += all(x["is_correct"] for x in rows)
        for x in rows:
            fields[x["key"]] += [] if x["is_correct"] is None else [x["is_correct"]]
    ok = [r for r in records if "error" not in r]
    return {
        "n": len(records), "parsed": parsed, "exact": exact, "repo": repo, "judge_errors": judge_errors,
        "f1": 2 * tp / ((n_pred + n_true) or 1),
        "reasoning": sum(r["reasoning"] > 0 for r in ok), "truncated": sum(r["finish"] == "length" for r in ok),
        "errors": len(records) - len(ok), "seconds": statistics.median(r["sec"] for r in ok) if ok else None,
        "fields": dict(fields)}
