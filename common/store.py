"""Results as JSON lines, one file per model and suite. Finished requests are skipped on the next run."""
import json
from pathlib import Path

from .config import ROOT

RESULTS = ROOT / "results"


def path_for(model, suite, results=RESULTS, samples=None) -> Path:
    """The sample size is in the name because it changes which rows the dataset sample contains."""
    name = suite if samples is None else f"{suite}-{'all' if samples < 1 else f'n{samples}'}"
    return Path(results) / model.name / f"{name}.jsonl"


def read(path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf8")] if Path(path).exists() else []


class Store:
    def __init__(self, path, model, suite):
        self.path, self.model, self.suite = Path(path), model, suite
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.done = set()
        for r in read(self.path):
            if r["mode"] in model.modes and r["request"] != self.request(r["mode"]):
                raise SystemExit(f"{self.path}: mode {r['mode']!r} was run with other parameters ({r['request']}). "
                                 "Use a new mode name or move the file away.")
            self.done.add((r["mode"], r["case"], r["variant"]))

    def request(self, mode):
        return {"model": self.model.model, "params": self.model.params[self.suite], "extra": self.model.modes[mode]}

    def add(self, mode, case, variant, record):
        row = {"mode": mode, "case": case, "variant": variant, "request": self.request(mode), **record}
        with open(self.path, "a", encoding="utf8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.done.add((mode, case, variant))
