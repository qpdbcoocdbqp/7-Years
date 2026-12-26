"""Load models.toml."""
import tomllib
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_CONFIG = HERE / "models.toml"
SUITES = ("schema", "datasets")


@dataclass(frozen=True)
class Model:
    name: str
    model: str
    base_url: str
    api_key_env: str
    params: dict           # suite name -> request parameters
    modes: dict            # mode name -> extra request-body fields
    suites: dict           # suite name -> mode names it uses
    description: str = ""
    engine: str = ""


def load_models(path=DEFAULT_CONFIG, names=None) -> list[Model]:
    cfg = tomllib.loads(Path(path).read_text(encoding="utf8"))
    models = []
    for m in cfg["models"]:
        modes = m.get("modes") or {"default": {}}
        suites = {s: m.get(s, list(modes)) for s in SUITES}
        unknown = {x for v in suites.values() for x in v} - set(modes)
        if unknown:
            raise SystemExit(f"{m['name']}: undefined modes {sorted(unknown)}")
        params = {**cfg.get("params", {}), **m.get("params", {})}
        models.append(Model(
            name=m["name"], model=m.get("model", m["name"]), base_url=m.get("base_url", cfg.get("base_url")),
            api_key_env=m.get("api_key_env", cfg.get("api_key_env", "LOCAL_OPENAI_API_KEY")),
            params={"datasets": params, "schema": {**params, **cfg.get("schema_params", {}), **m.get("schema_params", {})}}, modes=modes, suites=suites,
            description=m.get("description", ""), engine=m.get("engine", "")))
    if len({m.name for m in models}) != len(models):
        raise SystemExit("models.toml: model names must be unique")
    if names:
        missing = set(names) - {m.name for m in models}
        if missing:
            raise SystemExit(f"not in {path}: {', '.join(sorted(missing))}")
        models = [m for m in models if m.name in names]
    return models
