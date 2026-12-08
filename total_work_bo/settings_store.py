"""The settings last saved in settings_gui.py, applied on top of config.py.

last_settings.json (repo root) holds only the fields that differ from
config.py's defaults, so a default changed in config.py still applies to every
field not set in the GUI. Every launcher builds its config with load_config().
"""

import dataclasses
import json
import re
import types
from pathlib import Path

from .config import BOConfig, DeviceConfig, ExperimentConfig, InstrumentConfig, PUNDWaveformConfig

SETTINGS_FILE = Path(__file__).resolve().parent.parent / "last_settings.json"
CONFIG_FILE = Path(__file__).resolve().parent / "config.py"

# (section attribute of ExperimentConfig, or "" for its own fields; dataclass)
SECTIONS = (("waveform", PUNDWaveformConfig), ("bo", BOConfig), ("", ExperimentConfig),
            ("device", DeviceConfig), ("instruments", InstrumentConfig))
# Measured, generated or derived per run: never stored.
EXCLUDED = {"instruments.current_zero_offset_a", "instruments.voltage_zero_offset_v", "bo.random_seed",
            "run_timestamp", "data_mother_path", "sweep_tag"}
CHOICES = {"waveform.scheme": ("pu", "cycle"), "waveform.arb_filter": ("STEP", "NORM", "OFF"),
           "waveform.rise_basis": ("points", "bernstein"), "bo.random_design": ("uniform", "spread"),
           "bo.constraint_transform": ("linear", "log_deficit")}


@dataclasses.dataclass(frozen=True)
class Setting:
    key: str  # dotted path, e.g. "waveform.gap2_s"
    kind: type  # bool, int, float or str
    optional: bool  # None allowed (empty entry)
    default: object  # config.py's value
    hint: str  # config.py's comment for the field


def _kind(annotation) -> tuple[type, bool]:
    if isinstance(annotation, types.UnionType):
        args = [a for a in annotation.__args__ if a is not type(None)]
        return args[0], len(args) < len(annotation.__args__)
    return annotation, False


def _hints() -> dict[str, str]:
    """Field comments in config.py: the inline one, else the comment lines just above."""
    prefix = {cls.__name__: section for section, cls in SECTIONS}
    hints, section, pending = {}, None, []
    for line in CONFIG_FILE.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if line.startswith("class "):
            section, pending = prefix.get(line[6:].split("(")[0].split(":")[0].strip()), []
            continue
        if stripped.startswith("#"):
            pending.append(stripped.lstrip("#").strip())
            continue
        match = re.match(r"\s{4}(\w+):[^=#]+=[^#]*(?:#\s*(.*))?$", line)
        if match and section is not None:
            key = f"{section}.{match.group(1)}" if section else match.group(1)
            hints[key] = match.group(2) or " ".join(pending)
        pending = []
    return hints


def settings() -> list[Setting]:
    """Every editable field, section by section, in config.py's order."""
    hints, defaults, out = _hints(), ExperimentConfig(), []
    for section, cls in SECTIONS:
        owner = getattr(defaults, section) if section else defaults
        for f in dataclasses.fields(cls):
            key = f"{section}.{f.name}" if section else f.name
            kind, optional = _kind(f.type)
            if key in EXCLUDED or kind not in (bool, int, float, str):
                continue
            out.append(Setting(key, kind, optional, getattr(owner, f.name), hints.get(key, "")))
    return out


def apply(cfg: ExperimentConfig, values: dict) -> ExperimentConfig:
    """cfg with the dotted-key values set (validated by the dataclasses)."""
    nested: dict[str, dict] = {}
    top = {}
    for key, value in values.items():
        if "." in key:
            section, name = key.split(".", 1)
            nested.setdefault(section, {})[name] = value
        else:
            top[key] = value
    changes = {section: dataclasses.replace(getattr(cfg, section), **fields) for section, fields in nested.items()}
    return dataclasses.replace(cfg, **changes, **top)


def load_saved() -> dict:
    """The saved overrides, only keys that are still editable fields."""
    if not SETTINGS_FILE.exists():
        return {}
    saved = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    known = {s.key for s in settings()}
    return {key: value for key, value in saved.items() if key in known}


def load_config(cfg: ExperimentConfig | None = None) -> ExperimentConfig:
    """config.py's defaults (or cfg) with the settings last saved in the GUI."""
    cfg = ExperimentConfig() if cfg is None else cfg
    saved = load_saved()
    if not saved:
        return cfg
    try:
        return apply(cfg, saved)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{SETTINGS_FILE.name} is not valid any more ({exc}); fix it in settings_gui.py") from exc


def save(values: dict) -> dict:
    """Store the values that differ from config.py's defaults; returns them."""
    defaults = {s.key: s.default for s in settings()}
    changed = {key: value for key, value in values.items() if key in defaults and value != defaults[key]}
    SETTINGS_FILE.write_text(json.dumps(changed, indent=2, sort_keys=True), encoding="utf-8")
    return changed
