r"""pipeline_config.py - the one place every pipeline script gets its settings from.

Your choices are saved in pipeline_settings.json next to this file. The easiest way to
change them is the settings menu in run_pipeline.py (press "s" at the first question),
which has a folder picker. You can also edit the JSON in Notepad. Anything missing from
the JSON uses the defaults below.

Check everything lines up:
    C:\whisper-env\Scripts\python.exe pipeline_config.py
"""
import json, os
from pathlib import Path, PureWindowsPath

SETTINGS_FILE = Path(__file__).resolve().parent / "pipeline_settings.json"

# ---------------- DEFAULTS (used until you save your own) ----------------
DEFAULTS = {
    "folders": {
        "footage": "G:/",           # the footage the transcribe step scans
        "output": "G:/",            # where every step writes its results
    },
    "ollama": {
        "url": "http://localhost:11434",
        "model": "qwen3.5:4b",      # exact name from `ollama list`; blank = use the only installed model
        "pause_between_shows_s": 60,   # rest the GPU this long after each show
        "pause_between_parts_s": 5,    # and this long after each 10-minute part of a show
        "num_ctx": 8192,               # model memory per call; 4096 is lighter but sees less at once
    },
    "context": {                    # step 4, show cards: which shows get one
        "top_n_shows": 25,          # best N eligible shows by show_score; 0 = every eligible show
        "only": [],                 # e.g. ["2025-02-04"]: just shows whose name contains this
        "min_show_min": 20,         # ignore anything shorter than this many minutes
        "redo": False,              # true = redo shows that already have a card
    },
}
# -------------------------------------------------------------------------


def load_settings():
    """Defaults, with whatever is in pipeline_settings.json on top."""
    s = json.loads(json.dumps(DEFAULTS))
    if SETTINGS_FILE.exists():
        try:
            saved = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
        except ValueError as e:
            raise SystemExit(f"{SETTINGS_FILE} has a typo ({e}). Fix it in Notepad, or delete "
                             "the file to go back to the defaults.")
        for section, values in saved.items():
            if isinstance(values, dict) and isinstance(s.get(section), dict):
                s[section].update(values)
            else:
                s[section] = values
    return s


def save_settings(s):
    tmp = SETTINGS_FILE.with_name(SETTINGS_FILE.name + ".tmp")
    tmp.write_text(json.dumps(s, indent=2), encoding="utf-8")
    tmp.replace(SETTINGS_FILE)


SETTINGS = load_settings()
BASE = Path(SETTINGS["folders"]["output"])
SOURCE_ROOT = Path(SETTINGS["folders"]["footage"])
OLLAMA_URL = SETTINGS["ollama"]["url"]
OLLAMA_MODEL = SETTINGS["ollama"]["model"]
OLLAMA_SETTINGS = SETTINGS["ollama"]
CONTEXT_SETTINGS = SETTINGS["context"]

TRANSCRIPTS = BASE / "Transcripts"                  # step 1: plain transcripts, one per recording
ANALYSED = BASE / "Transcripts_Analysed"            # step 2: transcripts + reactions/bands, one per recording
COLLATED = BASE / "Transcripts_Collated"            # step 3: one file per show
COLLATED_PLAIN = COLLATED / "Transcripts"
COLLATED_PEAKS = COLLATED / "PeakAnalysis"
CONTEXT = COLLATED / "ContextualSummary"            # step 4: Ollama show cards
LOG = BASE / "pipeline_log.csv"                     # every run of every step is logged here

# top-level folder names the transcribe step must not treat as footage
SKIP_NAMES = {"system volume information", "$recycle.bin",
              TRANSCRIPTS.name.lower(), ANALYSED.name.lower(), COLLATED.name.lower()}


def find_source(src):
    """Footage path written in a transcript's '# source:' line. If the drive letter has
    changed since (e.g. G: is now F:), look for the same path on SOURCE_ROOT's drive."""
    p = Path(src)
    if p.exists():
        return p
    rest = PureWindowsPath(src).parts[1:]
    for root in dict.fromkeys((SOURCE_ROOT.anchor, BASE.anchor)):
        if root and rest:
            q = Path(root, *rest)
            if q.exists():
                return q
    return p


OBS_PREFER = (".mp4", ".mov")      # OBS records .mkv then remuxes to .mp4 beside it: keep the .mp4


def obs_twin_key(src):
    """(folder, name) of a video path, lower-cased, for spotting .mkv/.mp4 twins."""
    p = PureWindowsPath(str(src))
    return str(p.parent).lower(), p.stem.lower()


def drop_obs_twins(srcs):
    """From a list of source paths, the .mkv ones that have a same-name .mp4 (or .mov)
    in the same folder also in the list. Those are OBS leftovers of the same recording."""
    kept = {obs_twin_key(s) for s in srcs if PureWindowsPath(str(s)).suffix.lower() in OBS_PREFER}
    return {s for s in srcs
            if PureWindowsPath(str(s)).suffix.lower() == ".mkv" and obs_twin_key(s) in kept}


def drive_label(path):
    """Volume label of the drive `path` is on ("" if unknown or not Windows)."""
    if os.name != "nt":
        return ""
    import ctypes
    buf = ctypes.create_unicode_buffer(261)
    root = Path(path).anchor
    ok = ctypes.windll.kernel32.GetVolumeInformationW(root, buf, len(buf), None, None, None, None, 0)
    return buf.value if ok else ""


def ollama_model():
    """The configured model, or the only installed one if left blank."""
    import json, urllib.request
    with urllib.request.urlopen(OLLAMA_URL + "/api/tags", timeout=10) as r:
        names = [m["name"] for m in json.loads(r.read()).get("models", [])]
    if OLLAMA_MODEL:
        if OLLAMA_MODEL not in names:
            raise SystemExit(f"Model '{OLLAMA_MODEL}' not installed. Installed: {names}")
        return OLLAMA_MODEL
    if len(names) == 1:
        return names[0]
    raise SystemExit(f"Several models installed, set ollama > model in {SETTINGS_FILE.name}. "
                     f"Installed: {names}")


def check():
    import re, json, shutil, urllib.request
    here = Path(__file__).resolve().parent
    print(f"SETTINGS  {SETTINGS_FILE}{'' if SETTINGS_FILE.exists() else '  (not saved yet, using defaults)'}")
    print("\nFOLDERS YOU CHOSE")
    for label, p in (("output", BASE), ("footage", SOURCE_ROOT)):
        if p.exists():
            u = shutil.disk_usage(p)
            print(f"  ok       {label:22} {p}  label '{drive_label(p)}', "
                  f"{u.total / 1e12:.2f} TB, {u.free / 1e9:.0f} GB free")
        else:
            print(f"  MISSING  {label:22} {p}")
    print("\nSTEP FOLDERS")
    rows = [("1 transcripts", TRANSCRIPTS), ("2 analysed", ANALYSED),
            ("3 collated plain", COLLATED_PLAIN), ("3 collated peaks", COLLATED_PEAKS),
            ("4 context", CONTEXT)]
    for label, p in rows:
        if not p.exists():
            print(f"  not yet  {label:22} {p}")
        else:
            print(f"  ok       {label:22} {p}  ({sum(1 for _ in p.rglob('*.txt'))} .txt files)")
    print(f"\nSCRIPTS in {here}")
    hard = re.compile(r'Path\(\s*r?["\'][A-Za-z]:')
    for py in sorted(here.glob("*.py")):
        if py.name == Path(__file__).name:
            continue
        lines = py.read_text(encoding="utf-8", errors="replace").splitlines()
        uses = any("pipeline_config" in ln for ln in lines)
        bad = [i for i, ln in enumerate(lines, 1) if hard.search(ln)]
        msg = "uses config" if uses else "NOT using config"
        if bad:
            msg += f"; hard-coded drive paths on line(s) {', '.join(map(str, bad))}"
        print(f"  {py.name:36} {msg}")
    print("\nOLLAMA")
    try:
        with urllib.request.urlopen(OLLAMA_URL + "/api/tags", timeout=5) as r:
            names = [m["name"] for m in json.loads(r.read()).get("models", [])]
        print("  running. installed models:", ", ".join(names) or "none")
        if OLLAMA_MODEL and OLLAMA_MODEL not in names:
            print(f"  WARNING: OLLAMA_MODEL '{OLLAMA_MODEL}' is not in that list")
    except Exception as e:
        print("  not reachable:", e)


if __name__ == "__main__":
    check()
