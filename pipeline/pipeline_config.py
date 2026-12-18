r"""pipeline_config.py - the one place every pipeline script gets its folders from.
Keep it in the same folder as the scripts. Run it directly to check everything lines up:
    C:\whisper-env\Scripts\python.exe pipeline_config.py

Drive letters move around (F-EXT sometimes mounts as G:), so the drives are found by
their volume LABEL first. The letter after the label is only used if no drive with
that label is plugged in.
"""
import os
from pathlib import Path, PureWindowsPath


def on_drive(label, fallback):
    """Root of the drive called `label` (e.g. "F-EXT"), or `fallback` if none is found."""
    if label and os.name == "nt":
        import ctypes, string
        k32 = ctypes.windll.kernel32
        k32.SetErrorMode(1)                 # no "insert a disk" pop-ups for empty card readers
        mask = k32.GetLogicalDrives()
        buf = ctypes.create_unicode_buffer(261)
        for i, letter in enumerate(string.ascii_uppercase):
            if not mask & (1 << i):
                continue
            root = f"{letter}:\\"
            if k32.GetVolumeInformationW(
                    root, buf, len(buf), None, None, None, None, 0) and buf.value == label:
                return Path(root)
    return Path(fallback)


# ---------------- EDIT THESE ----------------
BASE = on_drive("F-EXT", "G:/")         # drive/folder that holds ALL pipeline output
SOURCE_ROOT = on_drive("F-EXT", "G:/")  # footage the transcribe step scans
OLLAMA_URL = "http://localhost:11434"
OLLAMA_MODEL = "qwen3.5:4b"             # exact name from `ollama list`; blank = use the only installed model
# --------------------------------------------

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
    raise SystemExit(f"Set OLLAMA_MODEL in pipeline_config.py. Installed: {names}")


def check():
    import re, json, shutil, urllib.request
    here = Path(__file__).resolve().parent
    print("DRIVES")
    for label, p in (("output (BASE)", BASE), ("footage (SOURCE_ROOT)", SOURCE_ROOT)):
        if p.exists():
            u = shutil.disk_usage(p)
            print(f"  ok       {label:22} {p}  label '{drive_label(p)}', "
                  f"{u.total / 1e12:.2f} TB, {u.free / 1e9:.0f} GB free")
        else:
            print(f"  MISSING  {label:22} {p}")
    print("\nFOLDERS")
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
