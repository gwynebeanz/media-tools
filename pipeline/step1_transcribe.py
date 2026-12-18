r"""Step 1: transcribe footage with faster-whisper.
Writes one plain transcript per recording to TRANSCRIPTS\<top folder>\.
Run on its own, or through run_pipeline.py.
"""
import os, re
from pathlib import Path
from pipeline_config import SOURCE_ROOT, TRANSCRIPTS, SKIP_NAMES, OBS_PREFER

# ---------------- SETTINGS ----------------
MODEL = "large-v3"               # "small" if running on CPU
DEVICE = "cuda"                  # or "cpu"
LANG = None                      # "en" or "es" if the shows are one language
BATCH_SIZE = 8                   # drop to 4 if you get out-of-memory errors

RAW_NAME = "raw"
ZOOM_RE = re.compile(r"^(zoom\d+)_(lr|tr1)$", re.I)   # ZOOM0001_LR or ZOOM0001_Tr1
VIDEO = {".mp4", ".mov", ".mkv"}
MEDIA = {".mp4", ".mov", ".mkv", ".mp3", ".wav"}
FALLBACK_ALL_VIDEOS = False      # False = only the largest video when falling back
# ------------------------------------------

_batched = None


def load_model():
    """Load Whisper once, the first time it is needed."""
    global _batched
    if _batched is None:
        import site, glob
        # Make the NVIDIA GPU libraries (cuBLAS/cuDNN) findable
        for sp in site.getsitepackages():
            for d in glob.glob(os.path.join(sp, "nvidia", "*", "bin")):
                os.add_dll_directory(d)
                os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]
        from faster_whisper import WhisperModel, BatchedInferencePipeline
        model = WhisperModel(MODEL, device=DEVICE,
                             compute_type="float16" if DEVICE == "cuda" else "int8")
        _batched = BatchedInferencePipeline(model=model)
    return _batched


def skipped(name):
    return name.lower() in SKIP_NAMES or name.startswith("$")


def files_under(folder, exts, skip_dirs=()):
    """All files with the given extensions under folder, any depth."""
    for root, dirs, files in os.walk(folder, onerror=lambda e: None):
        dirs[:] = sorted(d for d in dirs
                         if not skipped(d) and Path(root, d) not in skip_dirs)
        for name in sorted(files):
            if Path(name).suffix.lower() in exts:
                yield Path(root) / name


def find_projects(top):
    """A project is any folder that directly contains a folder named 'raw'."""
    found = []
    for root, dirs, _ in os.walk(top, onerror=lambda e: None):
        dirs[:] = sorted(d for d in dirs if not skipped(d))
        if any(d.lower() == RAW_NAME for d in dirs):
            found.append(Path(root))
            dirs[:] = [d for d in dirs if d.lower() != RAW_NAME]
    return found


def no_obs_twins(files):
    """Skip an .mkv when a same-name .mp4/.mov sits beside it (OBS remux leftover)."""
    return [f for f in files
            if not (f.suffix.lower() == ".mkv"
                    and any(f.with_suffix(x).exists() or f.with_suffix(x.upper()).exists()
                            for x in OBS_PREFER))]


def largest(files):
    files = no_obs_twins(files)
    if FALLBACK_ALL_VIDEOS or len(files) <= 1:
        return files
    return [max(files, key=lambda f: f.stat().st_size)]


def build_jobs(top):
    """Returns a list of (media_file, output_stem)."""
    jobs = []
    projects = find_projects(top)
    proj_set = set(projects)

    for p in projects:
        raw_dirs = [d for d in p.iterdir()
                    if d.is_dir() and d.name.lower() == RAW_NAME]

        # 1) group Zoom WAVs by recording (same folder + same ZOOMxxxx number)
        groups = {}
        for rd in raw_dirs:
            for f in files_under(rd, {".wav"}):
                m = ZOOM_RE.match(f.stem)
                if m:
                    key = (f.parent, m.group(1).lower())
                    groups.setdefault(key, {})[m.group(2).lower()] = (rd, f)

        # 2) per recording: LR if present, otherwise Tr1
        audio_jobs = []
        for g in groups.values():
            rd, f = g.get("lr") or g.get("tr1")
            sub = f.relative_to(rd).parent.parts
            audio_jobs.append((f, "_".join([p.name, *sub, f.stem])))

        if audio_jobs:
            jobs += sorted(audio_jobs, key=lambda j: str(j[0]))
            continue

        # 3) no usable audio: video in raw first, then any video in the project
        vids = [f for rd in raw_dirs for f in files_under(rd, VIDEO)]
        if not vids:
            vids = list(files_under(p, VIDEO, skip_dirs=set(raw_dirs)))
        for f in largest(vids):
            jobs.append((f, f"{p.name}_{f.stem}"))

    # media not inside any project folder
    if top not in proj_set:
        for f in no_obs_twins(files_under(top, MEDIA, skip_dirs=proj_set)):
            jobs.append((f, f"{top.name}_{f.stem}"))
    return jobs


def pick_out(out_dir, stem, header):
    """Return (path, already_done). Handles name clashes safely."""
    n = 1
    while True:
        p = out_dir / (stem + ("" if n == 1 else f"_{n}") + ".txt")
        if not p.exists():
            return p, False
        with open(p, encoding="utf-8") as fh:
            if fh.readline().strip() == header:
                return p, True
        n += 1


def transcribe_file(f, out_path, header):
    from tqdm import tqdm
    tmp = out_path.with_suffix(".tmp")
    segs, info = load_model().transcribe(str(f), language=LANG,
                                         batch_size=BATCH_SIZE, beam_size=1)
    total = max(1, round(info.duration))
    last = 0
    with open(tmp, "w", encoding="utf-8") as fh, \
         tqdm(total=total, unit="s", leave=False,
              bar_format="  {percentage:3.0f}%|{bar:30}| {n_fmt}/{total_fmt}s [{elapsed}<{remaining}]") as bar:
        fh.write(header + "\n")
        for s in segs:
            m, sec = divmod(int(s.start), 60)
            fh.write(f"[{m:02d}:{sec:02d}] {s.text.strip()}\n")
            end = min(int(s.end), total)
            bar.update(max(0, end - last))
            last = max(last, end)
    tmp.replace(out_path)        # only appears as .txt once fully finished


def top_folders():
    return sorted(p for p in SOURCE_ROOT.iterdir() if p.is_dir() and not skipped(p.name))


def plan():
    """Preview only, nothing is written. Returns [(top_folder, [(file, out_path), ...]), ...]
    listing just the recordings that still need a transcript."""
    out = []
    for top in top_folders():
        out_dir = TRANSCRIPTS / top.name
        todo = []
        for f, stem in build_jobs(top):
            path, done = pick_out(out_dir, stem, f"# source: {f}")
            if not done:
                todo.append((f, path))
        out.append((top, todo))
    return out


def preview():
    """One-paragraph summary for the runner. Returns (text, number_of_files_to_do)."""
    if not SOURCE_ROOT.exists():
        return f"Footage drive {SOURCE_ROOT} is not connected.", 0
    p = plan()
    n = sum(len(t) for _, t in p)
    lines = [f"Footage: {SOURCE_ROOT}  ->  {TRANSCRIPTS}",
             f"{n} recordings still need a transcript, in {sum(1 for _, t in p if t)} of {len(p)} folders:"]
    lines += [f"   {top.name}: {len(t)}" for top, t in p if t]
    return "\n".join(lines), n


def run(ask_between_folders=True):
    """Transcribe everything not done yet. Returns dict(done, failed, stopped)."""
    TRANSCRIPTS.mkdir(parents=True, exist_ok=True)
    tops = top_folders()
    done = failed = 0
    stopped = False
    for i, top in enumerate(tops, 1):
        jobs = build_jobs(top)
        print(f"\n=== [{i}/{len(tops)}] {top.name}: {len(jobs)} files ===")
        out_dir = TRANSCRIPTS / top.name
        if jobs:
            out_dir.mkdir(parents=True, exist_ok=True)
        new_here = 0
        for k, (f, stem) in enumerate(jobs, 1):
            header = f"# source: {f}"
            out_path, already = pick_out(out_dir, stem, header)
            if already:
                continue
            new_here += 1
            try:
                transcribe_file(f, out_path, header)
                done += 1
                print(f"done [{k}/{len(jobs)}]", out_path.name, " " * 10)
            except Exception as e:
                if any(w in str(e).lower() for w in ("cublas", "cudnn", "cuda")):
                    raise            # GPU setup problem: stop instead of failing every file
                failed += 1
                print("FAILED", f, "-", e)
        if ask_between_folders and new_here and i < len(tops):
            ans = input(f"Finished '{top.name}'. Continue to the next folder? [Enter = yes, n = stop] ")
            if ans.strip().lower().startswith("n"):
                stopped = True
                break
    print("\nStopped." if stopped else "\nAll folders done.")
    return dict(done=done, failed=failed, stopped=stopped)


if __name__ == "__main__":
    run()
