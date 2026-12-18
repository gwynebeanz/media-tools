r"""Step 4: ask a local Ollama model for a "show card" per show (story, characters,
running jokes, best moments), cross-checked against the measured audio reactions.
Reads COLLATED_PEAKS, writes CONTEXT. Run on its own, or through run_pipeline.py.
"""
import re, json, csv, time, urllib.request, urllib.error
from datetime import datetime
from pathlib import Path
from tqdm import tqdm
from pipeline_config import (COLLATED_PEAKS, CONTEXT, OLLAMA_URL, ollama_model, CONTEXT_SETTINGS,
                             OLLAMA_SETTINGS)

# Which shows to process: change these in the runner's settings menu (pipeline_settings.json)
TOP_N_SHOWS = int(CONTEXT_SETTINGS["top_n_shows"])   # best N eligible shows by show_score; 0 = all
ONLY = list(CONTEXT_SETTINGS["only"])                # just shows whose name contains one of these
MIN_SHOW_MIN = float(CONTEXT_SETTINGS["min_show_min"])  # ignore anything shorter (clips, ads, assets)
REDO = bool(CONTEXT_SETTINGS["redo"])                # True = redo shows that already have a card

# Going easy on the laptop: also in the settings menu
PAUSE_SHOWS_S = float(OLLAMA_SETTINGS["pause_between_shows_s"])
PAUSE_PARTS_S = float(OLLAMA_SETTINGS["pause_between_parts_s"])
NUM_CTX = int(OLLAMA_SETTINGS["num_ctx"])            # context window sent to Ollama

# ---------------- SETTINGS ----------------
SKIP_FLAGS = {"MIXED_AUDIO_VIDEO", "SPARSE_TRANSCRIPT"}   # data we can't trust yet

# How the model is used (tuned for a 6 GB GPU and a small model)
CHUNK_MIN = 10              # minutes of show per model call
MAX_CHUNK_CHARS = 12000     # hard cap on characters per call
MAX_NOTES_CHARS = 14000     # if combined notes are bigger than this, merge in stages
TEMPERATURE = 0.2
THINK = False               # keeps "thinking" models from spending the whole budget reasoning
NUM_PREDICT_CHUNK = 900     # max tokens the model may write per chunk
NUM_PREDICT_MERGE = 1800
TIMEOUT_S = 900
RETRIES = 3
KEEP_ALIVE = "10m"          # the model is unloaded straight after each run anyway
PROMPT_VERSION = 1          # bump when you edit the prompts, so old cached chunks aren't reused

# Audio cross-check: a model-picked moment counts as "confirmed" if the room got loud
# between this many seconds before and after it
CHECK_BEFORE_S = 5
CHECK_AFTER_S = 25
LEAD_UP_S = 30              # transcript shown before each top reaction on the card

SHOW_TYPES = [("C&D", "a Dungeons & Dragons themed improv comedy show"),
              ("Dragons", "a Dungeons & Dragons themed improv comedy show"),
              ("RBB", "a stand-up roast battle"),
              ("Roast", "a stand-up roast battle")]
DEFAULT_TYPE = "a live comedy show"
# ------------------------------------------

TC = r"(\d+):(\d{2})(?:\|\d+:\d{2})?"
LINE_RE = re.compile(rf"^\[{TC}\]\s?(.*)$")
MARK_RE = re.compile(rf"^>>> \[{TC}\] (REACTION|LOUD-SPEECH\?) ([\d.]+)s, \+([\d.]+) dB avg, "
                     r"peak \+([\d.]+) dB, score (\d+)")
BREAK_RE = re.compile(r"^#File Break = (.*?) \|")
DATED_RE = re.compile(r"^\d{4}-\d{2}-\d{2}")

CHUNK_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "characters": {"type": "array", "items": {"type": "object", "properties": {
            "name": {"type": "string"}, "description": {"type": "string"}},
            "required": ["name", "description"]}},
        "threads": {"type": "array", "items": {"type": "object", "properties": {
            "name": {"type": "string"}, "times": {"type": "array", "items": {"type": "string"}}},
            "required": ["name", "times"]}},
        "funny_moments": {"type": "array", "items": {"type": "object", "properties": {
            "time": {"type": "string"}, "what": {"type": "string"}},
            "required": ["time", "what"]}},
        "themes": {"type": "array", "items": {"type": "string"}},
        "energy": {"type": "string", "enum": ["low", "medium", "high"]},
    },
    "required": ["summary", "characters", "threads", "funny_moments", "themes", "energy"],
}

MERGE_SCHEMA = {
    "type": "object",
    "properties": {
        "story": {"type": "string"},
        "themes": {"type": "array", "items": {"type": "string"}},
        "characters": {"type": "array", "items": {"type": "object", "properties": {
            "name": {"type": "string"}, "description": {"type": "string"}},
            "required": ["name", "description"]}},
        "running_threads": {"type": "array", "items": {"type": "object", "properties": {
            "name": {"type": "string"}, "times": {"type": "array", "items": {"type": "string"}}},
            "required": ["name", "times"]}},
        "best_moments": {"type": "array", "items": {"type": "object", "properties": {
            "time": {"type": "string"}, "what": {"type": "string"}},
            "required": ["time", "what"]}},
        "weak_stretches": {"type": "array", "items": {"type": "object", "properties": {
            "from": {"type": "string"}, "to": {"type": "string"}, "why": {"type": "string"}},
            "required": ["from", "to", "why"]}},
        "narrative_coherence": {"type": "integer"},
        "theme_strength": {"type": "integer"},
        "notes": {"type": "string"},
    },
    "required": ["story", "themes", "characters", "running_threads", "best_moments",
                 "weak_stretches", "narrative_coherence", "theme_strength", "notes"],
}

CHUNK_PROMPT = """You are helping an editor assess a recording of {show_type}.
Below is part of an automatic transcript (minutes {a} to {b} of the show). Speakers are NOT labelled and names are often misspelled; one person may appear under several spellings.
Lines starting with >>> are audio reactions measured from the recording (REACTION = the room got loud, probably laughter or applause; LOUD = loud but people were talking). They are hints only.
Fill in the JSON. Use only what the text says. Do not invent names, jokes or events. Leave a list empty if unsure.
- summary: 2-3 sentences on what happens in this part.
- characters: characters or performers introduced here, and how they describe themselves.
- threads: running jokes, repeated phrases or bits (callbacks), with the times (mm:ss) they appear.
- funny_moments: up to 4 moments that look like real jokes or big beats, with the time as mm:ss and what happened. Prefer moments just before a REACTION line.
- themes: up to 3 short theme words.
- energy: low, medium or high.

TRANSCRIPT:
{text}"""

MERGE_PROMPT = """You are helping an editor choose which comedy shows to publish.
Below are JSON notes made from consecutive parts of ONE recording of {show_type}, in order. Combine them into one show card.
Rules: use only the notes. Merge duplicate characters (the same person under different spellings). Keep times as mm:ss exactly as in the notes. If something is unclear, leave it out.
- story: 3-4 sentences on the overall story or arc. If there is no real story, say it is mostly unconnected scenes.
- themes: up to 5 recurring themes.
- characters: name plus how they described themselves.
- running_threads: callbacks or repeated bits across the show, with every time they appear.
- best_moments: up to 6, strongest first, with time (mm:ss) and what happened.
- weak_stretches: time ranges that seem slow or unfocused (from, to, why). Empty if none.
- narrative_coherence: whole number 1-5 (5 = clear connected story, 1 = unconnected scenes).
- theme_strength: whole number 1-5 (5 = strong recurring themes, 1 = none).
- notes: one or two sentences an editor should know.

NOTES:
{notes}"""


def fmt(t):
    return f"{int(t // 60):02d}:{int(t % 60):02d}"


def to_sec(s):
    m = re.search(r"(\d+):(\d{2})(?::(\d{2}))?", str(s))
    if not m:
        return None
    a, b, c = int(m.group(1)), int(m.group(2)), m.group(3)
    return a * 3600 + b * 60 + int(c) if c else a * 60 + b


def show_type_for(name):
    for key, desc in SHOW_TYPES:
        if key.lower() in name.lower():
            return desc
    return DEFAULT_TYPE


# ---------------- reading the collated show files ----------------
def read_stats(path):
    with open(path, encoding="utf-8") as fh:
        for _ in range(12):
            ln = fh.readline()
            if ln.startswith("# STATS:"):
                try:
                    return json.loads(ln[len("# STATS:"):])
                except ValueError:
                    return {}
    return {}


def parse_show(path):
    items, events, last_t = [], [], 0
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            raw = raw.rstrip("\n")
            m = BREAK_RE.match(raw)
            if m:
                items.append((last_t, "break", f"--- recording changes: {m.group(1)} ---"))
                continue
            m = MARK_RE.match(raw)
            if m:
                t = int(m.group(1)) * 60 + int(m.group(2))
                kind, dur, mean = m.group(3), float(m.group(4)), float(m.group(5))
                events.append(dict(t=t, dur=dur, mean=mean, peak=float(m.group(6)),
                                   score=int(m.group(7)), kind=kind))
                label = "REACTION" if kind == "REACTION" else "LOUD"
                strong = " strong" if mean >= 10 else ""
                items.append((t, "mark", f">>> [{fmt(t)}] {label} {dur:.0f}s{strong} <<<"))
                last_t = t
                continue
            m = LINE_RE.match(raw)
            if m:
                t = int(m.group(1)) * 60 + int(m.group(2))
                items.append((t, "line", f"[{fmt(t)}] {m.group(3)}"))
                last_t = t
    return items, events


def make_chunks(items):
    chunks, chunk_s = [], CHUNK_MIN * 60
    if not items:
        return chunks
    end = max(t for t, _, _ in items)
    start = 0
    while start <= end:
        stop = start + chunk_s
        sel = [x for x in items if start <= x[0] < stop]
        total = sum(len(x[2]) + 1 for x in sel)
        pieces = max(1, -(-total // MAX_CHUNK_CHARS))       # how many calls this window needs
        target = total / pieces
        buf, size, has_line, seg_start, made = [], 0, False, start, 0
        for t, k, txt in sel:
            if buf and made < pieces - 1 and size + len(txt) > target:
                if has_line:
                    chunks.append((seg_start, t, "\n".join(buf)))
                buf, size, has_line, seg_start = [], 0, False, t
                made += 1
            buf.append(txt)
            size += len(txt) + 1
            has_line = has_line or k == "line"
        if buf and has_line:
            chunks.append((seg_start, stop, "\n".join(buf)))
        start = stop
    return chunks


# ---------------- talking to Ollama ----------------
MODEL = None
_think = {"v": THINK}      # set to None for the rest of the run if the model rejects the setting


def strip_to_json(txt):
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
    txt = re.sub(r"^```(?:json)?|```$", "", txt.strip(), flags=re.M).strip()
    a, b = txt.find("{"), txt.rfind("}")
    if a == -1 or b == -1:
        raise ValueError("no JSON object in the reply")
    return json.loads(txt[a:b + 1])


def ask(prompt, schema, num_predict):
    body = {"model": MODEL, "stream": False, "keep_alive": KEEP_ALIVE,
            "messages": [{"role": "user", "content": prompt}],
            "format": schema,
            "options": {"num_ctx": NUM_CTX, "temperature": TEMPERATURE,
                        "num_predict": num_predict}}
    if _think["v"] is not None:
        body["think"] = _think["v"]
    last = None
    for attempt in range(RETRIES):
        try:
            req = urllib.request.Request(
                OLLAMA_URL + "/api/chat", data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
                data = json.loads(r.read())
            return strip_to_json(data["message"]["content"])
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")
            if "think" in body and "think" in detail.lower():
                del body["think"]          # this model doesn't take the setting
                _think["v"] = None
                continue
            last = f"HTTP {e.code}: {detail[:200]}"
        except (urllib.error.URLError, ValueError, KeyError, TimeoutError, OSError) as e:
            last = e
        time.sleep(3)
    raise RuntimeError(f"Ollama call failed after {RETRIES} tries: {last}")


def merge_notes(notes, show_type):
    return ask(MERGE_PROMPT.format(show_type=show_type, notes=json.dumps(notes, ensure_ascii=False)),
               MERGE_SCHEMA, NUM_PREDICT_MERGE)


def reduce_notes(items, show_type):
    """items = chunk notes. Merge in stages if they are too big for one call."""
    cur = items
    while len(json.dumps(cur, ensure_ascii=False)) > MAX_NOTES_CHARS and len(cur) > 1:
        batches, b, size = [], [], 0
        for it in cur:
            s = len(json.dumps(it, ensure_ascii=False))
            if b and size + s > MAX_NOTES_CHARS * 0.6:
                batches.append(b)
                b, size = [], 0
            b.append(it)
            size += s
        if b:
            batches.append(b)
        if len(batches) >= len(cur):
            break
        cur = [merge_notes(bt, show_type) if len(bt) > 1 else bt[0] for bt in batches]
    return merge_notes(cur, show_type)


# ---------------- one show ----------------
def nearest_event(t, events):
    best = None
    for e in events:
        if t - CHECK_BEFORE_S <= e["t"] <= t + CHECK_AFTER_S:
            if best is None or e["mean"] > best["mean"]:
                best = e
    return best


def excerpt(items, t0, t1, limit=500):
    txt = " ".join(x[2].split("] ", 1)[-1] for x in items if x[1] == "line" and t0 <= x[0] <= t1)
    return txt[:limit] + ("..." if len(txt) > limit else "")


def process_show(show, out_json, out_txt, cache_path):
    stats, name = show["stats"], show["name"]
    show_type = show_type_for(name)
    items, events = parse_show(show["path"])
    chunks = make_chunks(items)
    if not chunks:
        raise RuntimeError("no transcript lines found in this file")
    duration = max(t for t, _, _ in items)

    sig = f"{MODEL}|{CHUNK_MIN}|{MAX_CHUNK_CHARS}|{PROMPT_VERSION}"
    cache = {"sig": sig, "chunks": {}}
    if cache_path.exists():
        try:
            old = json.loads(cache_path.read_text(encoding="utf-8"))
            if old.get("sig") == sig:
                cache = old
        except ValueError:
            pass

    notes = []
    for i, (a, b, text) in enumerate(chunks):
        key = str(i)
        if key not in cache["chunks"]:
            t0 = time.time()
            res = ask(CHUNK_PROMPT.format(show_type=show_type, a=fmt(a), b=fmt(b), text=text),
                      CHUNK_SCHEMA, NUM_PREDICT_CHUNK)
            cache["chunks"][key] = res
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
            tqdm.write(f"    part {i + 1}/{len(chunks)} ({fmt(a)}-{fmt(b)}) {time.time() - t0:.0f}s")
            if PAUSE_PARTS_S and i < len(chunks) - 1:
                time.sleep(PAUSE_PARTS_S)
        notes.append(dict(range=f"{fmt(a)}-{fmt(b)}", **cache["chunks"][key]))

    t0 = time.time()
    card = reduce_notes(notes, show_type) if len(notes) > 1 else \
        merge_notes(notes, show_type)
    tqdm.write(f"    merged {time.time() - t0:.0f}s")

    # tidy the model's answer: scores in range, times that fit inside the show
    for k in ("narrative_coherence", "theme_strength"):
        try:
            card[k] = max(1, min(5, int(card.get(k, 0))))
        except (TypeError, ValueError):
            card[k] = 0
    dropped = 0
    good = []
    for mo in card.get("best_moments", []):
        s = to_sec(mo.get("time", ""))
        if s is None or s > duration + 60:
            dropped += 1
            continue
        ev = nearest_event(s, events)
        good.append(dict(time=fmt(s), what=mo.get("what", ""),
                         audio=None if ev is None else dict(
                             at=fmt(ev["t"]), rise_db=round(ev["mean"], 1), kind=ev["kind"])))
    card["best_moments"] = good
    threads = [t for t in card.get("running_threads", []) if t.get("name")]
    card["running_threads"] = threads
    callbacks = sum(1 for t in threads if len(set(t.get("times", []))) >= 2)

    confirmed = sum(1 for m in good if m["audio"])
    top = sorted((e for e in events if e["kind"] == "REACTION"), key=lambda e: -e["score"])[:8]
    top_out = [dict(time=fmt(e["t"]), seconds=round(e["dur"], 1), rise_db=round(e["mean"], 1),
                    lead_up=excerpt(items, e["t"] - LEAD_UP_S, e["t"] + 10)) for e in top]

    result = dict(project=name, folder=show["folder"], model=MODEL, prompt_version=PROMPT_VERSION,
                  generated=datetime.now().isoformat(timespec="seconds"), stats=stats,
                  card=card, callbacks=callbacks, moments_confirmed=confirmed,
                  moments_total=len(good), moments_dropped=dropped, top_reactions=top_out)

    lines = [f"SHOW: {name}   ({show['folder']})",
             f"STATS: {stats.get('duration_min')} min, {stats.get('files')} recordings, "
             f"show_score {stats.get('show_score')}, flags {stats.get('flags')}",
             f"MODEL: {MODEL} (small model: treat scores and names as rough)", "",
             "STORY: " + card.get("story", ""),
             "THEMES: " + "; ".join(card.get("themes", [])),
             f"SCORES: narrative {card['narrative_coherence']}/5, theme strength {card['theme_strength']}/5, "
             f"callbacks {callbacks}", "", "CHARACTERS:"]
    lines += [f"  - {c.get('name')}: {c.get('description')}" for c in card.get("characters", [])]
    lines += ["", "RUNNING THREADS:"]
    lines += [f"  - {t['name']}  [{', '.join(t.get('times', []))}]" for t in threads]
    lines += ["", f"BEST MOMENTS ({confirmed}/{len(good)} backed by an audio reaction):"]
    for m in good:
        a = m["audio"]
        tag = f"audio: +{a['rise_db']} dB at {a['at']}" if a else "no audio reaction nearby"
        lines.append(f"  - [{m['time']}] {m['what']}  ({tag})")
    lines += ["", "WEAK STRETCHES:"]
    lines += [f"  - {w.get('from')}-{w.get('to')}: {w.get('why')}" for w in card.get("weak_stretches", [])]
    if card.get("notes"):
        lines += ["", "NOTES: " + card["notes"]]
    lines += ["", f"=== STRONGEST AUDIO REACTIONS WITH THE LEAD-UP (not model-written) ==="]
    for r in top_out:
        lines.append(f"  [{r['time']}] {r['seconds']}s, +{r['rise_db']} dB")
        lines.append(f"      {r['lead_up']}")

    out_json.parent.mkdir(parents=True, exist_ok=True)
    for path, text in ((out_txt, "\n".join(lines) + "\n"),
                       (out_json, json.dumps(result, indent=1, ensure_ascii=False))):
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)


def write_index():
    rows = []
    for p in sorted(CONTEXT.rglob("*.json")):
        if p.name.endswith(".chunks.json"):
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            c = d["card"]
        except (ValueError, KeyError):
            continue
        tot = d.get("moments_total", 0)
        rows.append(dict(
            folder=d.get("folder", ""), project=d.get("project", ""),
            duration_min=d.get("stats", {}).get("duration_min"),
            narrative_coherence=c.get("narrative_coherence"), theme_strength=c.get("theme_strength"),
            threads=len(c.get("running_threads", [])), callbacks=d.get("callbacks"),
            characters=len(c.get("characters", [])), best_moments=tot,
            moments_audio_confirmed=d.get("moments_confirmed"),
            audio_confirm_pct=round(100 * d.get("moments_confirmed", 0) / tot) if tot else "",
            themes="; ".join(c.get("themes", [])), story=(c.get("story", "") or "")[:240],
            model=d.get("model")))
    if not rows:
        return
    with open(CONTEXT / "context_summary.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Index: {CONTEXT / 'context_summary.csv'} ({len(rows)} shows)")


def pick_shows():
    from step3_collate import current_outputs
    shows = []
    for p in sorted(current_outputs()):      # ignores leftover show files from old folders
        if not p.exists():
            continue
        stats = read_stats(p)
        if not stats:
            continue
        shows.append(dict(path=p, stats=stats, name=p.stem,
                          folder=p.parent.name if p.parent != COLLATED_PEAKS else ""))
    if ONLY:
        return [s for s in shows if any(o.lower() in s["name"].lower() for o in ONLY)]
    ok = []
    for s in shows:
        flags = set(str(s["stats"].get("flags", "")).split(","))
        if (DATED_RE.match(s["name"]) and (s["stats"].get("duration_min") or 0) >= MIN_SHOW_MIN
                and not (flags & SKIP_FLAGS)):
            ok.append(s)
    ok.sort(key=lambda s: -(s["stats"].get("show_score") or 0))
    return ok[:TOP_N_SHOWS] if TOP_N_SHOWS else ok


def ollama_status():
    """(ok, message) without loading anything."""
    try:
        m = ollama_model()
        return True, f"Ollama is running, model {m}."
    except SystemExit as e:
        return False, str(e)
    except Exception as e:
        return False, f"Ollama is not reachable at {OLLAMA_URL} ({e}). Start the Ollama app first."


def pending():
    out = []
    for show in pick_shows():
        out_dir = CONTEXT / show["folder"] if show["folder"] else CONTEXT
        if REDO or not (out_dir / f"{show['name']}.json").exists():
            out.append(show)
    return out


def preview():
    if not COLLATED_PEAKS.exists():
        return f"{COLLATED_PEAKS} doesn't exist yet. Run step 3 first.", 0
    todo = pending()
    ok, msg = ollama_status()
    lines = [f"{COLLATED_PEAKS}  ->  {CONTEXT}",
             f"{len(todo)} shows need a show card ("
             + (f"only shows matching {', '.join(ONLY)}" if ONLY else
                f"top {TOP_N_SHOWS or 'all'} eligible, min {MIN_SHOW_MIN:g} min, "
                f"skipping flags {', '.join(sorted(SKIP_FLAGS))}")
             + (", redoing existing cards" if REDO else "") + ").",
             ("" if ok else "WARNING: ") + msg]
    lines += [f"   {s['name']} ({s['stats'].get('duration_min')} min)" for s in todo[:10]]
    if len(todo) > 10:
        lines.append(f"   ... and {len(todo) - 10} more")
    return "\n".join(lines), len(todo)


def unload_model():
    """Tell Ollama to free the GPU now instead of keeping the model loaded."""
    if not MODEL:
        return
    try:
        req = urllib.request.Request(
            OLLAMA_URL + "/api/generate",
            data=json.dumps({"model": MODEL, "keep_alive": 0}).encode(),
            headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=30).read()
        print("Model unloaded from the GPU.")
    except Exception as e:
        print(f"(couldn't unload the model: {e})")


def ask_how_many(n):
    """How many shows to do this run. Enter = all n."""
    while True:
        a = input(f"\nHow many shows this run? [Enter = all {n}, or a number, 0 = none] ").strip()
        if not a:
            return n
        if a.isdigit():
            return min(int(a), n)
        print("   Please type a number.")


def run(how_many=None):
    """Make show cards for the selected shows, strongest first. Asks how many to do
    unless how_many is given. Ctrl+C stops cleanly; finished parts are kept and the
    next run carries on from there. Returns dict(done, failed, stopped)."""
    global MODEL
    MODEL = ollama_model()
    CONTEXT.mkdir(parents=True, exist_ok=True)
    todo = pending()
    print(f"Model: {MODEL}\nShows waiting for a card: {len(todo)}")
    if how_many is None:
        how_many = ask_how_many(len(todo))
    todo = todo[:how_many]
    if not todo:
        return dict(done=0, failed=0)
    print(f"Doing {len(todo)} show(s). Pause {PAUSE_SHOWS_S:g}s between shows, "
          f"{PAUSE_PARTS_S:g}s between parts. Press Ctrl+C to stop; it carries on from there next time.")
    fails = done = failed = 0
    stopped = False
    try:
        for k, show in enumerate(tqdm(todo, unit="show")):
            out_dir = CONTEXT / show["folder"] if show["folder"] else CONTEXT
            out_json, out_txt = out_dir / f"{show['name']}.json", out_dir / f"{show['name']}.txt"
            tqdm.write(f"  {show['name']} ({show['stats'].get('duration_min')} min)")
            try:
                process_show(show, out_json, out_txt, out_dir / f"{show['name']}.chunks.json")
                fails = 0
                done += 1
            except Exception as e:
                fails += 1
                failed += 1
                tqdm.write(f"FAILED {show['name']} - {e}")
                if fails >= 3:
                    print("3 failures in a row, stopping. Check that Ollama is running.")
                    break
            if PAUSE_SHOWS_S and k < len(todo) - 1:
                tqdm.write(f"  resting {PAUSE_SHOWS_S:g}s...")
                time.sleep(PAUSE_SHOWS_S)
    except KeyboardInterrupt:
        stopped = True
        print("\nStopped by you. Finished parts are saved; the next run carries on from there.")
    finally:
        unload_model()
    write_index()
    print("Done.")
    return dict(done=done, failed=failed, stopped=stopped)


if __name__ == "__main__":
    run()
