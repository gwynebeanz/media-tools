r"""Step 2: measure audience reactions (laughs, applause, boos) from the audio and
write an analysed copy of every transcript to ANALYSED, plus shows_summary.csv.
Run on its own, or through run_pipeline.py.
"""
import os, re, json, csv, time
from pathlib import Path
import numpy as np
import av
from numpy.lib.stride_tricks import sliding_window_view
from tqdm import tqdm
from pipeline_config import TRANSCRIPTS, ANALYSED as OUT, find_source

# ---------------- SETTINGS ----------------
SAMPLE_RATE = 16000             # 16k lets us see up to 8 kHz (applause lives up high)
FRAME_S = 0.25                  # one measurement every 0.25 s
BASELINE_WINDOW_S = 60          # "normal level" = rolling median over this window
THRESH_DB = 6.0                 # how far above normal counts as a reaction
MIN_EVENT_S = 1.0               # ignore bursts shorter than this
MERGE_GAP_S = 1.0               # join bursts closer together than this
SILENCE_DB = -60.0              # ignore anything quieter than this
SPEECH_WPS = 2.5                # more words/sec than this = loud talking, not a reaction
TOP_N = 10

# Frequency bands (Hz). Names are used in the output.
BANDS = [("low", 80, 250), ("lowmid", 250, 1000), ("mid", 1000, 4000), ("high", 4000, 8000)]
BAND_TAGS = ["L", "LM", "M", "H"]

# Starting rules for guessing what a reaction is. UNTUNED: calibrate on shows you know.
BOO_TILT = -3.0                 # low bands rise this many dB more than high bands = boo-like
BOO_MAX_FLAT = 0.25             # booing is tonal; noisy sounds are not boos
APPLAUSE_MIN_HIGH_DB = 6.0      # applause needs a clear rise above 4 kHz
APPLAUSE_MIN_FLAT = 0.25        # and a noise-like (flat) spectrum
APPLAUSE_MIN_TILT = 1.0         # and to be brighter than it is bassy
# anything else that isn't speech is guessed as LAUGH

WATCH = False                   # True = keep running and analyse transcripts as they appear
IDLE_EXIT_MIN = 60
CHECK_EVERY_S = 60
# ------------------------------------------

LINE_RE = re.compile(r"^\[(\d+):(\d{2})\]\s*(.*)$")


def fmt(t):
    return f"{int(t // 60):02d}:{int(t % 60):02d}"


def parse_transcript(p):
    src, lines = None, []
    with open(p, encoding="utf-8") as fh:
        for raw in fh:
            raw = raw.rstrip("\n")
            if raw.startswith("# source:"):
                src = raw[len("# source:"):].strip()
                continue
            m = LINE_RE.match(raw)
            if m:
                lines.append((int(m.group(1)) * 60 + int(m.group(2)), m.group(3)))
    return src, lines


def frame_features(path):
    """Per FRAME_S: total level (dB), level per band (dB), spectral flatness, centroid (Hz).
    Streamed, so long files don't fill memory."""
    hop = int(SAMPLE_RATE * FRAME_S)
    win = np.hanning(hop).astype(np.float32)
    freqs = np.fft.rfftfreq(hop, 1.0 / SAMPLE_RATE)
    masks = [(freqs >= lo) & (freqs < hi) for _, lo, hi in BANDS]
    fmask = (freqs >= 250) & (freqs < 8000)
    ff = freqs[fmask]
    lv, bd, fl, ce = [], [], [], []
    buf = np.zeros(0, dtype=np.float32)

    def consume(frames):
        nonlocal buf
        for rf in frames:
            a = rf.to_ndarray().reshape(-1).astype(np.float32)
            buf = np.concatenate((buf, a))
            n = len(buf) // hop
            if not n:
                continue
            blk = buf[:n * hop].reshape(n, hop)
            buf = buf[n * hop:]
            lv.append(20 * np.log10(np.sqrt((blk ** 2).mean(axis=1)) + 1e-9))
            spec = np.abs(np.fft.rfft(blk * win, axis=1)) ** 2
            bd.append(np.stack([10 * np.log10(spec[:, m].sum(axis=1) + 1e-12)
                                for m in masks], axis=1))
            p = spec[:, fmask] + 1e-12
            fl.append(np.exp(np.log(p).mean(axis=1)) / p.mean(axis=1))
            ce.append((p * ff).sum(axis=1) / p.sum(axis=1))

    with av.open(str(path), mode="r") as c:
        if not c.streams.audio:
            raise RuntimeError("no audio stream")
        stream = c.streams.audio[0]
        stream.thread_type = "AUTO"
        rs = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
        for frame in c.decode(stream):
            consume(rs.resample(frame))
        consume(rs.resample(None) or [])
    if not lv:
        raise RuntimeError("no audio decoded")
    return (np.concatenate(lv), np.concatenate(bd), np.concatenate(fl), np.concatenate(ce))


def rolling_median(x, w):
    w = max(3, int(w) | 1)
    pad = w // 2
    xp = np.pad(x, (pad, pad), mode="edge")
    out = np.empty_like(x)
    step = 4000
    for i in range(0, len(x), step):
        count = min(step, len(x) - i)
        seg = xp[i: i + count + w - 1]
        out[i: i + count] = np.median(sliding_window_view(seg, w), axis=1)
    return out


def smooth(x, k=4):
    kern = np.ones(k) / k
    if x.ndim == 1:
        return np.convolve(x, kern, mode="same")
    return np.stack([np.convolve(x[:, j], kern, mode="same") for j in range(x.shape[1])], axis=1)


def runs(mask):
    m = np.concatenate(([0], mask.astype(np.int8), [0]))
    d = np.diff(m)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def words_in(lt, s, e):
    total = 0.0
    for ls, le, n in lt:
        ov = min(e, le) - max(s, ls)
        if ov > 0:
            total += n * ov / (le - ls)
    return total


def classify(rises, flat):
    """rises = mean dB rise per band [low, lowmid, mid, high]. Returns (guess, confidence)."""
    low, lm, mid, hi = rises
    tilt = (mid + hi) / 2 - (low + lm) / 2          # > 0 bright, < 0 bassy
    if tilt <= BOO_TILT and flat <= BOO_MAX_FLAT:
        return "BOO", min(0.9, 0.4 + abs(tilt - BOO_TILT) / 10)
    if hi >= APPLAUSE_MIN_HIGH_DB and flat >= APPLAUSE_MIN_FLAT and tilt >= APPLAUSE_MIN_TILT:
        return "APPLAUSE", min(0.9, 0.4 + (tilt - APPLAUSE_MIN_TILT) / 10 + (flat - APPLAUSE_MIN_FLAT))
    margin = min(abs(tilt - BOO_TILT), abs(tilt - APPLAUSE_MIN_TILT))
    return "LAUGH", min(0.8, 0.3 + margin / 10)


def band_peaks(band_rise, per_band=3, spacing_s=15):
    """Strongest moments per band (rise over that band's own normal level, 1 s smoothing)."""
    out = {}
    sm = smooth(band_rise, 4)
    gap = int(spacing_s / FRAME_S)
    for j, (name, lo, hi) in enumerate(BANDS):
        order = np.argsort(-sm[:, j])
        picked = []
        for idx in order:
            if all(abs(idx - p) > gap for p in picked):
                picked.append(int(idx))
            if len(picked) >= per_band:
                break
        out[name] = [(float(sm[i, j]), i * FRAME_S) for i in picked]
    return out


def analyse(tp, outp):
    src, lines = parse_transcript(tp)
    if not src:
        raise RuntimeError("no '# source:' header in transcript")
    path = find_source(src)
    if not path.exists():
        raise RuntimeError(f"source file missing: {src}")

    db, bdb, flat, cent = frame_features(path)
    if len(db) < 20:
        raise RuntimeError("audio too short")
    dur = len(db) * FRAME_S
    win = int(BASELINE_WINDOW_S / FRAME_S)

    s_db = smooth(db)
    rise = s_db - rolling_median(s_db, win)
    s_bd = smooth(bdb)
    base_bd = np.stack([rolling_median(s_bd[:, j], win) for j in range(s_bd.shape[1])], axis=1)
    band_rise = s_bd - base_bd

    mask = (rise >= THRESH_DB) & (s_db > SILENCE_DB)
    gap = int(MERGE_GAP_S / FRAME_S)
    merged = []
    for s, e in runs(mask):
        if merged and s - merged[-1][1] <= gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])

    lt = []
    for i, (s, txt) in enumerate(lines):
        e = lines[i + 1][0] if i + 1 < len(lines) else s + 3
        if e <= s:
            e = s + 2
        lt.append((s, e, len(txt.split())))

    events = []
    for s, e in merged:
        d = (e - s) * FRAME_S
        if d < MIN_EVENT_S:
            continue
        st = s * FRAME_S
        seg = rise[s:e]
        words = words_in(lt, st, st + d)
        speech = words / d > SPEECH_WPS
        rises = band_rise[s:e].mean(axis=0)
        fl = float(flat[s:e].mean())
        if speech:
            guess, conf = "SPEECH", 0.6
        else:
            guess, conf = classify(rises, fl)
        mean_rise = float(seg.mean())
        events.append(dict(t=st, dur=d, peak=float(seg.max()), mean=mean_rise,
                           words=round(words), kind="LOUD-SPEECH?" if speech else "REACTION",
                           guess=guess, conf=float(conf), flat=fl,
                           cent=float(cent[s:e].mean()),
                           rises=[float(r) for r in rises],
                           score=mean_rise * float(np.sqrt(min(d, 10)))))

    react = [x for x in events if x["kind"] == "REACTION"]
    mins = dur / 60
    total_words = sum(l[2] for l in lt)
    peaks = band_peaks(band_rise)
    counts = {g: sum(1 for x in react if x["guess"] == g) for g in ("LAUGH", "APPLAUSE", "BOO")}
    stats = dict(
        duration_min=round(mins, 1),
        reactions=len(react),
        loud_speech=len(events) - len(react),
        reactions_per_min=round(len(react) / mins, 2),
        reaction_pct=round(100 * sum(x["dur"] for x in react) / dur, 1),
        strong=sum(1 for x in react if x["mean"] >= 10 and x["dur"] >= 2),
        avg_rise_db=round(float(np.mean([x["mean"] for x in react])), 1) if react else 0,
        show_score=round(sum(x["score"] for x in react) / mins, 2),
        laugh=counts["LAUGH"], applause=counts["APPLAUSE"], boo=counts["BOO"],
        laugh_per_min=round(counts["LAUGH"] / mins, 2),
        peak_db_rise=round(float(rise.max()), 1),
        median_db=round(float(np.median(db)), 1),
        words_per_min=round(total_words / mins),
        band_peak_db={n: round(v[0][0], 1) for n, v in peaks.items()},
    )
    flags = []
    if stats["median_db"] < -55:
        flags.append("QUIET_TRACK")
    if stats["words_per_min"] < 30:
        flags.append("SPARSE_TRANSCRIPT")
    if not react:
        flags.append("NO_REACTIONS_FOUND")
    stats["flags"] = ",".join(flags) or "OK"

    head = [f"# source: {src}",
            f"# STATS: {json.dumps(stats)}",
            "# TOP REACTIONS (strongest first):"]
    for n, x in enumerate(sorted(react, key=lambda x: -x["score"])[:TOP_N], 1):
        head.append(f"#  {n}. [{fmt(x['t'])}] {x['dur']:.1f}s, +{x['mean']:.1f} dB avg, "
                    f"guess {x['guess']} {x['conf']:.2f}, {x['words']} words spoken during")
    head.append("# BAND PEAKS (rise over each band's own normal level; top 3 per band):")
    for (name, lo, hi), tag in zip(BANDS, BAND_TAGS):
        pk = ", ".join(f"[{fmt(t)}] +{v:.1f}" for v, t in peaks[name])
        head.append(f"#  {tag} {name} {lo}-{hi} Hz: {pk}")
    head.append("# Markers: REACTION = sustained loud crowd response, with a GUESS of laugh/applause/boo "
                "from the frequency bands (untuned guess). LOUD-SPEECH? = loud but mostly talking.")
    head.append("# bands = rise in dB over normal for L 80-250, LM 250-1k, M 1-4k, H 4-8k Hz; "
                "flat = spectral flatness (0 tonal, 1 noise-like).")

    items = []
    for x in events:
        bands = " ".join(f"{t}{r:+.0f}" for t, r in zip(BAND_TAGS, x["rises"]))
        items.append((x["t"], 0,
                      f">>> [{fmt(x['t'])}] {x['kind']} {x['dur']:.1f}s, +{x['mean']:.1f} dB avg, "
                      f"peak +{x['peak']:.1f} dB, score {x['score']:.0f} | guess {x['guess']} "
                      f"{x['conf']:.2f} | bands {bands} | flat {x['flat']:.2f} <<<"))
    items += [(s, 1, f"[{fmt(s)}] {txt}") for s, txt in lines]
    items.sort(key=lambda i: (i[0], i[1]))

    outp.parent.mkdir(parents=True, exist_ok=True)
    tmp = outp.with_name(outp.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write("\n".join(head + [i[2] for i in items]) + "\n")
    tmp.replace(outp)


# The laugh/applause/boo split is an untuned guess from the frequency bands (see step 2
# settings), so the summary CSVs label those columns "_untuned" until it is calibrated.
UNTUNED = ("laugh", "applause", "boo", "laugh_per_min")


def mark_untuned(rows, cols):
    for r in rows:
        for k in UNTUNED:
            if k in r:
                r[k + "_untuned"] = r.pop(k)
    return [c + "_untuned" if c in UNTUNED else c for c in cols]


def write_summary():
    rows = []
    for p in sorted(OUT.rglob("*.txt")):
        with open(p, encoding="utf-8") as fh:
            for _ in range(3):
                ln = fh.readline()
                if ln.startswith("# STATS:"):
                    s = json.loads(ln[len("# STATS:"):])
                    bp = s.pop("band_peak_db", {})
                    for k, v in bp.items():
                        s[f"peak_{k}_db"] = v
                    s["folder"] = p.parent.name
                    s["file"] = p.name
                    rows.append(s)
                    break
    if not rows:
        return
    rows.sort(key=lambda r: -r["show_score"])
    cols = ["folder", "file", "show_score", "reactions_per_min", "laugh_per_min",
            "reaction_pct", "strong", "reactions", "laugh", "applause", "boo",
            "loud_speech", "avg_rise_db", "peak_db_rise", "peak_low_db", "peak_lowmid_db",
            "peak_mid_db", "peak_high_db", "duration_min", "words_per_min", "median_db", "flags"]
    cols = mark_untuned(rows, cols)
    with open(OUT / "shows_summary.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"Summary: {OUT / 'shows_summary.csv'} ({len(rows)} shows)")


def pending(failed=()):
    """Transcripts that don't have an analysed copy yet."""
    if not TRANSCRIPTS.exists():
        return []
    return [tp for tp in sorted(TRANSCRIPTS.rglob("*.txt"))
            if tp not in failed and not (OUT / tp.relative_to(TRANSCRIPTS)).exists()]


def preview():
    todo = pending()
    lines = [f"{TRANSCRIPTS}  ->  {OUT}",
             f"{len(todo)} transcripts still need their audio analysed."]
    missing = sum(1 for tp in todo if not find_source(read_source(tp) or "").is_file())
    if missing:
        lines.append(f"WARNING: {missing} of them point at footage that isn't reachable right now "
                     "(drive unplugged?). Those will fail and be retried next time.")
    return "\n".join(lines), len(todo)


def read_source(tp):
    with open(tp, encoding="utf-8") as fh:
        first = fh.readline().strip()
    return first[len("# source:"):].strip() if first.startswith("# source:") else None


def run_pass(failed):
    todo = pending(failed)
    ok = 0
    for tp in tqdm(todo, unit="file"):
        rel = tp.relative_to(TRANSCRIPTS)
        try:
            analyse(tp, OUT / rel)
            ok += 1
        except Exception as e:
            failed.add(tp)
            tqdm.write(f"FAILED {rel} - {e}")
    if todo:
        write_summary()
    return len(todo), ok


def run(watch=WATCH):
    """Analyse every transcript not done yet. Returns dict(done, failed)."""
    OUT.mkdir(parents=True, exist_ok=True)
    failed, done = set(), 0
    if not watch:
        done += run_pass(failed)[1]
        return dict(done=done, failed=len(failed))
    idle_since = time.time()
    try:
        while True:
            n, ok = run_pass(failed)
            done += ok
            if n:
                idle_since = time.time()
            elif time.time() - idle_since > IDLE_EXIT_MIN * 60:
                print("Nothing new for a while, stopping.")
                break
            else:
                print("Waiting for new transcripts...", end="\r")
                time.sleep(CHECK_EVERY_S)
    except KeyboardInterrupt:
        print("\nStopped by you.")
        write_summary()
    return dict(done=done, failed=len(failed))


if __name__ == "__main__":
    run()
