r"""Step 3: collate per-recording transcripts into one file per show.
Does both collations in one go:
  ANALYSED     -> COLLATED_PEAKS  (with reactions; this is what step 4 reads)
  TRANSCRIPTS  -> COLLATED_PLAIN  (plain text, for reading)
Each gets its own summary CSV. Run on its own, or through run_pipeline.py.
"""
import re, csv, json
from pathlib import Path, PureWindowsPath
from collections import defaultdict
import av
from tqdm import tqdm
from pipeline_config import (TRANSCRIPTS, ANALYSED, COLLATED_PLAIN, COLLATED_PEAKS,
                             find_source, drop_obs_twins)

# ---------------- SETTINGS ----------------
# (input folder, output folder, summary CSV name)
JOBS = [(ANALYSED, COLLATED_PEAKS, "shows_summary_collated.csv"),
        (TRANSCRIPTS, COLLATED_PLAIN, "shows_summary_collated.csv")]
PROJECT_RE = re.compile(r"^\d{4}-\d{2}-\d{2}-.+")   # YYYY-MM-DD-ProjectName-Info
SORT_BY = "name"        # "name" = natural filename order, "mtime" = file modified time
REBUILD_ALL = False     # False = only rebuild shows whose transcripts changed
TOP_N = 10
COLLATE_VERSION = 2     # bump when collation changes, so existing show files get rebuilt
                        # 2 = OBS .mkv/.mp4 twins of one recording are no longer joined
# ------------------------------------------

LINE_RE = re.compile(r"^\[(\d+):(\d{2})\]\s?(.*)$")
MARK_RE = re.compile(r"^>>> \[(\d+):(\d{2})\] (.*) <<<$")
EVENT_RE = re.compile(r"^(REACTION|LOUD-SPEECH\?) ([\d.]+)s, \+([\d.]+) dB avg, "
                      r"peak \+([\d.]+) dB, score (\d+)(?: \| guess (\w+) ([\d.]+))?")
AUDIO_EXT = {".wav", ".mp3"}


def fmt(t):
    return f"{int(t // 60):02d}:{int(t % 60):02d}"


def nat(s):
    return [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", s)]


def safe(name):
    return re.sub(r'[<>:"/\\|?*]', "_", name).strip() or "unnamed"


def read_source(path):
    with open(path, encoding="utf-8") as fh:
        first = fh.readline().strip()
    return first[len("# source:"):].strip() if first.startswith("# source:") else None


def project_of(src):
    """Outermost folder in the path that looks like YYYY-MM-DD-Name..."""
    p = PureWindowsPath(src)
    for i, part in enumerate(p.parts[:-1]):
        if PROJECT_RE.match(part):
            return PureWindowsPath(*p.parts[:i + 1]), True
    return p.parent, False


def rel_name(src, proj):
    try:
        return str(PureWindowsPath(src).relative_to(proj))
    except ValueError:
        return PureWindowsPath(src).name


def parse_file(path):
    stats, items = None, []
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            raw = raw.rstrip("\n")
            if raw.startswith("# STATS:"):
                try:
                    stats = json.loads(raw[len("# STATS:"):])
                except ValueError:
                    pass
            elif raw.startswith("#") or not raw.strip():
                continue
            else:
                m = MARK_RE.match(raw)
                if m:
                    e = EVENT_RE.match(m.group(3))
                    if e:
                        items.append(dict(
                            kind="mark", t=int(m.group(1)) * 60 + int(m.group(2)),
                            text=m.group(3),
                            ev=dict(kind=e.group(1), dur=float(e.group(2)),
                                    mean=float(e.group(3)), peak=float(e.group(4)),
                                    score=int(e.group(5)), guess=e.group(6) or "")))
                    continue
                m = LINE_RE.match(raw)
                if m:
                    items.append(dict(kind="line",
                                      t=int(m.group(1)) * 60 + int(m.group(2)),
                                      text=m.group(3)))
    return stats, items


def media_duration(src):
    try:
        p = find_source(src)
        if not p.exists():
            return None
        with av.open(str(p)) as c:
            if c.duration:
                return c.duration / getattr(av, "time_base", 1_000_000)
            for s in c.streams.audio:
                if s.duration and s.time_base:
                    return float(s.duration * s.time_base)
    except Exception:
        return None
    return None


def file_duration(src, stats, items):
    d = media_duration(src)
    if d:
        return d, False
    if stats and stats.get("duration_min"):
        return stats["duration_min"] * 60, True
    return max((i["t"] for i in items), default=0) + 5.0, True


def build(group, proj, out_path):
    warns = []
    entries = []
    for g in group:
        stats, items = parse_file(g["tp"])
        entries.append(dict(src=g["src"], stats=stats, items=items,
                            rel=rel_name(g["src"], proj)))
    entries.sort(key=lambda e: nat(e["rel"]))
    if SORT_BY == "mtime":
        try:
            entries.sort(key=lambda e: (find_source(e["src"]).stat().st_mtime, nat(e["rel"])))
        except OSError:
            warns.append(f"{proj.name}: mtime sort needs the source drive connected, used name order")

    offset = 0.0
    for e in entries:
        e["dur"], e["est"] = file_duration(e["src"], e["stats"], e["items"])
        e["offset"] = offset
        offset += e["dur"]
    total = max(offset, 1.0)
    mins = total / 60

    body, events, words = [], [], 0
    for n, e in enumerate(entries, 1):
        label = "File Start" if n == 1 else "File Break"
        note = " | duration estimated" if e["est"] else ""
        if n > 1:
            body.append("")
        body.append(f"#{label} = {e['rel']} | file {n} of {len(entries)} | "
                    f"starts at show {fmt(e['offset'])}{note}")
        body.append("")
        for it in e["items"]:
            st = e["offset"] + it["t"]
            tc = f"[{fmt(st)}|{fmt(it['t'])}]"
            if it["kind"] == "mark":
                body.append(f">>> {tc} {it['text']} <<<")
                events.append(dict(st=st, ft=it["t"], file=e["rel"], **it["ev"]))
            else:
                body.append(f"{tc} {it['text']}")
                words += len(it["text"].split())

    has_analysis = any(e["stats"] for e in entries)
    react = [x for x in events if x["kind"] == "REACTION"]
    stats = dict(project=proj.name, files=len(entries), duration_min=round(mins, 1))
    med = None
    if has_analysis:
        w = [(e["stats"]["median_db"], e["dur"]) for e in entries
             if e["stats"] and e["stats"].get("median_db") is not None]
        if w:
            med = sum(m * d for m, d in w) / sum(d for _, d in w)
        stats.update(
            reactions=len(react),
            loud_speech=len(events) - len(react),
            reactions_per_min=round(len(react) / mins, 2),
            reaction_pct=round(100 * sum(x["dur"] for x in react) / total, 1),
            strong=sum(1 for x in react if x["mean"] >= 10 and x["dur"] >= 2),
            laugh=sum(1 for x in react if x.get("guess") == "LAUGH"),
            applause=sum(1 for x in react if x.get("guess") == "APPLAUSE"),
            boo=sum(1 for x in react if x.get("guess") == "BOO"),
            avg_rise_db=round(sum(x["mean"] for x in react) / len(react), 1) if react else 0,
            show_score=round(sum(x["score"] for x in react) / mins, 2),
            median_db=round(med, 1) if med is not None else None)
    stats["words_per_min"] = round(words / mins)

    flags = []
    if med is not None and med < -55:
        flags.append("QUIET_TRACK")
    if stats["words_per_min"] < 30:
        flags.append("SPARSE_TRANSCRIPT")
    if has_analysis and not react:
        flags.append("NO_REACTIONS_FOUND")
    if any(e["est"] for e in entries):
        flags.append("DURATION_ESTIMATED")
        warns.append(f"{proj.name}: some file durations estimated (source drive not connected?)")
    kinds = {Path(e["src"]).suffix.lower() in AUDIO_EXT for e in entries}
    if len(kinds) == 2:
        flags.append("MIXED_AUDIO_VIDEO")
        warns.append(f"{proj.name}: mixes audio and video sources, may double-count the same show")
    stats["flags"] = ",".join(flags) or "OK"

    head = [f"# project: {proj.name}",
            f"# source: {proj}",
            f"# STATS: {json.dumps(stats)}",
            f"# collate_version: {COLLATE_VERSION}",
            f"# FILES ({len(entries)}), in order:"]
    for n, e in enumerate(entries, 1):
        head.append(f"#  {n}. {e['rel']}  starts {fmt(e['offset'])}  "
                    f"length {fmt(e['dur'])}{' (est.)' if e['est'] else ''}")
    if react:
        head.append("# TOP REACTIONS (strongest first) [show time|file time]:")
        for n, x in enumerate(sorted(react, key=lambda x: -x["score"])[:TOP_N], 1):
            head.append(f"#  {n}. [{fmt(x['st'])}|{fmt(x['ft'])}] {x['dur']:.1f}s, "
                        f"+{x['mean']:.1f} dB avg, in {x['file']}")
    head.append("# Timecodes are [show time|file time]. Show time runs across all files; "
                "file time restarts at each #File Break line.")
    head.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    tmp.write_text("\n".join(head + body) + "\n", encoding="utf-8")
    tmp.replace(out_path)
    return warns


BAD = {"MIXED_AUDIO_VIDEO", "SPARSE_TRANSCRIPT", "NO_REACTIONS_FOUND", "QUIET_TRACK"}


# The laugh/applause/boo split is an untuned guess from the frequency bands (see step 2
# settings), so the summary CSVs label those columns "_untuned" until it is calibrated.
UNTUNED = ("laugh", "applause", "boo", "laugh_per_min")


def mark_untuned(rows, cols):
    for r in rows:
        for k in UNTUNED:
            if k in r:
                r[k + "_untuned"] = r.pop(k)
    return [c + "_untuned" if c in UNTUNED else c for c in cols]


def write_summary(OUT, csv_name, paths):
    """Summary of the show files built from the current transcripts (old leftovers ignored)."""
    rows = []
    for p in sorted(paths):
        with open(p, encoding="utf-8") as fh:
            for _ in range(6):
                ln = fh.readline()
                if ln.startswith("# STATS:"):
                    s = json.loads(ln[len("# STATS:"):])
                    s["folder"] = p.parent.name if p.parent != OUT else ""
                    s["file"] = p.name
                    rows.append(s)
                    break
    if not rows:
        return
    for r in rows:
        dur = r.get("duration_min") or 0
        r["laugh_per_min"] = round((r.get("laugh") or 0) / dur, 2) if dur else 0
        dated = bool(re.match(r"^\d{4}-\d{2}-\d{2}", r["file"]))
        bad = set(str(r.get("flags", "")).split(",")) & BAD
        r["rank_group"] = 3 if (not dated or dur < 20) else (2 if bad else 1)
    rows.sort(key=lambda r: (r["rank_group"], -(r.get("show_score") or 0)))
    cols = ["folder", "file", "files", "show_score", "reactions_per_min", "reaction_pct",
            "strong", "reactions", "laugh", "applause", "boo", "loud_speech", "avg_rise_db", "duration_min",
            "words_per_min", "median_db", "flags", "rank_group", "laugh_per_min"]
    cols = mark_untuned(rows, cols)
    with open(OUT / csv_name, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"Summary: {OUT / csv_name} ({len(rows)} shows)")


def group_inputs(root):
    """{show key: [transcripts]} for one input folder, plus warnings and unmatched count."""
    groups, warnings, unmatched = defaultdict(list), [], 0
    if not root.exists():
        return groups, warnings, unmatched
    for tp in sorted(root.rglob("*.txt")):
        src = read_source(tp)
        if not src:
            warnings.append(f"no '# source:' line, skipped: {tp}")
            continue
        proj, matched = project_of(src)
        unmatched += 0 if matched else 1
        groups[str(proj).lower()].append(dict(tp=tp, root=root, src=src, proj=proj))
    # The same recording transcribed or analysed more than once (e.g. a copied/backup
    # folder): keep only the newest transcript of each source, never join it to itself.
    copies, copy_dirs = 0, set()
    for key, g in groups.items():
        newest = {}
        for x in g:
            k = str(x["src"]).lower()
            if k not in newest or x["tp"].stat().st_mtime > newest[k]["tp"].stat().st_mtime:
                newest[k] = x
        if len(newest) < len(g):
            keep = {id(x) for x in newest.values()}
            for x in g:
                if id(x) not in keep:
                    copies += 1
                    copy_dirs.add(x["tp"].relative_to(root).parts[0])
            groups[key] = [x for x in g if id(x) in keep]
    if copies:
        warnings.append(f"left out {copies} older duplicate transcripts of recordings that are "
                        f"also elsewhere in {root.name} (from: {', '.join(sorted(copy_dirs))}). "
                        "The newest copy of each recording was used.")
    twins = 0
    for key, g in groups.items():
        drop = drop_obs_twins([x["src"] for x in g])
        if drop:
            twins += len(drop)
            groups[key] = [x for x in g if x["src"] not in drop]
    if twins:
        warnings.append(f"left out {twins} .mkv transcripts that have a same-name .mp4 "
                        "(OBS remux leftovers of the same recording)")
    return groups, warnings, unmatched


def collated_version(path):
    try:
        with open(path, encoding="utf-8") as fh:
            for _ in range(6):
                ln = fh.readline()
                if ln.startswith("# collate_version:"):
                    return int(ln.split(":", 1)[1])
    except (OSError, ValueError):
        pass
    return 1


def targets(groups, OUT):
    """[(group, proj, out_path, needs_rebuild)] in a stable order."""
    used, out = set(), []
    for key in sorted(groups):
        g = groups[key]
        proj = g[0]["proj"]
        first = sorted(g, key=lambda x: str(x["tp"]))[0]
        parts = first["tp"].relative_to(first["root"]).parts
        out_dir = OUT / parts[0] if len(parts) > 1 else OUT
        base = safe(proj.name or (proj.drive.replace(":", "") + "_root"))
        name, n = base, 1
        while (out_dir, name.lower()) in used:
            n += 1
            name = f"{base}_{n}"
        used.add((out_dir, name.lower()))
        out_path = out_dir / f"{name}.txt"
        newest = max(x["tp"].stat().st_mtime for x in g)
        stale = (REBUILD_ALL or not out_path.exists() or out_path.stat().st_mtime < newest
                 or collated_version(out_path) != COLLATE_VERSION)
        out.append((g, proj, out_path, stale))
    return out


def leftovers(OUT, plan):
    """Show files in OUT that the current transcripts don't produce (e.g. from an old
    backup folder). They are ignored by the summary and step 4, but are worth moving out."""
    current = {t[2] for t in plan}
    old = [p for p in OUT.rglob("*.txt") if p not in current] if OUT.exists() else []
    if not old:
        return []
    dirs = sorted({str(p.parent.relative_to(OUT)) for p in old})
    return [f"{len(old)} old show files in {OUT} aren't made from the current transcripts and "
            f"are ignored (in: {', '.join(dirs)}). You can move them out of the way to tidy up."]


def current_outputs(src_dir=ANALYSED, OUT=COLLATED_PEAKS):
    """Paths of the show files the current transcripts produce. Step 4 uses this."""
    groups, _, _ = group_inputs(src_dir)
    return {t[2] for t in targets(groups, OUT)}


def preview():
    lines, total = [], 0
    for src_dir, out_dir, _ in JOBS:
        groups, warns, _ = group_inputs(src_dir)
        plan = targets(groups, out_dir)
        n = sum(1 for t in plan if t[3])
        total += n
        lines.append(f"{src_dir}  ->  {out_dir}: {n} of {len(groups)} shows to (re)build")
        lines += ["   NOTE: " + w for w in warns if not w.startswith("no '# source:'")]
        lines += ["   NOTE: " + w for w in leftovers(out_dir, plan)]
    return "\n".join(lines), total


def collate(src_dir, OUT, csv_name):
    OUT.mkdir(parents=True, exist_ok=True)
    groups, warnings, unmatched = group_inputs(src_dir)
    built = skipped = failed = 0
    print(f"\n{src_dir}  ->  {OUT}")
    plan = targets(groups, OUT)
    for g, proj, out_path, stale in tqdm(plan, unit="show"):
        if not stale:
            skipped += 1
            continue
        try:
            warnings += build(g, proj, out_path)
            built += 1
        except Exception as e:
            failed += 1
            warnings.append(f"FAILED {proj.name}: {e}")

    write_summary(OUT, csv_name, [t[2] for t in plan if t[2].exists()])
    for w in leftovers(OUT, plan):
        warnings.append(w)
    print(f"Built {built}, unchanged {skipped}, from {sum(len(v) for v in groups.values())} transcripts.")
    if unmatched:
        print(f"{unmatched} transcripts had no YYYY-MM-DD folder in their path and were grouped by parent folder.")
    for w in warnings[:30]:
        print("WARNING:", w)
    if len(warnings) > 30:
        print(f"... and {len(warnings) - 30} more warnings")
    return built, failed


def run():
    """Both collations. Returns dict(done, failed)."""
    done = failed = 0
    for src_dir, out_dir, csv_name in JOBS:
        b, f = collate(src_dir, out_dir, csv_name)
        done += b
        failed += f
    return dict(done=done, failed=failed)


if __name__ == "__main__":
    run()
