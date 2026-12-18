r"""run_pipeline.py - the whole show analysis pipeline in one window.

    C:\whisper-env\Scripts\python.exe run_pipeline.py      (or double-click run_pipeline.bat)

Goes through the steps in order. Before each one it shows what it would do and asks.
Nothing is moved or deleted: every step only writes new files into the output folders,
and skips work that's already done, so it's always safe to stop and run it again later.
Every step that runs, and every settings change, is logged to pipeline_log.csv in the
output folder. Press "s" at the first question to pick folders and show-card choices.

  1  Transcribe        footage           -> Transcripts
  2  Analyse audio     Transcripts       -> Transcripts_Analysed
  3  Collate shows     both of the above -> Transcripts_Collated (one file per show)
  4  Show cards        PeakAnalysis      -> ContextualSummary (needs Ollama running)
"""
import csv, importlib, shutil, sys, time, traceback
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_config as cfg

STEPS = [(1, "Transcribe", "step1_transcribe"),
         (2, "Analyse audio", "step2_analyse_audio"),
         (3, "Collate shows", "step3_collate"),
         (4, "Show cards (Ollama)", "step4_context_summary")]


def log(step, name, planned, result, minutes, note=""):
    try:
        _log(step, name, planned, result, minutes, note)
    except OSError as e:
        print(f"   (couldn't write to the log at {cfg.LOG}: {e})")


def _log(step, name, planned, result, minutes, note):
    new = not cfg.LOG.exists()
    cfg.LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(cfg.LOG, "a", newline="", encoding="utf-8-sig" if new else "utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["when", "step", "name", "planned", "done", "failed", "minutes", "outcome"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), step, name, planned,
                    result.get("done", ""), result.get("failed", ""), round(minutes, 1), note])


def ask(prompt, allowed):
    while True:
        a = input(prompt).strip().lower()[:1]
        if a in allowed:
            return a
        print("   Please type one of:", ", ".join(repr(x) if x else "Enter" for x in allowed))


def header():
    c = cfg.CONTEXT_SETTINGS
    print("=" * 70)
    print(" SHOW ANALYSIS PIPELINE")
    print("=" * 70)
    for label, p in (("Footage", cfg.SOURCE_ROOT), ("Output", cfg.BASE)):
        if p.exists():
            free = shutil.disk_usage(p).free / 1e9
            print(f" {label:13} {p}  (drive '{cfg.drive_label(p)}', {free:.0f} GB free)")
        else:
            print(f" {label:13} {p}  NOT FOUND")
    print(f" Show cards    {describe_context(c)}")
    print(f" Log           {cfg.LOG}")
    print()
    for n, name, _ in STEPS:
        print(f"   {n}  {name}")
    print()


def describe_context(c):
    if c["only"]:
        who = "only shows matching " + ", ".join(c["only"])
    else:
        who = f"top {c['top_n_shows'] or 'all'} shows, at least {c['min_show_min']} min"
    return who + (", redo existing cards" if c["redo"] else "")


def pick_folder(title, current):
    """Windows folder picker. Falls back to typing a path if the picker can't open."""
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        chosen = filedialog.askdirectory(title=title, initialdir=str(current), mustexist=True)
        root.destroy()
        return chosen or None             # None = you pressed Cancel
    except Exception as e:
        print(f"   (folder picker unavailable: {e})")
        typed = input("   Type or paste the folder path (Enter = keep current): ").strip().strip('"')
        return typed or None


def settings_menu():
    """Change folders and show-card choices. Saved to pipeline_settings.json and logged."""
    global cfg
    s = cfg.load_settings()
    changes = []
    while True:
        f, c, o = s["folders"], s["context"], s["ollama"]
        print("\n SETTINGS (saved in pipeline_settings.json)")
        print(f"   1  Footage folder       {f['footage']}")
        print(f"   2  Output folder        {f['output']}")
        print(f"   3  Show cards: pick from the top N shows (0 = all) {c['top_n_shows']}")
        print(f"   4  Show cards: shortest show, minutes         {c['min_show_min']}")
        print(f"   5  Show cards: only these shows               {', '.join(c['only']) or '(all)'}")
        print(f"   6  Show cards: redo shows that have a card    {'yes' if c['redo'] else 'no'}")
        print(f"   7  Ollama: rest after each show, seconds      {o['pause_between_shows_s']}")
        print(f"   8  Ollama: rest after each part, seconds      {o['pause_between_parts_s']}")
        print(f"   9  Ollama: context size (8192, or 4096 = lighter) {o['num_ctx']}")
        a = ask("Change which? [1-9, Enter = done] ", ["", "1", "2", "3", "4", "5", "6", "7", "8", "9"])
        if a == "":
            break
        if a in "12":
            key = "footage" if a == "1" else "output"
            new = pick_folder(f"Choose the {key} folder", f[key])
            if not new:
                print("   Unchanged.")
                continue
            if not Path(new).is_dir():
                print(f"   {new} isn't a folder that exists right now. Unchanged.")
                continue
            new = str(Path(new))
            changes.append(f"{key} folder: {f[key]} -> {new}")
            f[key] = new
        elif a in "34":
            key = "top_n_shows" if a == "3" else "min_show_min"
            typed = input(f"   New value (now {c[key]}): ").strip()
            try:
                val = int(typed) if a == "3" else float(typed)
                if val < 0:
                    raise ValueError
            except ValueError:
                print("   Needs a number of 0 or more. Unchanged.")
                continue
            changes.append(f"{key}: {c[key]} -> {val}")
            c[key] = val
        elif a == "5":
            typed = input("   Part of the show names, comma-separated, e.g. 2025-02-04, RBB "
                          "(Enter = all shows): ").strip()
            val = [x.strip() for x in typed.split(",") if x.strip()]
            changes.append(f"only: {c['only']} -> {val}")
            c["only"] = val
        elif a in "789":
            key = {"7": "pause_between_shows_s", "8": "pause_between_parts_s", "9": "num_ctx"}[a]
            typed = input(f"   New value (now {o[key]}): ").strip()
            try:
                val = int(typed)
                if val < 0 or (a == "9" and val < 2048):
                    raise ValueError
            except ValueError:
                print("   Needs a whole number" + (" of 2048 or more." if a == "9" else " of 0 or more.")
                      + " Unchanged.")
                continue
            changes.append(f"{key}: {o[key]} -> {val}")
            o[key] = val
        elif a == "6":
            c["redo"] = not c["redo"]
            changes.append(f"redo: {not c['redo']} -> {c['redo']}")
    if changes:
        cfg.save_settings(s)
        cfg = importlib.reload(cfg)
        for ch in changes:
            log("settings", "changed", "", {}, 0, ch)
        print(f"Saved {len(changes)} change(s).\n")
        header()


def main():
    header()
    while True:
        a = ask("Start at which step? [Enter = 1, or 2/3/4, s = change settings, q = quit] ",
                ["", "1", "2", "3", "4", "s", "q"])
        if a != "s":
            break
        settings_menu()
    if a == "q":
        return
    if not cfg.BASE.exists():
        print("The output folder isn't there. Plug the drive in, or press s to choose another folder.")
        return
    start = int(a or 1)
    run_all = False

    for n, name, mod_name in STEPS:
        if n < start:
            continue
        print("\n" + "-" * 70)
        print(f" STEP {n}: {name}")
        print("-" * 70)
        try:
            mod = importlib.import_module(mod_name)
            text, planned = mod.preview()
        except Exception as e:
            print(f"Couldn't prepare this step: {e}")
            traceback.print_exc()
            log(n, name, "", {}, 0, f"preview error: {e}")
            if ask("[Enter = go on to the next step, q = quit] ", ["", "q"]) == "q":
                break
            continue
        print(text)
        if planned == 0:
            print("Nothing to do here, moving on.")
            log(n, name, 0, {}, 0, "nothing to do")
            continue
        if not run_all:
            a = ask("\n[Enter = run this step, a = run this and every step after without asking, "
                    "s = skip, q = quit] ", ["", "a", "s", "q"])
            if a == "q":
                break
            if a == "s":
                log(n, name, planned, {}, 0, "skipped by you")
                continue
            run_all = a == "a"
        t0 = time.time()
        try:
            result = mod.run() or {}
            outcome = "stopped by you" if result.get("stopped") else "finished"
        except KeyboardInterrupt:
            result, outcome = {}, "interrupted (Ctrl+C)"
            print("\nStopped by you.")
        except BaseException as e:      # SystemExit from config checks lands here too
            result, outcome = {}, f"error: {e}"
            traceback.print_exc()
        minutes = (time.time() - t0) / 60
        log(n, name, planned, result, minutes, outcome)
        print(f"\nStep {n} {outcome}: {result.get('done', 0)} done, {result.get('failed', 0)} failed, "
              f"{minutes:.0f} min.")
        if outcome != "finished":
            if ask("[Enter = carry on with the next step, q = quit] ", ["", "q"]) == "q":
                break
            run_all = False

    print("\nOutputs:")
    for label, p in (("transcripts", cfg.TRANSCRIPTS), ("analysed", cfg.ANALYSED),
                     ("collated shows", cfg.COLLATED_PEAKS), ("show cards", cfg.CONTEXT)):
        print(f"   {label:15} {p}")


if __name__ == "__main__":
    try:
        main()
    finally:
        input("\nPress Enter to close this window.")
