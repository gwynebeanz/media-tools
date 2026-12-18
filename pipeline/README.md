# Show analysis pipeline

Turns raw show footage into transcripts, audience-reaction analysis, one file per show,
and an AI "show card" per show, so you can pick which shows to edit and release.

## Run it

Double-click `run_pipeline.bat`, or in a terminal:

```
cd C:\Users\gwyne\Documents\GitHub\media-tools\pipeline
C:\whisper-env\Scripts\python.exe run_pipeline.py
```

One window walks through the four steps in order. Before each step it shows what it is
about to do (how many files, which shows) and waits for you:

- **Enter** runs the step
- **a** runs this step and every later step without asking again
- **s** skips the step
- **q** quits

It never moves or deletes anything. Every step only writes new files and skips work that
is already done, so you can stop at any time and pick up later. Each step that runs is
logged to `pipeline_log.csv` on the output drive.

| Step | Script | Reads | Writes |
|---|---|---|---|
| 1 Transcribe | `step1_transcribe.py` | footage (`SOURCE_ROOT`) | `Transcripts\` |
| 2 Analyse audio | `step2_analyse_audio.py` | `Transcripts\` + the footage | `Transcripts_Analysed\` |
| 3 Collate shows | `step3_collate.py` | both of the above | `Transcripts_Collated\PeakAnalysis\` and `\Transcripts\` |
| 4 Show cards | `step4_context_summary.py` | `Transcripts_Collated\PeakAnalysis\` | `Transcripts_Collated\ContextualSummary\` |

Step 4 needs the Ollama app running. It is as heavy on the PC as rendering, so before it
starts it asks **how many shows to do this run** (strongest shows first). It rests the GPU
between shows and between parts (adjustable in the settings menu), unloads the model when
it finishes, and **Ctrl+C** stops it cleanly: finished parts are kept and the next run
carries on from there.

OBS leaves an `.mkv` next to the remuxed `.mp4` of the same recording. Step 1 skips the
`.mkv` when the `.mp4` is there, and step 3 leaves out any older `.mkv` transcripts that
have an `.mp4` twin, so a show isn't counted twice.

In the summary CSVs, the laugh / applause / boo columns end in `_untuned`: that split is a
first guess from the frequency bands and hasn't been calibrated against real shows yet.
Use `reactions`, `show_score` and `strong` for ranking. Each script can still be run on its own.

## Settings

Press **s** at the first question to open the settings menu. From there you can:

- pick the **footage folder** and the **output folder** with a normal Windows folder picker
  (any folder, any drive)
- choose which shows get **show cards** in step 4: how many top shows, the shortest show
  length, only shows whose name contains certain text, and whether to redo existing cards

Your choices are saved in `pipeline_settings.json` next to the scripts, so they stick
between runs, and every change is written to `pipeline_log.csv`. You can also edit that
file in Notepad. Delete it to go back to the defaults. It isn't stored in GitHub, so
pulling updates never overwrites your choices.

If a transcript's `# source:` line points at a drive letter that has since changed
(say `G:\...` but the drive is now F:), the pipeline also looks for the same path on the
drive of the folders you chose.

To check everything lines up (folders, scripts, Ollama):

```
C:\whisper-env\Scripts\python.exe pipeline_config.py
```

Finer tuning (Whisper model, reaction thresholds, Ollama prompts) is still in the SETTINGS
block at the top of each step script. Those can move into the settings menu as they need
changing more often.
