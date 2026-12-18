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

Step 4 needs the Ollama app running. Each script can still be run on its own.

## Settings

All folders live in `pipeline_config.py`. The drives are found by their **label**
(`F-EXT`), so it doesn't matter whether Windows mounts the drive as F: or G: today.
The letter after the label is only a fallback. Old transcripts that say `G:\...` in their
`# source:` line are still found if the drive comes back as a different letter.

To check everything lines up (drives, folders, Ollama):

```
C:\whisper-env\Scripts\python.exe pipeline_config.py
```

Per-step tuning (Whisper model, reaction thresholds, how many shows get cards) stays in
the SETTINGS block at the top of each step script.
