# Kennel Noise Monitor

Long-term acoustic logger for gathering evidence of noise from a nearby
dog boarding kennels, designed around the ANC ProPG *"Guidance for the
Assessment and Management of Noise from Dog Kennels"* methodology and the
evidence needs of UK statutory nuisance investigations (EPA 1990 s.79).

It runs unattended on a Mac mini with a calibrated measurement microphone
(Dayton EMM-6 via a Focusrite Scarlett Solo), logging ProPG-comparable
metrics continuously for weeks, detecting bark events with hashed audio
clips as evidence, and serving a local web dashboard.

**Honesty note:** this chain is not an IEC 61672 Class 1 instrument. Its
purpose is indicative, well-documented, internally consistent evidence —
enough to demonstrate a pattern and trigger formal action (EHO visits with
Class 1 kit, licensing review, planning enforcement), not to replace a
consultant's compliant assessment. Every export should say so.

## Features

- **Metrics** — per-second LAeq / LAFmax / LAFmin / LCpeak; clock-aligned
  15-minute intervals with LAeq, LAFmax, LA90/LA50/LA10 (from a 125 Hz LAF
  histogram); per-second octave-band Leq 63 Hz–8 kHz. A/C weightings are
  designed from the IEC 61672-1 pole/zero definitions and unit-tested
  against the standard's nominal values.
- **Calibration workflow** — guided 94 dB @ 1 kHz calibrator procedure,
  offset history, drift warnings (>0.5 dB), calibration age warnings.
- **Bark events** — rolling-background trigger (live LA90 proxy that
  barking cannot inflate), optional bark-band spectral gate, per-event
  LAFmax/LAeq/duration/background and bark-band ratio, merged bouts.
- **Audio evidence** — SHA-256-hashed FLAC clips with pre/post-roll per
  event; rolling raw-audio ring buffer (default 48 h) with retrospective
  clip extraction; privacy redaction; retention pruning.
- **Context** — Open-Meteo weather polling with automatic wind/rain
  exclusion flags; timestamped diary entries (retrospective allowed, entry
  time preserved); free-form event tags.
- **Dashboard** — live meter, day timeline with events overlaid, 28-day
  hour×date barking heat-map, event review with in-browser playback,
  tagging, redaction, diary; plus a minimal dark mobile page (`/m`) with
  one-tap preset notes for bedside use.
- **Labelling game** (`/label`) — mobile one-clip-at-a-time tag tool with
  progress bar, streaks and milestones, built for crowdsourcing labels
  from family members. Selection is active-learning weighted: ~50% the
  classifier's most uncertain clips (bark_score nearest 0.5), ~25% the
  loudest unlabelled, ~25% random; a clip served to one person is held
  back for 5 minutes so several people can label concurrently. Labels
  land as ordinary event tags and feed threshold tuning.
- **Classification** — offline YAMNet scoring of event clips
  (`knm classify`), bark auto-tagging above a configurable threshold.
- **Robustness** — auto-restart with gap logging on device loss, crash
  recovery (`rebuild-intervals`), WAL SQLite safe for concurrent
  logger/dashboard use, launchd template for run-at-boot.

## Install (Mac mini)

```bash
git clone <this repo> && cd kennel-noise-monitor
python3 -m venv .venv && source .venv/bin/activate
pip install -e .                    # installs the `knm` command
# optional extras:
pip install -e ".[dev]"             # pytest
pip install -e ".[classify]"        # tflite runtime for knm classify

mkdir -p ~/.knm && cp config.example.yaml ~/.knm/config.yaml
knm devices                         # find the Scarlett, set it in config
```

macOS will prompt for microphone permission on first capture — grant it
(System Settings → Privacy & Security → Microphone). Prevent sleep
(System Settings → Energy, or run `caffeinate -s`).

All runtime data lives outside the repo in `~/.knm/` by default: the
SQLite database, evidence clips, ring-buffer audio, models, `live.json`,
and your local config. If you prefer repo-local data, point the paths in
config at `./data/` — it's gitignored.

### Microphone calibration file

The EMM-6 ships with a per-serial frequency-response file (header
`*1000Hz <sensitivity>`, then `freq<TAB>deviation_dB` lines). Put it at
`~/.knm/mic-cal/<serial>.txt` and reference it in config:

```yaml
mic_cal:
  file: ~/.knm/mic-cal/28275.txt
```

The logger builds a linear-phase inverse FIR from it and applies it to
all metrics (broadband and octave bands). It is anchored to exactly 0 dB
at 1 kHz, so the 94 dB acoustic-calibrator offset remains valid. The
file is **deliberately not committed** — it describes one physical mic;
a copy can live in the repo's gitignored `data/mic-cal/` for backup.
If the configured file is missing the logger warns and runs
uncompensated (recorded in the audit log either way).

### Hardware setup

- Scarlett: 48 V phantom ON, "Air" off, 48 kHz in Audio MIDI Setup.
- Set gain so loud nearby barks keep ≥10 dB headroom (watch LCpeak),
  **mark the knob and never move it after calibrating** — any change
  invalidates the calibration offset.
- Calibrator: snug fit on the EMM-6 (O-ring/PTFE tape if loose); 94 dB
  setting for calibration, 114 dB occasionally to confirm linearity.
- Outdoors: foam + furry windshield minimum; the EMM-6 is not
  weatherproof — shelter it or accept fair-weather deployments (wet/windy
  intervals are auto-flagged excluded regardless).

## Workflow

```bash
knm session start --position garden-boundary \
    --description "bottom of garden, line of sight to kennels" \
    --height 1.4 --protection "foam + furry windshield" \
    --gain-note "Scarlett gain at mark"

knm calibrate --ref 94 --serial <calibrator serial>   # before AND after
knm run                                               # Ctrl-C to stop

knm status                    # from another terminal
knm dashboard                 # http://127.0.0.1:8321
knm dashboard --host 0.0.0.0  # LAN (no auth — trusted networks only)
                              # mobile quick-note page at /m
                              # labelling game at /label

knm session end
knm export --what intervals --out intervals.csv       # also: seconds,
                              # events, tags, weather, diary, gaps, ...
```

After a crash or power cut: `knm rebuild-intervals` (reconstructs missing
15-min rows from 1-s data, flagged `rebuilt=1`).

More commands: `knm events`, `knm diary add|list`, `knm clip --from --to`
(extract from ring buffer, hashed), `knm redact --event N`, `knm prune`,
`knm weather now|backfill`, `knm classify`. All support `--help`.

### Test without hardware

```bash
knm session start --position test
knm run --source synthetic --duration 60 --allow-uncalibrated
pytest tests/            # or: python tests/run_tests.py (no pytest needed)
```

### Run at boot

Edit `launchd/com.kennelnoise.logger.plist` (set `WorkingDirectory` and
the venv python path), then:

```bash
cp launchd/com.kennelnoise.logger.plist ~/Library/LaunchAgents/
launchctl load ~/Library/LaunchAgents/com.kennelnoise.logger.plist
```

## Bark classification

`knm classify` scores each event clip with YAMNet (AudioSet) and writes a
0–1 `bark_score`; `--auto-tag` tags events ≥ threshold as `bark`. One-off
model download (TF Hub's old direct URLs are gone — models moved to
Kaggle, which allows anonymous downloads of public models via kagglehub):

```bash
pip install kagglehub
knm fetch-model     # downloads yamnet.tflite (via Kaggle) + class map
                    # (GitHub) into the paths set in config
```

Manual fallback if kagglehub is unavailable: download the "TFLite ·
classification-tflite" variant from
https://www.kaggle.com/models/google/yamnet (browser, free account),
save it as `~/.knm/models/yamnet.tflite`, and fetch the class map from
https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv
to `~/.knm/models/yamnet_class_map.csv`.

Classification is offline, never in the capture path.

**Co-tagging & peak attribution**: alongside the bark score, each clip
is scored for other sources (bird, aircraft, wind, vehicle, person,
rain); sources above `classifier.cotag_threshold` are added as tags, so
"bark + aircraft" events are visible and filterable. The classifier also
attributes the *loudest frame* of each clip to a source
(`events.peak_class`). This drives conservatism where it matters: the
report's night ≥55/≥60 dB counts only include events whose loudest
moment was attributed to dog vocalisation (or verified by a listener),
and the loudest-events appendix flags in red any event whose peak was
another source — pre-empting the "that was actually a plane" rebuttal.
On-time and LAeq figures still include such events, since barking is
genuinely present in them.

**Tuning workflow:** hand-tag a few dozen real events in the dashboard
(bark / person / vehicle / …), run `knm classify`, then compare
`bark_score` and `bark_band_ratio` against your tags (`knm export`).
Set `classifier.threshold` accordingly, and only then consider enabling
the detector's spectral gate (`events.band_gate_enabled`, with
`min_bark_band_ratio` just below what real barks show).

## Configuration

Copy `config.example.yaml` to `~/.knm/config.yaml` and edit; every
section is commented. Detection defaults (background +10 dB trigger,
40 dB SPL absolute floor) are starting points to review after the first
calibrated deployment. Note the absolute floor is calibrated dB SPL — an
uncalibrated run detects nothing unless you lower it.

## Data model (SQLite, `~/.knm/knm.sqlite`)

`seconds` (1-s metrics) · `second_bands` (octave Leq) · `intervals`
(15-min aggregates, ProPG-comparable) · `events` (+ `bark_band_ratio`,
`bark_score`, clip path/hash, redaction) · `tags` / `event_tags` ·
`sessions` · `calibrations` (offset + drift history) · `gaps` · `weather`
(with exclusion flags) · `diary` · `events_log` (audit trail).

Intervals align to Europe/London quarter-hours; timestamps are stored UTC.
Assessment periods follow ProPG: day 07:00–19:00, evening 19:00–23:00,
night 23:00–07:00.

**Storage**: the ring buffer dominates (~8–17 GB per 48 h FLAC); metrics
and clips are small. Size `ring.retention_hours` to your disk.

## Repository layout

```
knm/            package: dsp, capture, engine, events, ring, weather,
                storage, aggregate, calibration, classify, dashboard, cli
knm/static/     dashboard UI (index.html) and mobile quick-note page
tests/          test suite (pytest, or run_tests.py without pytest)
launchd/        run-at-boot template
config.example.yaml
```

## Household dog (Luna)

Your own dog's barks are picked up too — typically much louder than the
kennels because she's nearer the mic. Configure:

```yaml
own_dog:
  tag: luna
  suggest_lafmax_db: null   # auto: 10th percentile of luna-tagged events
```

Then: events tagged `luna` are **excluded from all kennel-noise
analysis** — the report (with the exclusion stated explicitly, which
strengthens credibility), `knm tune` (set aside from both classes: she's
acoustically a bark, so counting her as a negative would poison the
classifier tuning), dashboard day/heat-map aggregates, and
`classify --auto-tag` (never tags her events as `bark`). The dashboard
shows a "Possible own-dog events" card listing unusually loud untagged
events with one-tap "it's luna" / "kennels bark" buttons, and the
labelling game flags suspiciously loud clips with a hint. The suggestion
threshold derives automatically from events you've already tagged.

## Analysis & reporting

```bash
knm tune --days 30              # compare bark_score / band ratio against
                                # human tags; recommends thresholds
knm report --days 7 --out report.html
knm report --from 2026-07-01 --to 2026-07-14 --out fortnight.html
```

`knm report` writes a self-contained HTML evidence document (open in a
browser, Print → Save as PDF): instrumentation & calibration history,
daily summaries with SVG charts (daily on-time; mean on-time by hour vs
the ProPG 10 min/hour indicator), assessment by ProPG period
(day/evening/night backgrounds, on-time-corrected bark levels and
exceedance over LA90 with the DVL character-penalty worksheet), night
LAFmax counts vs the WHO-based 55/60 dB criteria, diary entries
correlated with measured events (±10 min), and an appendix of the 25
loudest events with clip SHA-256 hashes. Every report carries an
up-front statement that the chain is not Class 1 and the document is
indicative evidence, not a compliant assessment.

## Roadmap

Remaining: Phase 5 hardening (30-day soak, Class 1 side-by-side
validation). See `kennel-noise-monitor-requirements.md` (kept alongside
this repo) for the full specification.
