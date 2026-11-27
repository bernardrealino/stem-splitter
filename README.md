# Stem Splitter

Made by **Bernard Realino**. If this helps you practise, you can support it on [Saweria](https://saweria.co/bernardrealino).

Web app that splits a song into stems (vocals, drums, bass, other, optionally guitar and piano) with Meta's open-source **Demucs** model.

## Setup

Requires Python 3.10+ and [ffmpeg](https://ffmpeg.org/download.html) on your PATH.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# NVIDIA GPU (much faster): install the CUDA build of PyTorch first, see https://pytorch.org/get-started/locally/
# CPU only is fine too, just slower.
pip install -r requirements.txt

uvicorn main:app --host 0.0.0.0 --port 8000
```

Open http://localhost:8000. From a phone or iPad on the same Wi-Fi, use `http://<your-pc-ip>:8000`.

The first separation downloads the model weights (~80 MB, ~320 MB for the "best quality" model). After that it works offline.

## Features

- Drag and drop upload (MP3, WAV, FLAC, M4A, OGG, up to 200 MB)
- Models: Balanced (`htdemucs`), Best quality (`htdemucs_ft`), 6 stems (`htdemucs_6s`)
- Two-stem modes (vocals + instrumental, etc.)
- Live progress, one song at a time (queued)
- Synced multitrack player with waveforms, mute / solo / volume per stem, click to seek
- Download single stems, all stems as ZIP, or your current mix as WAV (e.g. karaoke)
- Jobs and files auto-delete after 1 hour
- Piano → MIDI: transcribe a stem with ByteDance's piano transcription model, preview it as a scrolling piano roll synced to the stems, hear it with a built-in synth, download the `.mid`. Use the "6 stems" model for a dedicated piano stem. The first run downloads the model (~165 MB) to `~/piano_transcription_inference_data/`.

## Practice mode (MIDI keyboard)

After converting a song to MIDI, click **Practice with keyboard** (or **Practice** in the song list). Songs with MIDI are kept until you delete them.

- Open it at `http://localhost:8000` in **Chrome or Edge** on the PC the keyboard is plugged into. Web MIDI doesn't work in Safari, or over the LAN IP (`http://192.168...`) because that isn't a secure context.
- Connect the keyboard by USB (DGX-650: the **USB TO HOST** port). Allow MIDI access when the browser asks. Close other apps that use the keyboard, since Windows lets only one app use it at a time.
- **Calibrate** once: tap along to the clicks so the game can correct for audio and MIDI delay.
- **Play**: falling notes, scored Perfect (±35 ms) / Good (±80 ms) / Miss, with combo and average early/late timing.
- **Wait for me**: the song pauses at each note or chord until you play it.
- **Hands**: practise right or left hand only (split point adjustable). **Loop A/B** repeats a section and shows accuracy per pass.
- Backing = all other stems; Guide piano = the piano stem at low volume.
- No keyboard? Computer keys A W S E D F T G Y H U J K play one octave (Z/X shift octave).

### Practice-only: import a MIDI file

Drop a `.mid` file on the home page and it opens straight in the practice game, with no audio and no AI processing. With a MIDI file you also get:

- Hands taken from the tracks (when the file has two), bar lines and numbers, and an optional metronome.
- A synth that plays the part you're not practising (Settings → Synth plays → Other part). Parts can be hidden in Settings.
- Speed from 50% to 100%, plus **Auto ↑**, which goes 5% faster after every loop pass at 90% or better.
- Results with a grade (S–D), stars, a "where the mistakes were" timeline and **Practise this part** (loops your worst bars). Best grades show in the song list.

## Speed guide

| Hardware | ~4 min song, Balanced model |
|---|---|
| NVIDIA GPU | 10-30 seconds |
| Apple Silicon | 1-2 minutes |
| Modern CPU | 3-8 minutes |

## Files

- `main.py`: FastAPI backend, runs Demucs as a subprocess and parses its progress
- `midi_import.py`: `.mid` → note chart with parts, hands, beats and bars
- `transcribe.py`: piano audio → `.mid` + note-chart JSON (`{t, d, p, v}` per note), run by `main.py` as a subprocess
- `static/index.html`: splitter, stem player, piano roll, practice library, no build step
- `static/play.html`: the practice game (Web MIDI, falling notes, scoring, calibration)
- `static/icons.svg`: [Lucide](https://lucide.dev) icons (ISC License)
