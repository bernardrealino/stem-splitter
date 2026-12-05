"""Piano audio -> MIDI + note-chart JSON, using ByteDance's piano_transcription_inference.

Run by main.py as a subprocess:
    python transcribe.py <audio_in> <out.mid> <out.json>

Prints "PROGRESS <done> <total>" lines so the server can show a progress bar.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

MODEL_DIR = Path(os.environ.get("PIANO_MODEL_DIR") or Path.home() / "piano_transcription_inference_data")
CHECKPOINT = MODEL_DIR / "note_F1=0.9677_pedal_F1=0.9186.pth"
CHECKPOINT_URL = "https://zenodo.org/record/4034264/files/CRNN_note_F1%3D0.9677_pedal_F1%3D0.9186.pth?download=1"
MIN_CHECKPOINT_BYTES = 1.6e8
LEAD_IN = 0.5  # seconds of silence prepended before transcription


def say(*parts) -> None:
    print(*parts, flush=True)


def ensure_checkpoint() -> None:
    # The library downloads with `wget`, which Windows lacks, so fetch it here instead.
    if CHECKPOINT.exists() and CHECKPOINT.stat().st_size >= MIN_CHECKPOINT_BYTES:
        return
    import urllib.request

    say("STATUS Downloading piano model (~165 MB, first time only)...")
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    tmp = CHECKPOINT.with_suffix(".part")
    urllib.request.urlretrieve(CHECKPOINT_URL, tmp)
    tmp.replace(CHECKPOINT)


def main(audio_in: str, mid_out: str, json_out: str) -> None:
    ensure_checkpoint()

    import librosa
    from piano_transcription_inference import PianoTranscription, sample_rate
    from piano_transcription_inference.pytorch_utils import move_data_to_device
    from piano_transcription_inference.utilities import RegressionPostProcessor, write_events_to_midi

    say("STATUS Loading audio...")
    audio, _ = librosa.load(audio_in, sr=sample_rate, mono=True)
    duration = len(audio) / sample_rate
    # The model misses onsets in the very first frames, so lead in with silence and shift back later.
    audio = np.concatenate((np.zeros(int(LEAD_IN * sample_rate), dtype=audio.dtype), audio))

    say("STATUS Loading piano model...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # The checkpoint predates torch's weights_only default; it comes from the authors' Zenodo record.
    orig_load = torch.load
    torch.load = lambda *a, **k: orig_load(*a, **{**k, "weights_only": False})
    try:
        pt = PianoTranscription(device=torch.device(device), checkpoint_path=str(CHECKPOINT))
    finally:
        torch.load = orig_load
    model = pt.model
    model.eval()

    # Same steps as PianoTranscription.transcribe, but with our own forward loop for progress.
    x = audio[None, :]
    seg = pt.segment_samples
    pad = int(np.ceil(x.shape[1] / seg)) * seg - x.shape[1]
    x = np.concatenate((x, np.zeros((1, pad), dtype=x.dtype)), axis=1)
    segments = pt.enframe(x, seg)

    outputs: dict[str, list] = {}
    total = len(segments)
    say(f"PROGRESS 0 {total}")
    for i in range(total):
        batch = move_data_to_device(segments[i : i + 1], device)
        with torch.no_grad():
            out = model(batch)
        for k, v in out.items():
            outputs.setdefault(k, []).append(v.data.cpu().numpy())
        say(f"PROGRESS {i + 1} {total}")

    say("STATUS Building notes...")
    output_dict = {k: pt.deframe(np.concatenate(v, axis=0))[: x.shape[1] - pad] for k, v in outputs.items()}
    post = RegressionPostProcessor(
        pt.frames_per_second,
        classes_num=pt.classes_num,
        onset_threshold=pt.onset_threshold,
        offset_threshold=pt.offset_threshod,
        frame_threshold=pt.frame_threshold,
        pedal_offset_threshold=pt.pedal_offset_threshold,
    )
    notes, pedals = post.output_dict_to_midi_events(output_dict)

    def shift(events):
        out = []
        for e in events:
            on = max(0.0, float(e["onset_time"]) - LEAD_IN)
            off = min(duration, float(e["offset_time"]) - LEAD_IN)
            if on < duration:
                out.append({**e, "onset_time": on, "offset_time": max(off, on + 0.03)})
        return out

    notes, pedals = shift(notes), shift(pedals)
    write_events_to_midi(start_time=0, note_events=notes, pedal_events=pedals, midi_path=mid_out)

    chart = {
        "duration": round(duration, 3),
        "notes": sorted(
            (
                {
                    "t": round(float(n["onset_time"]), 4),
                    "d": round(float(n["offset_time"] - n["onset_time"]), 4),
                    "p": int(n["midi_note"]),
                    "v": int(n["velocity"]),
                }
                for n in notes
            ),
            key=lambda n: (n["t"], n["p"]),
        ),
        "pedals": [
            {"t": round(float(p["onset_time"]), 4), "d": round(float(p["offset_time"] - p["onset_time"]), 4)}
            for p in pedals
        ],
    }
    Path(json_out).write_text(json.dumps(chart), encoding="utf-8")
    say(f"DONE {len(chart['notes'])} notes")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit("usage: transcribe.py <audio_in> <out.mid> <out.json>")
    main(*sys.argv[1:])
