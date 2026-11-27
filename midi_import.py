"""Turn a standard MIDI file into the note chart the practice game reads.

Chart format (same as transcribe.py, plus extras a real MIDI file can provide):
    notes:  [{t, d, p, v, part}]   onset s, duration s, pitch, velocity, part id
    parts:  [{id, name, count, avg}]  one per track (type 1) or channel (type 0)
    hands:  {"right": id, "left": id} when exactly two parts have notes
    beats:  [t, ...]   every beat, in seconds
    bars:   [t, ...]   every bar start, in seconds
"""
import mido

DRUM_CHANNEL = 9


def midi_to_chart(path: str) -> dict:
    mid = mido.MidiFile(path)
    tpb = mid.ticks_per_beat
    if mid.type == 2:
        raise ValueError("MIDI type 2 (independent sequences) is not supported")

    # merge all tracks into one timeline of (tick, track, message)
    events = []
    for ti, track in enumerate(mid.tracks):
        tick = 0
        for msg in track:
            tick += msg.time
            events.append((tick, ti, msg))
    events.sort(key=lambda e: e[0])

    tempo, last_tick, sec = 500000, 0, 0.0
    tempo_map = [(0, 0.0, tempo)]        # (tick, seconds, tempo) at each tempo change
    sigs = [(0, 4, 4)]                   # (tick, numerator, denominator)
    names: dict[int, str] = {}
    active: dict[tuple, tuple] = {}
    notes = []
    end_tick = 0

    def close(key, at):
        start, vel, part = active.pop(key)
        notes.append({"t": start, "d": max(0.03, at - start), "p": key[1], "v": vel, "part": part})

    for tick, ti, msg in events:
        sec += mido.tick2second(tick - last_tick, tpb, tempo)
        last_tick = tick
        end_tick = max(end_tick, tick)
        if msg.type == "set_tempo":
            tempo = msg.tempo
            if tempo_map[-1][0] == tick:
                tempo_map[-1] = (tick, sec, tempo)
            else:
                tempo_map.append((tick, sec, tempo))
        elif msg.type == "time_signature":
            if sigs[-1][0] == tick:
                sigs[-1] = (tick, msg.numerator, msg.denominator)
            else:
                sigs.append((tick, msg.numerator, msg.denominator))
        elif msg.type == "track_name" and msg.name.strip():
            names.setdefault(ti, msg.name.strip())
        elif msg.type in ("note_on", "note_off") and msg.channel != DRUM_CHANNEL:
            part = ti if mid.type == 1 else msg.channel
            key = (msg.channel, msg.note, part)
            if key in active:  # a note-off, or a repeated note-on that ends the previous one
                close(key, sec)
            if msg.type == "note_on" and msg.velocity > 0:
                active[key] = (sec, msg.velocity, part)
    for key in list(active):
        close(key, sec)

    if not notes:
        raise ValueError("No playable notes found in this MIDI file")
    notes.sort(key=lambda n: (n["t"], n["p"]))

    def tick_to_sec(t: int) -> float:
        base = tempo_map[0]
        for entry in tempo_map:
            if entry[0] <= t:
                base = entry
            else:
                break
        return base[1] + mido.tick2second(t - base[0], tpb, base[2])

    # beats and bars from the time-signature map
    beats, bars = [], []
    for i, (start, num, den) in enumerate(sigs):
        stop = sigs[i + 1][0] if i + 1 < len(sigs) else end_tick + tpb
        beat_ticks = max(1, int(tpb * 4 / den))
        n = 0
        for t in range(start, stop, beat_ticks):
            s = tick_to_sec(t)
            beats.append(round(s, 4))
            if n % num == 0:
                bars.append(round(s, 4))
            n += 1

    # parts (tracks or channels) and a guess at which hand each one is
    parts = {}
    for n in notes:
        p = parts.setdefault(n["part"], {"id": n["part"], "count": 0, "sum": 0})
        p["count"] += 1
        p["sum"] += n["p"]
    part_list = []
    for pid, p in sorted(parts.items()):
        label = names.get(pid) if mid.type == 1 else f"Channel {pid + 1}"
        part_list.append({"id": pid, "name": label or f"Track {pid}", "count": p["count"], "avg": round(p["sum"] / p["count"], 1)})
    hands = None
    if len(part_list) == 2:
        hi, lo = sorted(part_list, key=lambda p: -p["avg"])
        hands = {"right": hi["id"], "left": lo["id"]}

    duration = max(n["t"] + n["d"] for n in notes) + 1.0
    for n in notes:
        n["t"], n["d"] = round(n["t"], 4), round(n["d"], 4)
    return {
        "duration": round(duration, 3),
        "notes": notes,
        "pedals": [],
        "parts": part_list,
        "hands": hands,
        "beats": [b for b in beats if b <= duration],
        "bars": [b for b in bars if b <= duration],
        "source": "midi",
    }
