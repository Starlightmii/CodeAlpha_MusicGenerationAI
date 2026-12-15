"""Minimal Standard MIDI File writer (stdlib only) + WAV synthesis."""
import struct, wave
import numpy as np

def _vlq(n):
    """Variable-length quantity encoding used for MIDI delta times."""
    if n == 0:
        return b"\x00"
    out = []
    while n:
        out.append(n & 0x7F)
        n >>= 7
    out.reverse()
    for i in range(len(out) - 1):
        out[i] |= 0x80
    return bytes(out)

def write_midi(notes, path, ticks_per_beat=480, tempo_us=500000, velocity=90):
    """notes: list of MIDI note numbers, 0 = rest. One quarter-note step each.
    Writes a Format-0 MIDI file (single track, piano program 0)."""
    events = bytearray()
    events += _vlq(0) + b"\xff\x51\x03" + tempo_us.to_bytes(3, "big")   # set tempo
    events += _vlq(0) + b"\xc0\x00"                                     # program: acoustic grand
    pending_rest = 0
    for note in notes:
        if note == 0:
            pending_rest += ticks_per_beat
            continue
        events += _vlq(pending_rest) + bytes([0x90, note, velocity])    # note on
        events += _vlq(ticks_per_beat) + bytes([0x80, note, 0])         # note off
        pending_rest = 0
    events += _vlq(pending_rest) + b"\xff\x2f\x00"                      # end of track
    header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, ticks_per_beat)
    track = b"MTrk" + struct.pack(">I", len(events)) + bytes(events)
    with open(path, "wb") as f:
        f.write(header + track)
    return path

def synthesize_wav(notes, path, sample_rate=22050, seconds_per_note=0.35):
    """Render notes as sine + harmonics with an exponential-decay envelope."""
    n_per = int(sample_rate * seconds_per_note)
    t = np.arange(n_per) / sample_rate
    envelope = np.exp(-3.0 * t / seconds_per_note) * np.minimum(1.0, t / 0.01)
    audio = []
    for note in notes:
        if note == 0:
            audio.append(np.zeros(n_per))
            continue
        freq = 440.0 * 2 ** ((note - 69) / 12)
        tone = (np.sin(2 * np.pi * freq * t)
                + 0.5 * np.sin(2 * np.pi * 2 * freq * t)
                + 0.25 * np.sin(2 * np.pi * 3 * freq * t))
        audio.append(tone * envelope)
    signal = np.concatenate(audio) if audio else np.zeros(1)
    signal = signal / max(1e-9, np.max(np.abs(signal))) * 0.9
    pcm = (signal * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sample_rate)
        w.writeframes(pcm.tobytes())
    return len(pcm) / sample_rate
