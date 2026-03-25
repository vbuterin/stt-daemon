#!/usr/bin/env python3
"""
Real-time Whisper Speech-to-Text Daemon

Implements the LocalAgreement algorithm from whisper-streaming (Maciej Pióro,
UFAL): each tick transcribes a window of audio; a word is committed to output
only when two consecutive transcriptions agree on it at the front of the
hypothesis. The audio buffer is trimmed to just after the last committed word
so the transcription window always starts from known-good ground.

State:
    chunks    : growing list of raw audio arrays, trimmed at commit boundary
    committed : list of committed {word, start, end} — final output
    buffer    : last tick's uncommitted hypothesis words

Each tick:
    audio     = concatenate(chunks)          # everything since last commit
    new_words = whisper(audio, offset)
    commit, buffer = local_agreement(buffer, new_words)
    committed += commit
    trim chunks to last committed time

Usage:
    python stt_daemon.py [--debug] [options]

Options:
    --model       tiny, base, small, medium, large  (default: tiny)
    --device      Input device index  (use --list-devices)
    --interval    Seconds between ticks  (default: 3.0)
    --language    Force language code, e.g. 'en'
    --blocksize   Sounddevice block size  (default: 4096)
    --gpu         Use CUDA for Whisper inference
    --debug       Print per-tick detail to stderr
    --list-devices

Dependencies:
    pip install faster-whisper sounddevice numpy torch silero-vad
"""

import argparse
import os
import signal
import sys
import threading
import time

import numpy as np
import torch

_hf_home = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".hf")
os.makedirs(_hf_home, exist_ok=True)
os.environ["HF_HOME"] = _hf_home
os.environ["XDG_CACHE_HOME"] = _hf_home

SAMPLE_RATE = 16_000
CHANNELS    = 1

Word = dict  # {"word": str, "start": float, "end": float}


# ── speech detection ──────────────────────────────────────────────────────────

_silero_model = None
_silero_lock  = threading.Lock()

def _get_silero():
    global _silero_model
    with _silero_lock:
        if _silero_model is None:
            model, utils = torch.hub.load(
                repo_or_dir="snakers4/silero-vad",
                model="silero_vad",
                force_reload=False,
                onnx=False,
                verbose=False,
            )
            _silero_model = (model, utils[0])
    return _silero_model

def has_speech(audio: np.ndarray) -> bool:
    if len(audio) < 512:
        return False
    model, get_ts = _get_silero()
    t = torch.from_numpy(audio.copy())
    return len(get_ts(t, model, sampling_rate=SAMPLE_RATE)) > 0


# ── local agreement ───────────────────────────────────────────────────────────

def norm(w: Word) -> str:
    return w["word"].strip().lower().rstrip(".,!?;:")

def local_agreement(buffer: list[Word], new: list[Word]) -> tuple[list[Word], list[Word]]:
    """
    Compare `buffer` (last tick's hypothesis) with `new` (this tick's
    hypothesis) and commit the longest common prefix.

    Returns (committed, next_buffer) where:
      - committed  : words both ticks agree on, from the front
      - next_buffer: new becomes the hypothesis for the next tick
    """
    committed = []
    i = 0
    while i < len(buffer) and i < len(new):
        if norm(buffer[i]) == norm(new[i]):
            committed.append(new[i])  # take new's timestamps (more recent)
            i += 1
        else:
            break
    return committed, new


# ── audio helpers ─────────────────────────────────────────────────────────────

def get_audio(chunks: list[np.ndarray]) -> tuple[np.ndarray, float]:
    """
    Concatenate all chunks. Returns (audio, 0.0) — offset is always 0
    because chunks are trimmed to start at the last commit boundary.
    The caller tracks the absolute committed_time separately.
    """
    if not chunks:
        return np.zeros(0, dtype=np.float32), 0.0
    return np.concatenate(chunks).astype(np.float32), 0.0


def trim_chunks(chunks: list[np.ndarray], keep_from_seconds: float) -> list[np.ndarray]:
    """
    Drop samples from the front of the chunk list up to `keep_from_seconds`
    into the concatenated audio, returning a new list.
    """
    if keep_from_seconds <= 0 or not chunks:
        return chunks
    keep_samples = int(keep_from_seconds * SAMPLE_RATE)
    full = np.concatenate(chunks)
    trimmed = full[keep_samples:]
    return [trimmed] if len(trimmed) > 0 else []


# ── transcription ─────────────────────────────────────────────────────────────

def transcribe(model, audio: np.ndarray, committed_time: float,
               context: str, language) -> list[Word]:
    """
    Transcribe `audio` (which starts at time 0 relative to the trimmed buffer)
    and return words with timestamps offset by `committed_time` so they are
    absolute to the start of the recording.
    """
    if len(audio) < int(SAMPLE_RATE * 0.5):
        return []
    prompt = " ".join(context.split()[-8:]) or None
    segments, _ = model.transcribe(
        audio,
        language=language or None,
        initial_prompt=prompt,
        condition_on_previous_text=False,
        vad_filter=False,
        word_timestamps=True,
    )
    words = []
    for seg in segments:
        for w in (seg.words or []):
            if w.word.strip():
                words.append({
                    "word":  w.word,
                    "start": round(w.start + committed_time, 3),
                    "end":   round(w.end   + committed_time, 3),
                })
    return words


# ── AudioCapture ──────────────────────────────────────────────────────────────

class AudioCapture:
    def __init__(self, chunks: list, device=None, blocksize=4096):
        self._chunks = chunks
        self._device = device
        self._blocksize = blocksize
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self): self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=5)

    def push(self, samples: np.ndarray):
        with self._lock:
            self._chunks.append(samples.astype(np.float32).copy())

    def _run(self):
        import sounddevice as sd
        def callback(indata, frames, time_info, status):
            if not status.input_overflow:
                self.push(indata[:, 0])
        with sd.InputStream(samplerate=SAMPLE_RATE, channels=CHANNELS,
                            dtype="float32", device=self._device,
                            blocksize=self._blocksize, callback=callback):
            self._stop.wait()


# ── LineWriter ────────────────────────────────────────────────────────────────

class LineWriter:
    def __init__(self):
        self._current = ""

    def write(self, text: str):
        old, new = self._current, text
        prefix = 0
        for a, b in zip(old, new):
            if a == b: prefix += 1
            else: break
        erase = len(old) - prefix
        if erase:
            sys.stdout.write("\b" * erase + " " * erase + "\b" * erase)
        sys.stdout.write(new[prefix:])
        sys.stdout.flush()
        self._current = new


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--model", default="tiny",
                   choices=["tiny", "base", "small", "medium", "large"])
    p.add_argument("--device", default=None, type=int)
    p.add_argument("--interval", default=3.0, type=float,
                   help="Seconds between transcription ticks")
    p.add_argument("--language", default=None)
    p.add_argument("--blocksize", default=4096, type=int)
    p.add_argument("--gpu",   action="store_true")
    p.add_argument("--debug", action="store_true")
    p.add_argument("--list-devices", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()

    if args.list_devices:
        import sounddevice as sd
        print(sd.query_devices())
        sys.exit(0)

    for pkg, pip in [("sounddevice", "sounddevice"), ("faster_whisper", "faster-whisper")]:
        try:
            __import__(pkg)
        except ImportError:
            print(f"Missing: pip install {pip}", file=sys.stderr)
            sys.exit(1)

    from faster_whisper import WhisperModel
    device       = "cuda" if args.gpu else "cpu"
    compute_type = "int8_float16" if args.gpu else "int8"
    print(f"[daemon] Loading faster-whisper '{args.model}' on {device}...", file=sys.stderr)
    model = WhisperModel(args.model, device=device, compute_type=compute_type)

    chunks:    list[np.ndarray] = []
    committed: list[Word]       = []  # final, frozen output
    buffer:    list[Word]       = []  # last tick's hypothesis
    committed_time: float       = 0.0 # absolute recording time at chunks[0]
    writer = LineWriter()
    capture = AudioCapture(chunks=chunks, device=args.device, blocksize=args.blocksize)

    stop = threading.Event()
    def _shutdown(sig, frame): stop.set()
    signal.signal(signal.SIGINT,  _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    print("[daemon] Ready. Listening...\n", file=sys.stderr)
    capture.start()

    next_tick = time.monotonic() + args.interval
    while not stop.is_set():
        now = time.monotonic()
        if now >= next_tick:

            audio, _ = get_audio(chunks)
            speech_detected = has_speech(audio)

            if speech_detected:
                context = " ".join(w["word"] for w in committed)
                new_words = transcribe(model, audio, committed_time,
                                       context=context, language=args.language)

                newly_committed, buffer = local_agreement(buffer, new_words)

                if newly_committed:
                    committed.extend(newly_committed)
                    last_commit = newly_committed[-1]["end"]
                    # Trim chunks to just after the last committed word.
                    trim_to = last_commit - committed_time
                    chunks[:] = trim_chunks(chunks, trim_to)
                    committed_time = last_commit

            display = " ".join(w["word"].strip() for w in committed).strip()
            if buffer:
                pending = " ".join(w["word"].strip() for w in buffer).strip()
                display_full = display + (" " if display else "") + f"[{pending}]"
            else:
                display_full = display

            if args.debug:
                ts = time.strftime("%H:%M:%S")
                print(f"\n[{ts}]", file=sys.stderr)
                print(f"  committed_time    : {committed_time:.2f}s", file=sys.stderr)
                print(f"  speech_detected   : {speech_detected}", file=sys.stderr)
                if speech_detected:
                    print(f"  new words         : {' '.join(w['word'].strip() for w in new_words)}", file=sys.stderr)
                    print(f"  newly committed   : {' '.join(w['word'].strip() for w in newly_committed)}", file=sys.stderr)
                    print(f"  buffer            : {' '.join(w['word'].strip() for w in buffer)}", file=sys.stderr)
                print(f"  display           : {display_full}", file=sys.stderr)
            else:
                writer.write(display_full)

            next_tick += args.interval
        time.sleep(0.02)

    capture.stop()
    sys.stdout.write("\n")
    sys.stdout.flush()
    print("[daemon] Done.", file=sys.stderr)


if __name__ == "__main__":
    main()
