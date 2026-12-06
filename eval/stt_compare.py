"""Replay your own saved spoken questions through every installed speech model, on this computer.

  1. Record:  $env:VGPT_STT_SAVE = "1" ; python -m ask.server      (ask 5-10 questions by voice, then stop the server)
  2. Write down what you actually said, one line per question, in data/stt_debug/said.txt (same order), optional
  3. Compare: python -m eval.stt_compare

For each clip it prints what each model heard, with and without the voice-detector trimming, plus the input
level. Nothing is uploaded; delete data/stt_debug/ when done.
"""
from __future__ import annotations

import json
import os
import wave
from pathlib import Path

import numpy as np

from ask import stt

D = stt.ROOT / "data" / "stt_debug"


def wer(ref: str, hyp: str) -> float:
    import re

    def norm(t: str) -> list[str]:                    # same spelling rules both sides: "two" = "2", "tyre" = "tire"
        t = stt.written(t).lower().replace("tyre", "tire")
        return re.sub(r"[^a-z0-9% ]", " ", t).split()
    r, h = norm(ref), norm(hyp)
    dp = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, len(h) + 1):
            cur = min(dp[j] + 1, dp[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, dp[j] = dp[j], cur
    return dp[len(h)] / max(len(r), 1)


def load(p: Path) -> np.ndarray:
    with wave.open(str(p)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768


def decode_whole(x: np.ndarray) -> str:
    """No voice-detector trimming: the whole clip goes to the model (shows whether trimming cuts words)."""
    name, rec = stt.recognizer()
    x = x / max(float(np.abs(x).max()), 1e-6) * 0.9
    s = rec.create_stream()
    s.accept_waveform(stt.SR, np.concatenate([x, np.zeros(int(0.3 * stt.SR), np.float32)]))
    rec.decode_stream(s)
    return stt.written(stt.clean(s.result.text))


def main():
    clips = sorted(D.glob("*.wav"))
    if not clips:
        print(f"No saved questions in {D}. Start the server with  $env:VGPT_STT_SAVE = \"1\"  and ask a few by voice.")
        return
    said_f = D / "said.txt"
    said = [l.strip() for l in said_f.read_text(encoding="utf-8").splitlines() if l.strip()] if said_f.exists() else []
    engines = [n for n in stt.ENGINES if (stt.model_dir() / stt.ENGINES[n]).exists()]
    print(f"{len(clips)} clips; installed speech models: {', '.join(engines)}\n")
    totals = {}
    for k, c in enumerate(clips):
        x = load(c)
        meta = json.loads(c.with_suffix(".json").read_text()) if c.with_suffix(".json").exists() else {}
        ref = said[k] if k < len(said) else None
        print(f"[{c.stem}] {len(x) / stt.SR:.1f} s, input peak {float(np.abs(x).max()):.2f}"
              + ("  << very quiet: move closer or raise the mic level in Windows sound settings" if np.abs(x).max() < 0.05 else "")
              + ("  << clipping: lower the mic level" if np.abs(x).max() > 0.99 else ""))
        if ref:
            print(f"   you said : {ref}")
        for n in engines:
            os.environ["VGPT_STT_ENGINE"] = n
            stt.recognizer.cache_clear()
            trimmed = stt.transcribe_samples(x)["text"]
            whole = decode_whole(x)
            line = f"   {n:14s}: {trimmed}"
            if whole != trimmed:
                line += f"   | untrimmed: {whole}"
            if ref:
                e = wer(ref, trimmed)
                totals.setdefault(n, []).append(e)
                line += f"   [{e:.0%} words wrong]"
            print(line)
        print()
    if totals:
        print("Average share of words wrong:")
        for n, v in sorted(totals.items(), key=lambda kv: sum(kv[1])):
            print(f"   {n:14s} {sum(v) / len(v):.0%}")


if __name__ == "__main__":
    main()
