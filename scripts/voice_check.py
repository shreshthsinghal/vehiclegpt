"""Time every voice stage on THIS machine, to find what makes the voice slow.

  python scripts/voice_check.py

Stages: (1) loading the speech models, (2) understanding a spoken question (STT),
(3) the answer itself, (4) the first spoken sentence (TTS). Prints what to change if a stage is slow.
Nothing leaves the machine.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402


def ms(t0: float) -> int:
    return round((time.perf_counter() - t0) * 1000)


def main():
    try:
        import psutil
        vm = psutil.virtual_memory()
        print(f"Machine: {os.cpu_count()} CPU threads, RAM {vm.total / 2**30:.1f} GB, free {vm.available / 2**30:.1f} GB "
              f"({vm.percent:.0f}% used), CPU busy {psutil.cpu_percent(interval=1):.0f}%")
        heavy = sorted(((p.info["memory_info"].rss, p.info["name"]) for p in psutil.process_iter(["name", "memory_info"])
                        if p.info["memory_info"]), reverse=True)[:5]
        print("Biggest programs:", ", ".join(f"{n} {r / 2**20:.0f} MB" for r, n in heavy))
        if vm.percent > 85:
            print("  !! Memory is almost full: Windows will swap to disk and every model gets slow. Close Chrome tabs, Teams, etc.")
    except ImportError:
        pass
    print(f"Settings: VGPT_STT_THREADS={os.environ.get('VGPT_STT_THREADS', '2 (default)')}, "
          f"VGPT_TTS={os.environ.get('VGPT_TTS', 'auto')}")

    from ask import stt, tts
    from ask.tts import sentences

    # ---- 1. TTS model load
    t0 = time.perf_counter(); name, _ = tts.engine(); t_tts_load = ms(t0)
    print(f"\n1a. Voice (TTS) engine: {name}, loaded in {t_tts_load} ms (happens once, at server start)")
    t0 = time.perf_counter(); ok = stt.available()
    if ok:
        stt.recognizer(); stt.vad_model() if hasattr(stt, "vad_model") else None
    t_stt_load = ms(t0)
    print(f"1b. Ears (STT): {stt.engine_name() if ok else 'NOT INSTALLED'}, loaded in {t_stt_load} ms (once)")

    # ---- 2. STT on a spoken question (made with the TTS voice, so it needs no microphone)
    q = "Why has my range dropped over the last two weeks?"
    if ok and name != "none":
        wav, _ = tts.speak(q)
        import io
        import wave
        with wave.open(io.BytesIO(wav)) as w:
            rate = w.getframerate(); x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        x16 = np.interp(np.arange(0, len(x), rate / 16000), np.arange(len(x)), x).astype(np.float32)
        stt.transcribe_samples(x16)                              # warm-up
        t0 = time.perf_counter(); r = stt.transcribe_samples(x16); t_stt = ms(t0)
        print(f"2.  Understanding {len(x16) / 16000:.1f} s of speech took {t_stt} ms -> \"{r.get('text', '')}\"")
    else:
        t_stt = None
        print("2.  Skipped (needs both the ears and the voice installed)")

    # ---- 3. the answer
    from reason.engine import VehicleGPT
    t0 = time.perf_counter(); vg = VehicleGPT(learn=False); t_load = ms(t0)
    t0 = time.perf_counter(); a = vg.ask(q); t_ans = ms(t0)
    print(f"3.  Answer: {t_ans} ms ({a.path}; engine load {t_load} ms once)")

    # ---- 4. first spoken sentence (not cached: a fresh sentence each time)
    from ask.present import build, warm
    say = warm(a, build(a))[0]
    first = sentences(say)[0]
    if name != "none":
        tts.speak("Warming up the voice.")
        t0 = time.perf_counter(); _, info = tts.speak(first + " "); t_tts = ms(t0)
        print(f"4.  First spoken sentence ({len(first.split())} words, {info['audio_s']} s of audio) ready in {t_tts} ms "
              f"(real-time factor {info['rtf']})")
    else:
        t_tts = None
        print("4.  No on-device voice installed")

    # ---- verdict
    print("\nTotal from end of speech to first spoken word ~ "
          f"{800 + (t_stt or 0) + t_ans + (t_tts or 0)} ms (0.8 s of that is the pause that tells it you've finished)")
    print("\nWhat to change:")
    tips = []
    if t_stt and t_stt > 700:
        tips.append(f"Understanding is slow ({t_stt} ms). Before starting the server run:  $env:VGPT_STT_THREADS=4")
    if t_tts and t_tts > 1500:
        tips.append(f"The warm voice is slow on this laptop ({t_tts} ms). Use the light voice: "
                    "python scripts/get_model.py --voice piper  then  $env:VGPT_TTS='piper'")
    if t_ans > 1500:
        tips.append("The answer itself is slow: the SMART path (llama-server) is answering. Fine for rare questions; "
                    "close other programs, or stop start_llm.py while recording.")
    print("\n".join(" - " + t for t in tips) if tips else " - Nothing here is slow. If it still feels slow, tell Claude "
          "what you see: a long wait after you stop talking, or text appears fast but the voice starts late?")


if __name__ == "__main__":
    main()
