"""
tests/run_smoke_test.py

The "make smoke-test" entry point referenced in the top-level README: runs
the full non-network-dependent test suite (every architecture, every loss
function, every metric, on synthetic data) and prints a clear pass/fail
summary per component. This is the single command that proves "every
component in this repo actually runs" without needing real datasets, a GPU,
or gated model downloads.

Usage: python tests/run_smoke_test.py
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

COMPONENTS = [
    ("Common utilities (audio, WER, DER)", "tests/test_common.py"),
    ("ASR (manifest loading)", "tests/test_asr.py"),
    ("TTS (Tacotron2 + vocoder, full chain)", "tests/test_tts.py"),
    ("Speaker diarization (clustering logic)", "tests/test_diarization.py"),
    ("Speech-to-speech (pipeline chaining)", "tests/test_speech2speech.py"),
    ("Audio event classification (CNN)", "tests/test_audio_events.py"),
]


def main():
    repo_root = Path(__file__).resolve().parents[1]
    print("=" * 70)
    print("SPEECH AI SYSTEM — SMOKE TEST")
    print("Validates every component runs correctly on synthetic data.")
    print("Does NOT require real datasets, a GPU, or gated model downloads.")
    print("=" * 70)

    results = {}
    for name, test_path in COMPONENTS:
        print(f"\n--- {name} ---")
        result = subprocess.run(
            [sys.executable, "-m", "pytest", test_path, "-v", "-m", "not requires_network", "--tb=short"],
            cwd=repo_root,
            capture_output=True,
            text=True,
        )
        passed = result.returncode == 0
        results[name] = passed
        print(result.stdout[-2000:])
        if not passed:
            print(result.stderr[-1000:])

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    for name, passed in results.items():
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {name}")

    all_passed = all(results.values())
    print("\n" + ("All components smoke-tested successfully." if all_passed else "Some components FAILED — see output above."))
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
