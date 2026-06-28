"""
scripts/generate_sample_data.py

Generates a tiny synthetic dataset (sine-wave "speech," random "transcripts")
purely so every component's training script can be run start-to-finish at
least once without needing a real dataset -- useful for verifying the full
pipeline mechanically (do shapes line up, does loss decrease, do checkpoints
save/load correctly) before pointing it at real data.

This does NOT produce intelligible speech or meaningful audio events --
training on this data will not produce a usable model. It exists purely as
a plumbing test. Real training requires real datasets (see each component's
README for recommended corpora).

Usage:
    python scripts/generate_sample_data.py --output-dir sample_data --n-samples 20
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path

import torch
import torchaudio

WORDS = ["turn", "on", "off", "the", "light", "kitchen", "bedroom", "please", "thank", "you", "play", "music", "stop", "set", "alarm", "for", "tomorrow", "morning"]


def make_tone(duration_s: float, sr: int, freq: float) -> torch.Tensor:
    t = torch.linspace(0, duration_s, int(duration_s * sr))
    noise = torch.randn_like(t) * 0.01
    return (0.3 * torch.sin(2 * math.pi * freq * t) + noise).unsqueeze(0)


def random_sentence(min_words=3, max_words=8) -> str:
    n = random.randint(min_words, max_words)
    return " ".join(random.choices(WORDS, k=n))


def generate_asr_data(output_dir: Path, n_samples: int):
    asr_dir = output_dir / "asr"
    clips_dir = asr_dir / "clips"
    manifests_dir = asr_dir / "manifests"
    clips_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    accents = ["en-US", "en-IN", "en-NG"]
    entries = []
    for i in range(n_samples):
        duration = random.uniform(1.5, 4.0)
        freq = random.uniform(150, 350)
        waveform = make_tone(duration, 16000, freq)
        clip_path = clips_dir / f"clip_{i:04d}.wav"
        torchaudio.save(str(clip_path), waveform, 16000)
        entries.append({
            "audio_filepath": f"clip_{i:04d}.wav",
            "text": random_sentence(),
            "duration": duration,
            "accent": random.choice(accents),
        })

    n_train = int(n_samples * 0.7)
    n_val = int(n_samples * 0.15)
    splits = {"train": entries[:n_train], "val": entries[n_train:n_train + n_val], "test": entries[n_train + n_val:]}
    for name, split_entries in splits.items():
        with open(manifests_dir / f"{name}.jsonl", "w") as f:
            for e in split_entries:
                f.write(json.dumps(e) + "\n")
    print(f"ASR sample data: {n_samples} clips -> {asr_dir}")


def generate_tts_data(output_dir: Path, n_samples: int):
    tts_dir = output_dir / "tts" / "ljspeech_sample"
    wavs_dir = tts_dir / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)

    lines_train, lines_val = [], []
    for i in range(n_samples):
        duration = random.uniform(1.0, 3.0)
        freq = random.uniform(150, 350)
        waveform = make_tone(duration, 22050, freq)
        clip_id = f"SAMPLE-{i:04d}"
        torchaudio.save(str(wavs_dir / f"{clip_id}.wav"), waveform, 22050)
        line = f"{clip_id}|{random_sentence(4, 10)}"
        (lines_train if i < int(n_samples * 0.85) else lines_val).append(line)

    with open(tts_dir / "metadata_train.csv", "w") as f:
        f.write("\n".join(lines_train) + "\n")
    with open(tts_dir / "metadata_val.csv", "w") as f:
        f.write("\n".join(lines_val) + "\n")
    print(f"TTS sample data: {n_samples} clips -> {tts_dir}")


def generate_audio_event_data(output_dir: Path, n_samples: int):
    esc_dir = output_dir / "audio_events" / "esc50_sample"
    audio_dir = esc_dir / "audio"
    meta_dir = esc_dir / "meta"
    audio_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    categories = ["dog_bark", "car_horn", "rain", "door_knock", "siren"]
    rows = []
    for i in range(n_samples):
        category = random.choice(categories)
        freq = {"dog_bark": 400, "car_horn": 800, "rain": 100, "door_knock": 600, "siren": 1000}[category]
        waveform = make_tone(5.0, 44100, freq)
        filename = f"sample_{i:04d}.wav"
        torchaudio.save(str(audio_dir / filename), waveform, 44100)
        fold = (i % 5) + 1
        rows.append({"filename": filename, "fold": fold, "target": categories.index(category), "category": category})

    with open(meta_dir / "esc50.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "fold", "target", "category"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Audio event sample data: {n_samples} clips -> {esc_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=str, default="sample_data")
    parser.add_argument("--n-samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Generating synthetic sample data (sine-wave tones, NOT real speech).")
    print("This is for verifying training/inference plumbing only -- not for producing a usable model.\n")

    generate_asr_data(output_dir, args.n_samples)
    generate_tts_data(output_dir, args.n_samples)
    generate_audio_event_data(output_dir, args.n_samples)

    print(f"\nDone. Sample data written under {output_dir}/")
    print("Point your config files' data paths at these directories to do a full plumbing run.")


if __name__ == "__main__":
    main()
