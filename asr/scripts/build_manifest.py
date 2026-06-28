"""
asr/scripts/build_manifest.py

Builds train/val/test JSONL manifests from a Common Voice-style TSV export
(or any TSV with 'path' and 'sentence' columns, optionally 'accent').
Resamples nothing itself — assumes audio is already 16kHz mono wav, or that
torchaudio can decode the source format directly at load time.

Usage:
    python asr/scripts/build_manifest.py \
        --input-dir /path/to/common_voice/en/clips \
        --tsv /path/to/common_voice/en/validated.tsv \
        --accent-filter en-IN en-NG en-ZA \
        --output asr/data/manifests/train.jsonl \
        --split-ratio 0.8 0.1 0.1
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def get_duration_seconds(path: Path) -> float:
    try:
        import soundfile as sf

        info = sf.info(str(path))
        return info.frames / info.samplerate
    except Exception:
        return 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=str, required=True, help="Directory containing audio clips")
    parser.add_argument("--tsv", type=str, required=True, help="TSV with columns: path, sentence, [accent]")
    parser.add_argument("--accent-filter", nargs="*", default=None, help="Only keep these accent labels")
    parser.add_argument("--output", type=str, required=True, help="Base output path; train/val/test suffixes added")
    parser.add_argument("--split-ratio", nargs=3, type=float, default=[0.8, 0.1, 0.1])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    random.seed(args.seed)

    entries = []
    with open(args.tsv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            accent = row.get("accent", "").strip() or None
            if args.accent_filter and accent not in args.accent_filter:
                continue
            audio_path = input_dir / row["path"]
            if not audio_path.exists():
                continue
            duration = get_duration_seconds(audio_path)
            entries.append(
                {
                    "audio_filepath": str(audio_path),
                    "text": row["sentence"].strip(),
                    "duration": duration,
                    "accent": accent or "unknown",
                }
            )

    print(f"Collected {len(entries)} valid utterances after filtering.")
    random.shuffle(entries)

    n = len(entries)
    n_train = int(n * args.split_ratio[0])
    n_val = int(n * args.split_ratio[1])

    splits = {
        "train": entries[:n_train],
        "val": entries[n_train : n_train + n_val],
        "test": entries[n_train + n_val :],
    }

    out_base = Path(args.output)
    out_dir = out_base.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    for split_name, split_entries in splits.items():
        out_path = out_dir / f"{split_name}.jsonl"
        with open(out_path, "w") as f:
            for e in split_entries:
                f.write(json.dumps(e) + "\n")
        print(f"  {split_name}: {len(split_entries)} utterances -> {out_path}")


if __name__ == "__main__":
    main()
