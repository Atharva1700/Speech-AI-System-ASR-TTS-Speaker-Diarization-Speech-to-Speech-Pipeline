"""
diarization/scripts/evaluate.py

Runs the diarization pipeline over a directory of audio files with paired
reference RTTM annotations, computes per-file and corpus-level DER via
pyannote.metrics, and writes a JSON report. This is the standard evaluation
protocol used in DIHARD / VoxConverse / AMI diarization challenges.

Usage:
    python diarization/scripts/evaluate.py \
        --audio-dir diarization/data/test_audio \
        --rttm-dir diarization/data/test_rttm \
        --config diarization/configs/diarization.yaml \
        --output diarization/eval_report.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.metrics.der import compute_der, load_rttm, write_rttm
from common.utils.training import load_yaml_config
from diarization.pipeline import DiarizationConfig, SpeakerDiarizationPipeline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio-dir", type=str, required=True)
    parser.add_argument("--rttm-dir", type=str, required=True, help="Directory of reference .rttm files, one per audio file")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--output", type=str, default="diarization/eval_report.json")
    parser.add_argument("--hf-token", type=str, default=None, help="HuggingFace token for gated pyannote models")
    parser.add_argument("--save-hypothesis-rttm", action="store_true")
    args = parser.parse_args()

    cfg_dict = load_yaml_config(args.config)
    cfg = DiarizationConfig(**cfg_dict["diarization"])
    pipeline = SpeakerDiarizationPipeline(cfg, hf_token=args.hf_token)

    audio_dir = Path(args.audio_dir)
    rttm_dir = Path(args.rttm_dir)

    audio_files = sorted(list(audio_dir.glob("*.wav")))
    if not audio_files:
        print(f"No .wav files found in {audio_dir}")
        return

    per_file_results = {}
    total_der_weighted = 0.0
    total_duration = 0.0

    for audio_path in audio_files:
        rttm_path = rttm_dir / f"{audio_path.stem}.rttm"
        if not rttm_path.exists():
            print(f"Skipping {audio_path.name}: no reference RTTM found at {rttm_path}")
            continue

        print(f"Diarizing {audio_path.name}...")
        hypothesis_segments = pipeline.diarize(audio_path)
        reference_segments = load_rttm(str(rttm_path))

        der_result = compute_der(reference_segments, hypothesis_segments, collar=cfg_dict["evaluation"]["collar"])

        per_file_results[audio_path.stem] = {
            "der": der_result.der,
            "false_alarm": der_result.false_alarm,
            "missed_detection": der_result.missed_detection,
            "confusion": der_result.confusion,
            "reference_duration": der_result.total_reference_duration,
            "n_hypothesis_segments": len(hypothesis_segments),
            "n_reference_segments": len(reference_segments),
        }

        total_der_weighted += der_result.der * der_result.total_reference_duration
        total_duration += der_result.total_reference_duration

        print(f"  DER: {der_result.der:.4f} (FA: {der_result.false_alarm:.2f}s, "
              f"miss: {der_result.missed_detection:.2f}s, confusion: {der_result.confusion:.2f}s)")

        if args.save_hypothesis_rttm:
            out_dir = Path(args.output).parent / "hypothesis_rttm"
            out_dir.mkdir(parents=True, exist_ok=True)
            write_rttm(str(out_dir / f"{audio_path.stem}.rttm"), hypothesis_segments, uri=audio_path.stem)

    corpus_der = total_der_weighted / total_duration if total_duration > 0 else None

    report = {
        "corpus_der": corpus_der,
        "n_files_evaluated": len(per_file_results),
        "per_file": per_file_results,
        "config": cfg_dict,
    }

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nCorpus-level DER: {corpus_der:.4f}" if corpus_der is not None else "\nNo files evaluated.")
    print(f"Full report written to {args.output}")


if __name__ == "__main__":
    main()
