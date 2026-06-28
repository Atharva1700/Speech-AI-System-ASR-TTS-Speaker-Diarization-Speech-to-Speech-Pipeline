"""
speech2speech/scripts/evaluate.py

Evaluates the speech-to-speech pipeline on a parallel test set in two ways:

1. **MT-leg BLEU**: standard machine-translation quality metric (sacrebleu)
   comparing the pipeline's translated text against reference translations.
2. **Round-trip WER**: synthesize target-language speech, run a target-language
   ASR pass back over it, and compute WER against the *translated* reference
   text. This exposes end-to-end degradation across all three stages (ASR
   transcription errors + MT errors + TTS intelligibility loss) in a single
   number, which captures pipeline-level error accumulation that no single-
   stage metric shows.

Expects a manifest:
    {"audio_filepath": "...", "source_text": "...", "target_text": "..."}

Usage:
    python speech2speech/scripts/evaluate.py \
        --manifest speech2speech/data/test_manifest.jsonl \
        --config speech2speech/configs/s2s.yaml \
        --output speech2speech/eval_report.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import sacrebleu

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.metrics.wer import compute_wer
from common.utils.training import load_yaml_config
from speech2speech.pipeline import Speech2SpeechConfig, SpeechToSpeechPipeline


def load_manifest(path: str):
    entries = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--output", type=str, default="speech2speech/eval_report.json")
    parser.add_argument("--target-asr-model", type=str, default="openai/whisper-small",
                         help="ASR model used for the round-trip WER pass (should support the target language)")
    parser.add_argument("--skip-round-trip", action="store_true", help="Skip TTS+round-trip-ASR (faster, BLEU only)")
    args = parser.parse_args()

    cfg_dict = load_yaml_config(args.config)
    cfg = Speech2SpeechConfig(**cfg_dict["pipeline"])
    pipeline = SpeechToSpeechPipeline(cfg)

    manifest = load_manifest(args.manifest)
    print(f"Evaluating on {len(manifest)} utterances...")

    hypotheses_translation, references_translation = [], []
    source_transcripts = []
    round_trip_refs, round_trip_hyps = [], []

    output_dir = Path(args.output).parent / "synthesized_audio"
    output_dir.mkdir(parents=True, exist_ok=True)

    for i, entry in enumerate(manifest):
        from common.utils.audio import load_audio

        waveform, sr = load_audio(entry["audio_filepath"], target_sr=16000)
        source_text = pipeline.transcribe(waveform, sr)
        translated_text = pipeline.translate(source_text)

        source_transcripts.append(source_text)
        hypotheses_translation.append(translated_text)
        references_translation.append(entry["target_text"])

        print(f"[{i+1}/{len(manifest)}] src='{source_text[:50]}...' -> mt='{translated_text[:50]}...'")

        if not args.skip_round_trip:
            try:
                output_waveform = pipeline.synthesize(translated_text)
                out_path = output_dir / f"utt_{i:04d}.wav"
                from common.utils.audio import save_audio

                save_audio(out_path, output_waveform.squeeze(), 16000)

                # Round-trip ASR pass using a separate target-language ASR model
                from transformers import WhisperForConditionalGeneration, WhisperProcessor

                rt_processor = WhisperProcessor.from_pretrained(args.target_asr_model)
                rt_model = WhisperForConditionalGeneration.from_pretrained(args.target_asr_model).to(cfg.device)
                rt_model.eval()

                rt_waveform, rt_sr = load_audio(out_path, target_sr=16000)
                input_features = rt_processor.feature_extractor(
                    rt_waveform.squeeze(0).numpy(), sampling_rate=rt_sr, return_tensors="pt"
                ).input_features.to(cfg.device)
                generated_ids = rt_model.generate(input_features, num_beams=5, max_new_tokens=225)
                round_trip_text = rt_processor.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

                round_trip_refs.append(entry["target_text"])
                round_trip_hyps.append(round_trip_text)
            except Exception as e:
                print(f"  [warning] round-trip synthesis/ASR failed for utterance {i}: {e}")

    bleu = sacrebleu.corpus_bleu(hypotheses_translation, [references_translation])

    report = {
        "mt_bleu": bleu.score,
        "mt_bleu_signature": str(bleu),
        "n_utterances": len(manifest),
        "examples": [
            {"source_text": s, "translated_text": h, "reference_text": r}
            for s, h, r in zip(source_transcripts[:10], hypotheses_translation[:10], references_translation[:10])
        ],
    }

    if round_trip_refs:
        rt_wer = compute_wer(round_trip_refs, round_trip_hyps)
        report["round_trip_wer"] = rt_wer.wer
        report["round_trip_cer"] = rt_wer.cer
        print(f"\nRound-trip WER (ASR -> MT -> TTS -> ASR): {rt_wer.wer:.4f}")

    print(f"\nMT BLEU: {bleu.score:.2f}")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Full report written to {args.output}")


if __name__ == "__main__":
    main()
