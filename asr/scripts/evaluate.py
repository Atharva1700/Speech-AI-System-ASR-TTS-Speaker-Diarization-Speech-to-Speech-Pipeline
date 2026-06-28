"""
asr/scripts/evaluate.py

Evaluates a fine-tuned Whisper checkpoint on a test manifest and reports
WER/CER, including a breakdown by accent label (if present in the manifest)
and a comparison against the zero-shot base model. This is what produces
the "18% WER reduction" style ablation numbers — run it before AND after
fine-tuning and diff the two reports.

Usage:
    python asr/scripts/evaluate.py --config asr/configs/finetune_whisper.yaml \
        --checkpoint asr/checkpoints/whisper-finetuned/best_model.pt \
        --compare-zero-shot
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import WhisperForConditionalGeneration, WhisperProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from asr.data.dataset import AccentedSpeechDataset, WhisperCollator
from common.metrics.wer import compute_wer, per_utterance_wer
from common.utils.training import load_checkpoint, load_yaml_config


@torch.no_grad()
def run_inference(model, processor, dataloader, device, num_beams=5):
    model.eval()
    references, hypotheses, accents = [], [], []
    for batch in dataloader:
        input_features = batch["input_features"].to(device)
        generated_ids = model.generate(input_features, num_beams=num_beams, max_new_tokens=225)
        decoded = processor.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
        hypotheses.extend(decoded)
        references.extend(batch["texts"])
        accents.extend(batch["accents"])
    return references, hypotheses, accents


def breakdown_by_accent(references, hypotheses, accents):
    by_accent = defaultdict(lambda: {"refs": [], "hyps": []})
    for r, h, a in zip(references, hypotheses, accents):
        by_accent[a]["refs"].append(r)
        by_accent[a]["hyps"].append(h)

    report = {}
    for accent, data in by_accent.items():
        result = compute_wer(data["refs"], data["hyps"])
        report[accent] = {"wer": result.wer, "cer": result.cer, "n_utterances": len(data["refs"])}
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to fine-tuned checkpoint; omit for zero-shot eval")
    parser.add_argument("--compare-zero-shot", action="store_true")
    parser.add_argument("--output", type=str, default="asr/eval_report.json")
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def evaluate_model(base_model_name, checkpoint_path=None):
        processor = WhisperProcessor.from_pretrained(base_model_name)
        model = WhisperForConditionalGeneration.from_pretrained(base_model_name)
        model.generation_config.language = cfg["model"]["language"]
        model.generation_config.task = cfg["model"]["task"]
        model.generation_config.forced_decoder_ids = None

        if checkpoint_path:
            if cfg["model"].get("use_lora", False):
                from peft import LoraConfig, get_peft_model

                lora_cfg = cfg["model"]["lora"]
                peft_config = LoraConfig(
                    r=lora_cfg["r"], lora_alpha=lora_cfg["alpha"], lora_dropout=lora_cfg["dropout"],
                    target_modules=lora_cfg["target_modules"],
                )
                model = get_peft_model(model, peft_config)
            load_checkpoint(checkpoint_path, model, map_location=device)

        model.to(device)

        test_ds = AccentedSpeechDataset(
            cfg["data"]["test_manifest"], processor, audio_root=cfg["data"]["audio_root"],
            language=cfg["model"]["language"], task=cfg["model"]["task"],
        )
        collator = WhisperCollator(processor)
        test_loader = DataLoader(test_ds, batch_size=cfg["training"]["eval_batch_size"], shuffle=False, collate_fn=collator)

        refs, hyps, accents = run_inference(model, processor, test_loader, device, cfg["decoding"]["num_beams"])
        overall = compute_wer(refs, hyps)
        per_accent = breakdown_by_accent(refs, hyps, accents)
        per_utt = per_utterance_wer(refs, hyps)

        return {
            "overall_wer": overall.wer,
            "overall_cer": overall.cer,
            "by_accent": per_accent,
            "n_utterances": len(refs),
            "worst_utterances": sorted(
                [{"ref": r, "hyp": h, "wer": w} for r, h, w in zip(refs, hyps, per_utt)],
                key=lambda x: -x["wer"],
            )[:10],
        }

    report = {}

    if args.compare_zero_shot:
        print("Evaluating zero-shot baseline...")
        report["zero_shot"] = evaluate_model(cfg["baseline_comparison"]["zero_shot_model"], checkpoint_path=None)
        print(f"  Zero-shot WER: {report['zero_shot']['overall_wer']:.4f}")

    if args.checkpoint:
        print("Evaluating fine-tuned model...")
        report["fine_tuned"] = evaluate_model(cfg["model"]["base_model"], checkpoint_path=args.checkpoint)
        print(f"  Fine-tuned WER: {report['fine_tuned']['overall_wer']:.4f}")

    if "zero_shot" in report and "fine_tuned" in report:
        zs_wer = report["zero_shot"]["overall_wer"]
        ft_wer = report["fine_tuned"]["overall_wer"]
        relative_reduction = (zs_wer - ft_wer) / zs_wer if zs_wer > 0 else 0.0
        report["relative_wer_reduction_pct"] = relative_reduction * 100
        print(f"\nRelative WER reduction: {relative_reduction * 100:.2f}%")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nFull report written to {args.output}")


if __name__ == "__main__":
    main()
