"""
pipeline/run_pipeline.py

Unified inference entry point demonstrating all five subsystems on one
input audio file:

  1. Audio event classification  -> what kind of audio is this (speech / music / noise)?
  2. Speaker diarization          -> who spoke when (if multi-speaker)?
  3. ASR                          -> what did each speaker say?
  4. (optional) Translation + TTS -> cross-lingual speech-to-speech output
  5. TTS                          -> can also be run standalone for pure synthesis

This script is intentionally "show every component working together" rather
than a single optimized service -- it's meant as the integration smoke test
and demo entry point referenced in the top-level README.

Usage:
    python pipeline/run_pipeline.py --audio samples/demo.wav
    python pipeline/run_pipeline.py --audio samples/demo.wav --target-lang spa_Latn --translate
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.utils.audio import load_audio


def run_audio_event_classification(audio_path: str, checkpoint_path: str | None):
    """Stage 1: what kind of audio is this? Falls back to a clear message if no checkpoint is trained yet."""
    if checkpoint_path is None or not Path(checkpoint_path).exists():
        return {"status": "skipped", "reason": "no trained audio-event checkpoint provided"}

    import torch

    from audio_events.model import AudioCNNConfig, AudioEventCNN
    from common.utils.audio import AudioConfig, MelSpectrogramExtractor
    from common.utils.training import load_checkpoint

    state = torch.load(checkpoint_path, map_location="cpu")
    classes = state.get("extra", {}).get("classes", [])

    model_cfg = AudioCNNConfig(num_classes=len(classes) if classes else 50)
    model = AudioEventCNN(model_cfg)
    load_checkpoint(checkpoint_path, model, map_location="cpu")
    model.eval()

    waveform, sr = load_audio(audio_path, target_sr=44100)
    mel_extractor = MelSpectrogramExtractor(AudioConfig(sample_rate=44100, n_mels=128))
    mel = mel_extractor(waveform)

    with torch.no_grad():
        probs = model.predict_proba(mel)

    top_idx = int(probs.argmax())
    top_label = classes[top_idx] if classes else f"class_{top_idx}"
    return {"status": "ok", "predicted_label": top_label, "confidence": float(probs.max())}


def run_diarization(audio_path: str, hf_token: str | None):
    """Stage 2: who spoke when?"""
    try:
        from diarization.pipeline import DiarizationConfig, SpeakerDiarizationPipeline

        pipeline = SpeakerDiarizationPipeline(DiarizationConfig(), hf_token=hf_token)
        segments = pipeline.diarize(audio_path)
        return {"status": "ok", "segments": [{"start": s, "end": e, "speaker": spk} for s, e, spk in segments]}
    except Exception as e:
        return {"status": "error", "error": str(e)}


def run_asr(audio_path: str, model_name: str, checkpoint_path: str | None):
    """Stage 3: transcribe."""
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    processor = WhisperProcessor.from_pretrained(model_name)
    model = WhisperForConditionalGeneration.from_pretrained(model_name)

    if checkpoint_path and Path(checkpoint_path).exists():
        from common.utils.training import load_checkpoint

        load_checkpoint(checkpoint_path, model, map_location="cpu")

    model.eval()
    waveform, sr = load_audio(audio_path, target_sr=16000)
    input_features = processor.feature_extractor(waveform.squeeze(0).numpy(), sampling_rate=16000, return_tensors="pt").input_features

    with torch.no_grad():
        generated_ids = model.generate(input_features, num_beams=5, max_new_tokens=225)
    text = processor.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return {"status": "ok", "transcript": text.strip()}


def run_translation_and_tts(text: str, target_lang: str, output_path: str):
    """Stages 4-5: translate transcript and synthesize target-language speech (uses MMS TTS fallback)."""
    from speech2speech.pipeline import Speech2SpeechConfig, SpeechToSpeechPipeline

    cfg = Speech2SpeechConfig(target_lang=target_lang, tts_backend="mms")
    pipeline = SpeechToSpeechPipeline(cfg)

    translated = pipeline.translate(text)
    waveform = pipeline.synthesize(translated)

    from common.utils.audio import save_audio

    save_audio(output_path, waveform.squeeze(), 16000)
    return {"status": "ok", "translated_text": translated, "output_audio": output_path}


def main():
    parser = argparse.ArgumentParser(description="Run the full speech AI pipeline on one audio file.")
    parser.add_argument("--audio", type=str, required=True)
    parser.add_argument("--asr-model", type=str, default="openai/whisper-small")
    parser.add_argument("--asr-checkpoint", type=str, default=None)
    parser.add_argument("--audio-event-checkpoint", type=str, default=None)
    parser.add_argument("--hf-token", type=str, default=None, help="HuggingFace token for gated pyannote diarization models")
    parser.add_argument("--translate", action="store_true")
    parser.add_argument("--target-lang", type=str, default="spa_Latn")
    parser.add_argument("--skip-diarization", action="store_true")
    parser.add_argument("--skip-audio-events", action="store_true")
    parser.add_argument("--output-dir", type=str, default="pipeline_output")
    args = parser.parse_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    results = {"input_audio": args.audio}

    print("=" * 60)
    print("STAGE 1: Audio event classification")
    print("=" * 60)
    if not args.skip_audio_events:
        results["audio_events"] = run_audio_event_classification(args.audio, args.audio_event_checkpoint)
        print(json.dumps(results["audio_events"], indent=2))
    else:
        results["audio_events"] = {"status": "skipped_by_flag"}

    print("\n" + "=" * 60)
    print("STAGE 2: Speaker diarization")
    print("=" * 60)
    if not args.skip_diarization:
        results["diarization"] = run_diarization(args.audio, args.hf_token)
        print(json.dumps(results["diarization"], indent=2))
    else:
        results["diarization"] = {"status": "skipped_by_flag"}

    print("\n" + "=" * 60)
    print("STAGE 3: ASR transcription")
    print("=" * 60)
    results["asr"] = run_asr(args.audio, args.asr_model, args.asr_checkpoint)
    print(json.dumps(results["asr"], indent=2))

    if args.translate and results["asr"].get("status") == "ok":
        print("\n" + "=" * 60)
        print(f"STAGE 4-5: Translation + TTS (target: {args.target_lang})")
        print("=" * 60)
        output_audio_path = str(Path(args.output_dir) / "translated_output.wav")
        results["speech2speech"] = run_translation_and_tts(results["asr"]["transcript"], args.target_lang, output_audio_path)
        print(json.dumps(results["speech2speech"], indent=2))

    report_path = Path(args.output_dir) / "pipeline_report.json"
    with open(report_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nFull pipeline report written to {report_path}")


if __name__ == "__main__":
    main()
