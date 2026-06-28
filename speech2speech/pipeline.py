"""
speech2speech/pipeline.py

Cross-lingual speech-to-speech pipeline: ASR (Whisper, this repo's fine-tuned
or base model) -> Machine Translation (pretrained MT model, e.g. NLLB-200 or
M2M100) -> TTS (this repo's Tacotron2 + vocoder, target language permitting,
or a pretrained multilingual TTS fallback) -> output waveform.

Cascaded (ASR->MT->TTS) rather than direct speech-to-speech translation is
the standard, robust architecture for this task: direct S2ST models need
paired cross-lingual speech corpora that rarely exist at scale outside a few
research datasets (e.g. CVSS, VoxPopuli), whereas cascaded systems can use
ASR/MT/TTS each trained on their own abundant, monolingual-friendly data. The
trade-off is losing source speaker prosody/identity in the target speech
(addressed by voice cloning, out of scope here) and accumulating errors
across three stages -- end-to-end pipeline WER (described below) is exactly
the metric that exposes that error accumulation.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Optional

import torch

from common.utils.audio import load_audio, save_audio


@dataclasses.dataclass
class Speech2SpeechConfig:
    asr_model: str = "openai/whisper-small"
    asr_checkpoint: Optional[str] = None     # path to this repo's fine-tuned ASR checkpoint, if available
    mt_model: str = "facebook/nllb-200-distilled-600M"
    source_lang: str = "eng_Latn"            # NLLB FLORES-200 language codes
    target_lang: str = "spa_Latn"
    tts_backend: str = "internal"            # "internal" (this repo's Tacotron2, English-only by default)
                                              # or "mms" (facebook/mms-tts-<lang> pretrained fallback for other target langs)
    device: str = "cpu"


class SpeechToSpeechPipeline:
    """
    Chains ASR -> MT -> TTS. Lazily loads each stage's model on first use so
    importing this module (e.g. for unit tests) doesn't require downloading
    three separate model families.
    """

    def __init__(self, cfg: Speech2SpeechConfig):
        self.cfg = cfg
        self._asr_model = None
        self._asr_processor = None
        self._mt_model = None
        self._mt_tokenizer = None
        self._tts_pipeline = None

    # ---------- ASR stage ----------
    def _load_asr(self):
        if self._asr_model is not None:
            return
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self._asr_processor = WhisperProcessor.from_pretrained(self.cfg.asr_model)
        self._asr_model = WhisperForConditionalGeneration.from_pretrained(self.cfg.asr_model)

        if self.cfg.asr_checkpoint:
            from common.utils.training import load_checkpoint

            load_checkpoint(self.cfg.asr_checkpoint, self._asr_model, map_location=self.cfg.device)

        self._asr_model.to(self.cfg.device)
        self._asr_model.eval()

    @torch.no_grad()
    def transcribe(self, waveform: torch.Tensor, sr: int = 16000) -> str:
        self._load_asr()
        input_features = self._asr_processor.feature_extractor(
            waveform.squeeze(0).numpy(), sampling_rate=sr, return_tensors="pt"
        ).input_features.to(self.cfg.device)

        generated_ids = self._asr_model.generate(input_features, num_beams=5, max_new_tokens=225)
        text = self._asr_processor.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return text.strip()

    # ---------- MT stage ----------
    def _load_mt(self):
        if self._mt_model is not None:
            return
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self._mt_tokenizer = AutoTokenizer.from_pretrained(self.cfg.mt_model)
        self._mt_model = AutoModelForSeq2SeqLM.from_pretrained(self.cfg.mt_model)
        self._mt_model.to(self.cfg.device)
        self._mt_model.eval()

    @torch.no_grad()
    def translate(self, text: str) -> str:
        self._load_mt()
        self._mt_tokenizer.src_lang = self.cfg.source_lang
        inputs = self._mt_tokenizer(text, return_tensors="pt").to(self.cfg.device)

        target_lang_id = self._mt_tokenizer.convert_tokens_to_ids(self.cfg.target_lang)
        generated_ids = self._mt_model.generate(**inputs, forced_bos_token_id=target_lang_id, max_new_tokens=200)
        translated = self._mt_tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return translated.strip()

    # ---------- TTS stage ----------
    def _load_tts(self):
        if self._tts_pipeline is not None:
            return

        if self.cfg.tts_backend == "mms":
            from transformers import VitsModel, AutoTokenizer

            lang_code = self.cfg.target_lang.split("_")[0]
            model_name = f"facebook/mms-tts-{lang_code}"
            self._tts_tokenizer = AutoTokenizer.from_pretrained(model_name)
            self._tts_pipeline = VitsModel.from_pretrained(model_name).to(self.cfg.device)
            self._tts_pipeline.eval()
        else:
            raise NotImplementedError(
                "Internal Tacotron2 TTS backend requires pre-trained checkpoints (see tts/README.md). "
                "Pass tts_backend='mms' to use a pretrained multilingual fallback for non-English targets, "
                "or load this repo's tts/scripts/synthesize.py pipeline directly for English."
            )

    @torch.no_grad()
    def synthesize(self, text: str) -> torch.Tensor:
        self._load_tts()
        if self.cfg.tts_backend == "mms":
            inputs = self._tts_tokenizer(text, return_tensors="pt").to(self.cfg.device)
            output = self._tts_pipeline(**inputs).waveform
            return output.cpu()
        raise NotImplementedError

    # ---------- Full pipeline ----------
    def run(self, audio_path: str | Path, output_path: str | Path) -> dict:
        waveform, sr = load_audio(audio_path, target_sr=16000)

        source_text = self.transcribe(waveform, sr)
        translated_text = self.translate(source_text)
        output_waveform = self.synthesize(translated_text)

        target_sr = 16000 if self.cfg.tts_backend == "mms" else 22050
        save_audio(output_path, output_waveform.squeeze(), target_sr)

        return {
            "source_text": source_text,
            "translated_text": translated_text,
            "output_path": str(output_path),
        }
