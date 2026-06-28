"""
tts/scripts/synthesize.py

End-to-end TTS inference: text -> Tacotron2 -> mel-spectrogram -> vocoder -> waveform.
Loads both the acoustic model and the vocoder checkpoint and chains them.

Usage:
    python tts/scripts/synthesize.py \
        --tacotron2-config tts/configs/tacotron2.yaml \
        --tacotron2-checkpoint tts/checkpoints/tacotron2/best_model.pt \
        --vocoder-config tts/configs/vocoder.yaml \
        --vocoder-checkpoint tts/checkpoints/vocoder/generator_final.pt \
        --text "This is a test of the speech synthesis system." \
        --output output.wav
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.utils.audio import AudioConfig, save_audio
from common.utils.training import load_checkpoint, load_yaml_config
from tts.model import Tacotron2, Tacotron2Config
from tts.text_processing import TextFrontend
from tts.vocoder.model import Generator, VocoderConfig


def load_tts_pipeline(tacotron2_config_path, tacotron2_checkpoint, vocoder_config_path, vocoder_checkpoint, device):
    tac_cfg = load_yaml_config(tacotron2_config_path)
    voc_cfg = load_yaml_config(vocoder_config_path)

    text_frontend = TextFrontend(use_phonemes=tac_cfg["model"].get("use_phonemes", False))

    model_cfg = Tacotron2Config(
        vocab_size=text_frontend.vocab_size(),
        n_mels=tac_cfg["audio"]["n_mels"],
        embedding_dim=tac_cfg["model"]["embedding_dim"],
        encoder_lstm_hidden=tac_cfg["model"]["encoder_lstm_hidden"],
        decoder_lstm_hidden=tac_cfg["model"]["decoder_lstm_hidden"],
        attention_dim=tac_cfg["model"]["attention_dim"],
        max_decoder_steps=tac_cfg["model"]["max_decoder_steps"],
        dropout=tac_cfg["model"]["dropout"],
    )
    tacotron2 = Tacotron2(model_cfg).to(device)
    load_checkpoint(tacotron2_checkpoint, tacotron2, map_location=device)
    tacotron2.eval()

    vocoder_cfg = VocoderConfig(n_mels=voc_cfg["audio"]["n_mels"])
    vocoder = Generator(vocoder_cfg).to(device)
    load_checkpoint(vocoder_checkpoint, vocoder, map_location=device)
    vocoder.eval()
    vocoder.remove_weight_norm()

    audio_cfg = AudioConfig(
        sample_rate=tac_cfg["audio"]["sample_rate"], hop_length=tac_cfg["audio"]["hop_length"], n_mels=tac_cfg["audio"]["n_mels"]
    )

    return tacotron2, vocoder, text_frontend, audio_cfg


@torch.no_grad()
def synthesize(text: str, tacotron2, vocoder, text_frontend, device) -> torch.Tensor:
    text_ids = torch.tensor([text_frontend.text_to_ids(text)], dtype=torch.long, device=device)
    text_lens = torch.tensor([text_ids.shape[1]], dtype=torch.long, device=device)

    mel_postnet, alignments = tacotron2.infer(text_ids, text_lens)
    waveform = vocoder(mel_postnet)
    return waveform.squeeze(0)  # [1, T]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tacotron2-config", type=str, required=True)
    parser.add_argument("--tacotron2-checkpoint", type=str, required=True)
    parser.add_argument("--vocoder-config", type=str, required=True)
    parser.add_argument("--vocoder-checkpoint", type=str, required=True)
    parser.add_argument("--text", type=str, required=True)
    parser.add_argument("--output", type=str, default="output.wav")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tacotron2, vocoder, text_frontend, audio_cfg = load_tts_pipeline(
        args.tacotron2_config, args.tacotron2_checkpoint, args.vocoder_config, args.vocoder_checkpoint, device
    )

    waveform = synthesize(args.text, tacotron2, vocoder, text_frontend, device)
    save_audio(args.output, waveform, audio_cfg.sample_rate)
    print(f"Synthesized audio written to {args.output}")


if __name__ == "__main__":
    main()
