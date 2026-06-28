"""
tests/test_speech2speech.py — tests for the speech2speech pipeline's stage-
chaining logic using mocked ASR/MT/TTS so no model downloads are required.
"""
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from speech2speech.pipeline import Speech2SpeechConfig, SpeechToSpeechPipeline


def test_pipeline_config_defaults():
    cfg = Speech2SpeechConfig()
    assert cfg.source_lang == "eng_Latn"
    assert cfg.target_lang == "spa_Latn"
    assert cfg.tts_backend == "internal"


def test_translate_calls_mt_model_with_correct_target_lang():
    cfg = Speech2SpeechConfig(target_lang="fra_Latn")
    pipeline = SpeechToSpeechPipeline(cfg)

    mock_inputs = MagicMock()
    mock_inputs.to.return_value = mock_inputs  # BatchEncoding.to(device) returns self

    mock_tokenizer = MagicMock()
    mock_tokenizer.convert_tokens_to_ids.return_value = 999
    mock_tokenizer.return_value = mock_inputs
    mock_tokenizer.batch_decode.return_value = ["bonjour le monde"]

    mock_model = MagicMock()
    mock_model.generate.return_value = torch.tensor([[1, 2, 3]])

    pipeline._mt_tokenizer = mock_tokenizer
    pipeline._mt_model = mock_model

    with patch.object(pipeline, "_load_mt"):
        result = pipeline.translate("hello world")

    assert result == "bonjour le monde"
    mock_tokenizer.convert_tokens_to_ids.assert_called_with("fra_Latn")
    assert mock_tokenizer.src_lang == "eng_Latn"


def test_synthesize_raises_for_internal_backend_without_implementation():
    cfg = Speech2SpeechConfig(tts_backend="internal")
    pipeline = SpeechToSpeechPipeline(cfg)
    with pytest.raises(NotImplementedError):
        pipeline.synthesize("some text")


def test_transcribe_calls_asr_model_and_decodes():
    cfg = Speech2SpeechConfig()
    pipeline = SpeechToSpeechPipeline(cfg)

    mock_processor = MagicMock()
    mock_processor.feature_extractor.return_value.input_features = torch.randn(1, 80, 100)
    mock_processor.tokenizer.batch_decode.return_value = ["this is the transcript"]

    mock_model = MagicMock()
    mock_model.generate.return_value = torch.tensor([[1, 2, 3]])

    pipeline._asr_processor = mock_processor
    pipeline._asr_model = mock_model

    with patch.object(pipeline, "_load_asr"):
        waveform = torch.randn(1, 16000)
        result = pipeline.transcribe(waveform, sr=16000)

    assert result == "this is the transcript"
    mock_model.generate.assert_called_once()


def test_pipeline_stages_are_lazily_loaded():
    """Constructing the pipeline should not eagerly load any heavyweight model."""
    cfg = Speech2SpeechConfig()
    pipeline = SpeechToSpeechPipeline(cfg)
    assert pipeline._asr_model is None
    assert pipeline._mt_model is None
    assert pipeline._tts_pipeline is None
