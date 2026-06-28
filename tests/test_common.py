"""tests/test_common.py — tests for shared audio utilities and metrics."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.metrics.der import compute_der, load_rttm, segments_to_annotation, write_rttm
from common.metrics.wer import compute_wer, normalize_text, per_utterance_wer
from common.utils.audio import AudioConfig, MelSpectrogramExtractor, chunk_waveform, rms_normalize


def test_mel_spectrogram_extractor_shape(synthetic_waveform_16k):
    waveform, sr = synthetic_waveform_16k
    cfg = AudioConfig(sample_rate=sr, n_mels=80, hop_length=256)
    extractor = MelSpectrogramExtractor(cfg)
    mel = extractor(waveform)
    assert mel.shape[0] == 1
    assert mel.shape[1] == 80
    assert mel.shape[2] > 0
    assert torch.isfinite(mel).all()


def test_mel_spectrogram_normalized_range(synthetic_waveform_16k):
    waveform, sr = synthetic_waveform_16k
    extractor = MelSpectrogramExtractor(AudioConfig(sample_rate=sr, normalize_mel=True))
    mel = extractor(waveform)
    assert mel.min() >= -1e-5
    assert mel.max() <= 1.0 + 1e-5


def test_rms_normalize_changes_energy(synthetic_waveform_16k):
    waveform, sr = synthetic_waveform_16k
    quiet = waveform * 0.01
    normalized = rms_normalize(quiet, target_db=-20.0)
    assert normalized.abs().mean() > quiet.abs().mean()


def test_chunk_waveform_covers_full_signal(synthetic_waveform_16k):
    waveform, sr = synthetic_waveform_16k
    chunks = list(chunk_waveform(waveform, sr, chunk_seconds=0.5, overlap_seconds=0.1))
    assert len(chunks) > 1
    last_end = chunks[-1][1]
    assert abs(last_end - waveform.shape[-1] / sr) < 0.01


def test_wer_perfect_match():
    refs = ["hello world", "this is a test"]
    hyps = ["hello world", "this is a test"]
    result = compute_wer(refs, hyps)
    assert result.wer == 0.0


def test_wer_detects_errors():
    refs = ["the quick brown fox"]
    hyps = ["the quick brown"]
    result = compute_wer(refs, hyps)
    assert result.wer > 0.0
    assert result.deletions >= 1


def test_normalize_text_strips_punctuation():
    assert normalize_text("Hello, World!") == "hello world"


def test_per_utterance_wer_length_matches_input():
    refs = ["hello world", "foo bar baz"]
    hyps = ["hello world", "foo bar"]
    results = per_utterance_wer(refs, hyps)
    assert len(results) == 2
    assert results[0] == 0.0
    assert results[1] > 0.0


def test_der_perfect_match():
    segments = [(0.0, 5.0, "spk1"), (5.0, 10.0, "spk2")]
    result = compute_der(segments, segments, collar=0.0)
    assert result.der < 0.01


def test_der_label_permutation_scores_as_perfect():
    """
    DER uses optimal one-to-one mapping between reference and hypothesis speaker
    labels before scoring -- diarization labels are arbitrary IDs, not identities,
    so consistently swapping "spk1" <-> "spk2" throughout is a perfect diarization,
    not an error. This is correct DER behavior, not a bug.
    """
    reference = [(0.0, 5.0, "spk1"), (5.0, 10.0, "spk2")]
    hypothesis = [(0.0, 5.0, "spk2"), (5.0, 10.0, "spk1")]  # consistently swapped labels
    result = compute_der(reference, hypothesis, collar=0.0)
    assert result.der < 0.01


def test_der_detects_speaker_confusion():
    """
    Genuine confusion: hypothesis speaker labels are inconsistent with any single
    mapping to the reference (each reference speaker's turn is split across both
    hypothesis labels), so optimal mapping can't fully resolve it and DER > 0.
    """
    reference = [(0.0, 5.0, "spk1"), (5.0, 10.0, "spk2")]
    hypothesis = [(0.0, 2.5, "A"), (2.5, 5.0, "B"), (5.0, 7.5, "A"), (7.5, 10.0, "B")]
    result = compute_der(reference, hypothesis, collar=0.0)
    assert result.der > 0.3
    assert result.confusion > 0.0


def test_rttm_round_trip(tmp_path):
    segments = [(0.0, 2.5, "speaker_0"), (2.5, 6.0, "speaker_1")]
    rttm_path = tmp_path / "test.rttm"
    write_rttm(str(rttm_path), segments, uri="test_audio")
    loaded = load_rttm(str(rttm_path))
    assert len(loaded) == 2
    assert abs(loaded[0][0] - 0.0) < 1e-3
    assert abs(loaded[0][1] - 2.5) < 1e-3
    assert loaded[1][2] == "speaker_1"
