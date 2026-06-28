"""
diarization/pipeline.py

Speaker diarization pipeline: pyannote.audio segmentation/embedding model
for speaker-turn detection and embedding extraction, followed by clustering
(agglomerative, with an automatic cluster-count selection via a distance
threshold) to assign speaker labels. This wraps pyannote's pretrained
components (segmentation + embedding networks are non-trivial to train from
scratch without massive multi-speaker corpora, so pyannote's pretrained
checkpoints are the standard starting point in essentially all open-source
diarization work) but the clustering and post-processing logic here is
custom, and the whole thing is fine-tunable on your own RTTM-annotated data.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from sklearn.cluster import AgglomerativeClustering

from common.utils.audio import load_audio


@dataclasses.dataclass
class DiarizationConfig:
    segmentation_model: str = "pyannote/segmentation-3.0"
    embedding_model: str = "pyannote/wespeaker-voxceleb-resnet34-LM"
    min_speakers: int = 1
    max_speakers: int = 10
    clustering_threshold: float = 0.7   # cosine-distance threshold for agglomerative clustering cutoff
    min_segment_duration: float = 0.5
    window_size: float = 1.5            # sliding window (s) for embedding extraction
    window_step: float = 0.75


class SpeakerDiarizationPipeline:
    """
    Loads pyannote's pretrained segmentation + embedding models (requires a
    HuggingFace token accepted into the pyannote model gates -- see
    diarization/README.md) and exposes `.diarize(audio_path)` returning
    (start, end, speaker_label) tuples ready for DER scoring or RTTM export.
    """

    def __init__(self, cfg: DiarizationConfig = DiarizationConfig(), hf_token: Optional[str] = None, device: str = "cpu"):
        self.cfg = cfg
        self.device = device
        self._segmentation_model = None
        self._embedding_model = None
        self._hf_token = hf_token

    def _lazy_load(self):
        if self._segmentation_model is not None:
            return
        from pyannote.audio import Model, Inference

        self._segmentation_model = Model.from_pretrained(self.cfg.segmentation_model, use_auth_token=self._hf_token)
        self._embedding_inference = Inference(
            self.cfg.embedding_model, window="sliding", duration=self.cfg.window_size, step=self.cfg.window_step,
            use_auth_token=self._hf_token,
        )
        self._segmentation_model.to(self.device)

    def _voice_activity_segments(self, waveform: torch.Tensor, sr: int) -> List[Tuple[float, float]]:
        """Runs the segmentation model to get speech-active regions (this is a binarized VAD-style pass;
        pyannote's segmentation model jointly handles overlap detection, but we collapse to speech/non-speech here
        and let the embedding+clustering stage handle speaker assignment)."""
        from pyannote.audio.pipelines.utils import get_devices  # noqa: F401 (kept for parity with pyannote setup patterns)

        with torch.no_grad():
            scores = self._segmentation_model(waveform.unsqueeze(0).to(self.device))
        # scores: [1, frames, classes] - take max non-silence prob as a speech-activity proxy
        probs = torch.sigmoid(scores).mean(dim=-1).squeeze(0).cpu().numpy()
        frame_duration = waveform.shape[-1] / sr / probs.shape[0]

        segments = []
        in_speech = False
        start = 0.0
        threshold = 0.5
        for i, p in enumerate(probs):
            t = i * frame_duration
            if p > threshold and not in_speech:
                start = t
                in_speech = True
            elif p <= threshold and in_speech:
                if t - start >= self.cfg.min_segment_duration:
                    segments.append((start, t))
                in_speech = False
        if in_speech:
            segments.append((start, len(probs) * frame_duration))
        return segments

    def diarize(self, audio_path: str | Path) -> List[Tuple[float, float, str]]:
        self._lazy_load()
        waveform, sr = load_audio(audio_path, target_sr=16000)

        speech_segments = self._voice_activity_segments(waveform, sr)
        if not speech_segments:
            return []

        embeddings = []
        for start, end in speech_segments:
            start_sample, end_sample = int(start * sr), int(end * sr)
            chunk = waveform[:, start_sample:end_sample]
            emb = self._embedding_inference({"waveform": chunk, "sample_rate": sr})
            emb_vec = np.asarray(emb).mean(axis=0) if np.asarray(emb).ndim > 1 else np.asarray(emb)
            embeddings.append(emb_vec)

        embeddings = np.stack(embeddings)
        labels = self._cluster(embeddings)

        return [
            (start, end, f"speaker_{label}")
            for (start, end), label in zip(speech_segments, labels)
        ]

    def _cluster(self, embeddings: np.ndarray) -> np.ndarray:
        """Agglomerative clustering on cosine distance with a fixed cutoff threshold —
        a common, simple choice for speaker clustering when the speaker count is unknown."""
        n_samples = embeddings.shape[0]
        if n_samples == 1:
            return np.array([0])

        clustering = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=self.cfg.clustering_threshold,
            metric="cosine",
            linkage="average",
        )
        labels = clustering.fit_predict(embeddings)

        n_clusters = len(set(labels))
        if n_clusters < self.cfg.min_speakers:
            # Fall back to a fixed-k clustering at min_speakers if the threshold collapsed everything to one cluster
            clustering = AgglomerativeClustering(n_clusters=self.cfg.min_speakers, metric="cosine", linkage="average")
            labels = clustering.fit_predict(embeddings)
        elif n_clusters > self.cfg.max_speakers:
            clustering = AgglomerativeClustering(n_clusters=self.cfg.max_speakers, metric="cosine", linkage="average")
            labels = clustering.fit_predict(embeddings)

        return labels
