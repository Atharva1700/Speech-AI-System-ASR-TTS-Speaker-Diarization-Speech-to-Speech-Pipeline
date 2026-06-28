"""
common/metrics/der.py

Diarization Error Rate (DER) computation, wrapping pyannote.metrics.
DER = (false alarm + missed detection + speaker confusion) / total reference speech time.
This is the standard metric reported in diarization papers (DIHARD, VoxConverse, AMI challenges).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from pyannote.core import Annotation, Segment
from pyannote.metrics.diarization import DiarizationErrorRate


@dataclass
class DERResult:
    der: float
    false_alarm: float
    missed_detection: float
    confusion: float
    total_reference_duration: float


def segments_to_annotation(segments: List[Tuple[float, float, str]], uri: str = "audio") -> Annotation:
    """
    Convert a list of (start_sec, end_sec, speaker_label) tuples into a pyannote Annotation,
    the format both reference RTTM files and hypothesis outputs need to be in for scoring.
    """
    annotation = Annotation(uri=uri)
    for start, end, speaker in segments:
        annotation[Segment(start, end)] = speaker
    return annotation


def compute_der(
    reference_segments: List[Tuple[float, float, str]],
    hypothesis_segments: List[Tuple[float, float, str]],
    collar: float = 0.25,
    skip_overlap: bool = False,
) -> DERResult:
    """
    reference_segments / hypothesis_segments: (start, end, speaker_label) tuples.
    collar: forgiveness window (seconds) around reference boundaries — 0.25s is standard in DIHARD/VoxConverse scoring.

    Note: DER finds the optimal one-to-one mapping between reference and
    hypothesis speaker labels before scoring confusion. Speaker labels are
    arbitrary IDs, not identities, so a hypothesis that consistently swaps
    "spk1"/"spk2" throughout scores as perfect — that's correct, not a bug.
    Confusion only shows up when no single mapping resolves the hypothesis
    against the reference (e.g. a reference speaker's turn split inconsistently
    across multiple hypothesis labels).
    """
    reference = segments_to_annotation(reference_segments, uri="ref")
    hypothesis = segments_to_annotation(hypothesis_segments, uri="hyp")

    metric = DiarizationErrorRate(collar=collar, skip_overlap=skip_overlap)
    der_value = metric(reference, hypothesis, detailed=True)

    return DERResult(
        der=der_value["diarization error rate"],
        false_alarm=der_value["false alarm"],
        missed_detection=der_value["missed detection"],
        confusion=der_value["confusion"],
        total_reference_duration=der_value["total"],
    )


def load_rttm(path: str) -> List[Tuple[float, float, str]]:
    """
    Parse an RTTM file (standard diarization annotation format) into (start, end, speaker) tuples.
    RTTM line format: SPEAKER <uri> 1 <start> <duration> <NA> <NA> <speaker_label> <NA> <NA>
    """
    segments = []
    with open(path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if not parts or parts[0] != "SPEAKER":
                continue
            start = float(parts[3])
            duration = float(parts[4])
            speaker = parts[7]
            segments.append((start, start + duration, speaker))
    return segments


def write_rttm(path: str, segments: List[Tuple[float, float, str]], uri: str = "audio") -> None:
    with open(path, "w") as f:
        for start, end, speaker in segments:
            duration = end - start
            f.write(f"SPEAKER {uri} 1 {start:.3f} {duration:.3f} <NA> <NA> {speaker} <NA> <NA>\n")
