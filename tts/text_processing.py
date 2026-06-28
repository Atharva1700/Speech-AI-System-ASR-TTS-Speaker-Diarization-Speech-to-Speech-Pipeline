"""
tts/text_processing.py

Character-level (default) or phoneme-level (optional, via g2p) text frontend
for the Tacotron2 model. Character-level is simpler and dataset-agnostic;
phoneme-level typically gives better pronunciation consistency and is
recommended once you have a real corpus (set use_phonemes=True, requires
`pip install g2p_en`).
"""
from __future__ import annotations

from typing import List

_PAD = "_"
_EOS = "~"
_CHARACTERS = "abcdefghijklmnopqrstuvwxyz ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!'(),-.:;? "

CHAR_SYMBOLS = [_PAD, _EOS] + sorted(set(_CHARACTERS))
CHAR_TO_ID = {c: i for i, c in enumerate(CHAR_SYMBOLS)}
ID_TO_CHAR = {i: c for i, c in enumerate(CHAR_SYMBOLS)}


class TextFrontend:
    """Converts raw text to a sequence of integer symbol IDs the Tacotron2 encoder embeds."""

    def __init__(self, use_phonemes: bool = False):
        self.use_phonemes = use_phonemes
        self._g2p = None
        if use_phonemes:
            try:
                from g2p_en import G2p

                self._g2p = G2p()
                phonemes = self._build_phoneme_set()
                self.symbols = [_PAD, _EOS] + phonemes
                self.symbol_to_id = {s: i for i, s in enumerate(self.symbols)}
            except ImportError:
                print("[TextFrontend] g2p_en not installed, falling back to character-level frontend.")
                self.use_phonemes = False
                self.symbols = CHAR_SYMBOLS
                self.symbol_to_id = CHAR_TO_ID
        else:
            self.symbols = CHAR_SYMBOLS
            self.symbol_to_id = CHAR_TO_ID

    @staticmethod
    def _build_phoneme_set() -> List[str]:
        # CMUdict ARPAbet phoneme set used by g2p_en, plus punctuation/space.
        arpabet = (
            "AA AA0 AA1 AA2 AE AE0 AE1 AE2 AH AH0 AH1 AH2 AO AO0 AO1 AO2 AW AW0 AW1 AW2 AY AY0 AY1 AY2 "
            "B CH D DH EH EH0 EH1 EH2 ER ER0 ER1 ER2 EY EY0 EY1 EY2 F G HH IH IH0 IH1 IH2 IY IY0 IY1 IY2 "
            "JH K L M N NG OW OW0 OW1 OW2 OY OY0 OY1 OY2 P R S SH T TH UH UH0 UH1 UH2 UW UW0 UW1 UW2 V W Y Z ZH"
        ).split()
        return arpabet + list(" !'(),-.:;?")

    def vocab_size(self) -> int:
        return len(self.symbols)

    def text_to_ids(self, text: str) -> List[int]:
        if self.use_phonemes and self._g2p is not None:
            phonemes = self._g2p(text)
            ids = [self.symbol_to_id[p] for p in phonemes if p in self.symbol_to_id]
        else:
            ids = [self.symbol_to_id[c] for c in text if c in self.symbol_to_id]
        ids.append(self.symbol_to_id[_EOS])
        return ids

    def ids_to_text(self, ids: List[int]) -> str:
        return "".join(self.symbols[i] for i in ids if self.symbols[i] not in (_PAD, _EOS))
