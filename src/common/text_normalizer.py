"""Single source of truth for Arabic text normalization across Track A and Track B.

Follows the Phase 1 normalization protocol (Talafha et al. 2023 & Toyin et al. 2023):
- Removes Arabic diacritics (tashkeel) and tatweel (kashida)
- Normalizes Alef variants (أ إ آ ٱ -> ا) and Alef Maksura (ى -> ي)
- Converts Eastern Arabic-Indic / Persian numerals (٠-٩ / ۰-۹) to Western digits (0-9)
- Removes punctuation while preserving '%' and '@'
- Optionally strips stray Latin characters
- Collapses whitespace
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Iterable, List, Mapping, Optional

# Arabic diacritics (harakat, tanwin, shadda, sukun, Quranic annotation marks)
_ARABIC_DIACRITICS_RE = re.compile(
    r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06DC\u06DF-\u06E4\u06E7\u06E8\u06EA-\u06ED]"
)
_TATWEEL_RE = re.compile(r"\u0640+")
_ALEF_VARIANTS_RE = re.compile(r"[أإآٱ]")
_LATIN_RE = re.compile(r"[A-Za-z]+")
_WHITESPACE_RE = re.compile(r"\s+")

# Eastern Arabic-Indic & Persian digits -> Western ASCII digits
_DIGIT_TRANSLATION = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹",
    "01234567890123456789",
)

# Keep Arabic letters, Western digits, whitespace, '%' and '@'
_PUNCTUATION_RE = re.compile(r"[^\w\s%@]", flags=re.UNICODE)
_UNDERSCORE_RE = re.compile(r"_+")


@dataclass(frozen=True)
class ArabicNormalizerConfig:
    """Configuration flags for Arabic text normalization."""

    remove_diacritics: bool = True
    remove_tatweel: bool = True
    normalize_alef: bool = True
    normalize_alef_maksura: bool = True
    normalize_teh_marbuta: bool = False
    convert_eastern_digits: bool = True
    remove_punctuation: bool = True
    remove_latin: bool = True
    min_chars_after_norm: int = 2

    @classmethod
    def from_dict(cls, cfg: Optional[Mapping[str, Any]] = None) -> "ArabicNormalizerConfig":
        if not cfg:
            return cls()
        valid_keys = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in cfg.items() if k in valid_keys}
        return cls(**filtered)


class ArabicTextNormalizer:
    """Deterministic Arabic text normalizer shared by preprocessing and evaluation."""

    def __init__(self, config: Optional[ArabicNormalizerConfig] = None) -> None:
        self.config = config or ArabicNormalizerConfig()

    def normalize(self, text: Optional[str]) -> str:
        """Normalize a single Arabic string according to the locked protocol."""
        if text is None:
            return ""
        if not isinstance(text, str):
            text = str(text)

        # Unicode compatibility normalization
        s = unicodedata.normalize("NFKC", text)

        if self.config.remove_diacritics:
            s = _ARABIC_DIACRITICS_RE.sub("", s)

        if self.config.remove_tatweel:
            s = _TATWEEL_RE.sub("", s)

        if self.config.convert_eastern_digits:
            s = s.translate(_DIGIT_TRANSLATION)

        if self.config.normalize_alef:
            s = _ALEF_VARIANTS_RE.sub("ا", s)

        if self.config.normalize_alef_maksura:
            s = s.replace("ى", "ي")

        if self.config.normalize_teh_marbuta:
            s = s.replace("ة", "ه")

        if self.config.remove_latin:
            s = _LATIN_RE.sub(" ", s)

        if self.config.remove_punctuation:
            s = _PUNCTUATION_RE.sub(" ", s)
            s = _UNDERSCORE_RE.sub(" ", s)

        s = _WHITESPACE_RE.sub(" ", s).strip()
        return s

    def normalize_batch(self, texts: Iterable[Optional[str]]) -> List[str]:
        """Normalize a batch of strings."""
        return [self.normalize(t) for t in texts]

    def is_valid(self, text: Optional[str]) -> bool:
        """Return True if normalized text meets minimum non-empty character length."""
        norm = self.normalize(text)
        return len(norm) >= self.config.min_chars_after_norm


_DEFAULT_NORMALIZER = ArabicTextNormalizer()


def normalize_arabic(
    text: Optional[str],
    config: Optional[ArabicNormalizerConfig] = None,
) -> str:
    """Convenience function to normalize Arabic text with default or custom config."""
    if config is None:
        return _DEFAULT_NORMALIZER.normalize(text)
    return ArabicTextNormalizer(config).normalize(text)
