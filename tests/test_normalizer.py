"""Unit tests for the shared Arabic text normalizer."""

from src.common.text_normalizer import (
    ArabicNormalizerConfig,
    ArabicTextNormalizer,
    normalize_arabic,
)


def test_diacritics_and_tatweel_removed():
    raw = "الذَّكَاءُ الاصْطِنَاعِيُّ — جَمِـــيلٌ!"
    assert normalize_arabic(raw) == "الذكاء الاصطناعي جميل"


def test_alef_and_alef_maksura_normalized():
    raw = "أحمد إبراهيم آمن على ٱلأرض إلى مستشفى"
    assert normalize_arabic(raw) == "احمد ابراهيم امن علي الارض الي مستشفي"


def test_eastern_and_persian_digits_converted():
    raw = "السنة ٢٠٢٦ ونسبة ٩٥% وعنوان @١٢۳"
    assert normalize_arabic(raw) == "السنة 2026 ونسبة 95% وعنوان @123"


def test_punctuation_removed_except_percent_and_at():
    raw = "مرحباً، كيف حالك؟ السعر 50% @user!"
    assert normalize_arabic(raw) == "مرحبا كيف حالك السعر 50% @"


def test_teh_marbuta_preserved_by_default_and_configurable():
    raw = "الجامعة المصرية"
    assert normalize_arabic(raw) == "الجامعة المصرية"

    cfg = ArabicNormalizerConfig(normalize_teh_marbuta=True)
    norm = ArabicTextNormalizer(cfg)
    assert norm.normalize(raw) == "الجامعه المصريه"


def test_empty_and_none_inputs():
    norm = ArabicTextNormalizer()
    assert norm.normalize(None) == ""
    assert norm.normalize("   ... !!!  ") == ""
    assert norm.is_valid("   ") is False
    assert norm.is_valid("مصر") is True
