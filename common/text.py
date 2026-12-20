from __future__ import annotations

import re
import string
import unicodedata

# Punctuation characters preserved by normalize_text().
ALLOWED_PUNCTUATION: frozenset[str] = frozenset({"@", "%"})

# ASCII punctuation; Unicode punctuation/symbol categories (P*, S*) are handled
# in _clean_chars(), covering Arabic punctuation such as ، ؛ ؟ « » as well.
_ASCII_PUNCTUATION: frozenset[str] = frozenset(string.punctuation)

# Arabic diacritics (tashkeel U+064B..U+065F, superscript alef U+0670)
# and tatweel / kashida (U+0640).
_DIACRITICS_AND_TATWEEL_RE = re.compile(r"[\u0640\u064B-\u065F\u0670]")

# Collapse any run of Unicode whitespace into a single ASCII space.
_WHITESPACE_RE = re.compile(r"\s+")

ARABIC_INDIC_DIGITS = "٠١٢٣٤٥٦٧٨٩"
ASCII_DIGITS = "0123456789"

# TODO(spec): verify against MBZUAI/artst_asr tokenizer.get_vocab().
# Default maps Arabic-Indic digits (٠-٩) to ASCII digits (0-9).
# To switch to Arabic-Indic digits instead, change this to:
#   DIGIT_MAP = str.maketrans(ASCII_DIGITS, ARABIC_INDIC_DIGITS)
DIGIT_MAP: dict[int, int] = str.maketrans(ARABIC_INDIC_DIGITS, ASCII_DIGITS)

# Arabic percent sign (U+066A) -> '%', applied before punctuation stripping.
_PERCENT_MAP: dict[int, str] = str.maketrans({"\u066a": "%"})

# Orthography note:
# normalize_text() intentionally does NOT alter alef/hamza forms (أ إ آ),
# alef maqsura (ى), or ta marbuta (ة). Only normalize_text_relaxed() folds
# them for the secondary relaxed metric.
_RELAXED_ORTHOGRAPHY_MAP: dict[int, str] = str.maketrans(
    {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ى": "ي",
        "ة": "ه",
    }
)


def _clean_chars(text: str) -> str:
    """Drop invisible format characters and replace punctuation/symbols with a space.

    - Unicode category ``Cf`` (zero-width joiners, LRM/RLM, BOM, bidi controls) is dropped.
    - ``ALLOWED_PUNCTUATION`` is kept.
    - ASCII punctuation and Unicode punctuation/symbol categories (``P*``, ``S*``)
      become a space, so neighbouring words are never merged. Whitespace is
      collapsed afterwards by the caller.
    """
    out: list[str] = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat == "Cf":
            continue
        if ch in ALLOWED_PUNCTUATION:
            out.append(ch)
        elif ch in _ASCII_PUNCTUATION or cat[0] in ("P", "S"):
            out.append(" ")
        else:
            out.append(ch)
    return "".join(out)


def normalize_text(s: str) -> str:
    """Normalize an Arabic transcript for training and evaluation.

    Steps:
    1. Unicode NFKC normalization (folds presentation forms such as ﻻ -> لا and
       composes alef + combining hamza). Must run before diacritic removal.
    2. Remove Arabic diacritics (U+064B..U+065F, U+0670) and tatweel (U+0640).
    3. Map the Arabic percent sign (U+066A) to ``'%'``.
    4. Drop format characters (category Cf); replace punctuation and symbols
       with a space, except ``'@'`` and ``'%'``.
    5. Map digits using ``DIGIT_MAP`` (default: Arabic-Indic -> ASCII).
    6. Collapse consecutive whitespace to a single space and strip both ends.

    Preserves alef/hamza forms (``أ إ آ``), ``ى``, and ``ة``.
    Idempotent: ``normalize_text(normalize_text(x)) == normalize_text(x)``.

    Args:
        s: Input transcript string.

    Returns:
        Normalized transcript string (may be empty if the input contained only
        whitespace, diacritics, tatweel, format characters, or punctuation).

    Raises:
        TypeError: If ``s`` is not a ``str`` (e.g., ``None`` or ``int``).
    """
    if not isinstance(s, str):
        raise TypeError(f"Expected str for normalize_text, got {type(s).__name__}")

    if not s:
        return ""

    text = unicodedata.normalize("NFKC", s)
    text = _DIACRITICS_AND_TATWEEL_RE.sub("", text)
    text = text.translate(_PERCENT_MAP)
    text = _clean_chars(text)
    text = text.translate(DIGIT_MAP)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def normalize_text_relaxed(s: str) -> str:
    """Apply ``normalize_text`` plus relaxed Arabic orthographic folding.

    Additional mappings (for secondary ``wer_relaxed`` / ``cer_relaxed`` only):
    - ``أ``, ``إ``, ``آ`` -> ``ا``
    - ``ى`` -> ``ي``
    - ``ة`` -> ``ه``

    Args:
        s: Input transcript string.

    Returns:
        Relaxed normalized transcript string.

    Raises:
        TypeError: If ``s`` is not a ``str``.
    """
    text = normalize_text(s)
    return text.translate(_RELAXED_ORTHOGRAPHY_MAP)


if __name__ == "__main__":
    test_cases = [
        # (input, expected_normalized)
        ("السَّلَامُ عَلَيْكُمْ", "السلام عليكم"),
        ("مــــرحـــبـا", "مرحبا"),
        ("لديّ ٣ كتب و 25 قلمًا", "لدي 3 كتب و 25 قلما"),
        ("مرحبا، كيف حالك؟ «جيد»؛ الحمد لله!", "مرحبا كيف حالك جيد الحمد لله"),
        ("تواصل عبر @user بنسبة 95%", "تواصل عبر @user بنسبة 95%"),
        ("   أحمد\t\tإلى\nآسيا   مُستَشْفَى   مدرسة   ", "أحمد إلى آسيا مستشفى مدرسة"),
        ("  ،؛؟!  \u0640\u064e\u0651  ", ""),
        # Punctuation must separate words, not merge them.
        ("كلمة،كلمة", "كلمة كلمة"),
        ("جيد...لكن-مقبول", "جيد لكن مقبول"),
        # Invisible format characters (LRM/RLM, ZWNJ) are dropped.
        ("مرحبا\u200f \u200cبكم", "مرحبا بكم"),
        # Presentation form lam-alef (U+FEFB) is folded by NFKC (written as an
        # escape so editors/chat apps cannot silently normalize the test itself).
        ("\ufefb شيء", "لا شيء"),
        # Arabic percent sign becomes '%'.
        ("بنسبة ٩٥\u066a", "بنسبة 95%"),
        # Alef + combining hamza is composed by NFKC and must not be stripped.
        ("\u0627\u0654حمد", "أحمد"),
    ]

    for raw, expected in test_cases:
        actual = normalize_text(raw)
        assert actual == expected, f"Failed for {raw!r}: expected {expected!r}, got {actual!r}"
        assert (
            normalize_text(actual) == actual
        ), f"Idempotence failed for {raw!r}: {actual!r} -> {normalize_text(actual)!r}"

    # Verify relaxed normalization separately.
    assert normalize_text_relaxed("أحمد إلى آسيا مستشفى مدرسة") == "احمد الي اسيا مستشفي مدرسه"

    # Verify empty string and non-string handling.
    assert normalize_text("") == ""
    assert normalize_text("   \n\t  ") == ""
    try:
        normalize_text(None)  # type: ignore[arg-type]
    except TypeError:
        pass
    else:
        raise AssertionError("Expected TypeError for None input")

    print("OK")