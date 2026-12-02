"""Real tokenizer counts for chunk sizes, replacing the 4-characters-per-token estimate.

Equations, code and non-English text break the estimate. CHUNK_TOKENIZER names a
Hugging Face tokenizer (for example ``Qwen/Qwen3-Embedding-0.6B``, matching the
embedding model); ``estimate`` keeps the original behaviour. The tokenizer file is
downloaded once on first use and cached by the ``tokenizers`` library.
"""

from functools import lru_cache
from typing import Any

from research_paper_assistant.services.extraction import ExtractionError

ESTIMATE = "estimate"


class HuggingFaceTokenizer:
    def __init__(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer

    def offsets(self, text: str) -> list[tuple[int, int]]:
        encoding = self._tokenizer.encode(text, add_special_tokens=False)
        return [(int(start), int(end)) for start, end in encoding.offsets]


@lru_cache(maxsize=4)
def load_tokenizer(name: str) -> HuggingFaceTokenizer | None:
    """Return a tokenizer for ``name``, or None for the character estimate."""

    if name == ESTIMATE:
        return None
    try:
        from tokenizers import Tokenizer

        return HuggingFaceTokenizer(Tokenizer.from_pretrained(name))
    except Exception as exc:  # network, missing repository or invalid tokenizer file
        raise ExtractionError(
            f"Tokenizer {name!r} could not be loaded. Check CHUNK_TOKENIZER and network "
            "access to Hugging Face, or set CHUNK_TOKENIZER=estimate."
        ) from exc
