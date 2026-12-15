"""CoT compression tools. Heavy inference dependencies are loaded on demand."""

__version__ = "0.1.0"

from .extraction import Extractor
from .summary import asummarize, make_prompt, summarize

__all__ = ["Extractor", "make_prompt", "summarize", "asummarize"]
