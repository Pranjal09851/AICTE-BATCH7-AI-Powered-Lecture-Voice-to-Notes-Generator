import re
from typing import List

# basic cleaning utilities

FILLERS = [r"\bum\b", r"\buh\b", r"\byou know\b", r"\blike\b"]


def clean_text(text: str) -> str:
    """Performs simple cleaning on a transcript.

    - removes filler words defined in FILLERS
    - collapses multiple spaces
    - trims leading/trailing whitespace
    """
    for pattern in FILLERS:
        text = re.sub(pattern, "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def chunk_text(text: str, max_chars: int = 3000) -> List[str]:
    """Split a long text into chunks suitable for LLM context windows.

    This naive implementation splits on sentence boundaries when possible.
    """
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks: List[str] = []
    current = []
    count = 0
    for sent in sentences:
        if count + len(sent) + 1 > max_chars and current:
            chunks.append(" ".join(current))
            current = []
            count = 0
        current.append(sent)
        count += len(sent) + 1
    if current:
        chunks.append(" ".join(current))
    return chunks


if __name__ == "__main__":
    sample = "This is an example. Um I mean this is just a test. You know, the system works."
    print(clean_text(sample))
    print(chunk_text(" ".join([sample] * 50)))
