"""Step 2: cut long text into overlapping pieces."""
import re

# Approximation: a word or a punctuation mark counts as one token.
TOKEN = re.compile(r"\w+|[^\w\s]")


def chunk_text(text: str, size: int = 500, overlap: int = 50) -> list[str]:
    if not 0 <= overlap < size:
        raise ValueError("overlap must be at least 0 and smaller than size")
    spans = [m.span() for m in TOKEN.finditer(text)]
    chunks = []
    for start in range(0, len(spans), size - overlap):
        window = spans[start:start + size]
        chunks.append(text[window[0][0]:window[-1][1]])
        if start + size >= len(spans):
            break
    return chunks
