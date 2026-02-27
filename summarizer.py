from typing import List, Callable

# you can choose between OpenAI API or local transformers models

def generate_summary(text: str, openai_client=None, model: str = "gpt-4o-mini") -> str:
    """Ask an LLM to summarise the lecture into bullets.

    This uses the ChatCompletion API directly. ``openai_client`` may be the
    ``openai`` module or a custom client object with similar interface.
    """
    if openai_client is None:
        import openai
        openai_client = openai

    prompt = f"""
Summarize the following lecture into structured bullet points.
Focus on key concepts and definitions.

Lecture:
{text}
"""
    response = openai_client.ChatCompletion.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    return response.choices[0].message.content.strip()


def summarize_with_transformers(text: str, model_name: str = "facebook/bart-large-cnn") -> str:
    """Use Hugging Face transformers for local summarization (fallback)."""
    from transformers import pipeline
    summarizer = pipeline("summarization", model=model_name)
    summary = summarizer(text, max_length=200, min_length=30, do_sample=False)
    return summary[0]['summary_text']


def chunk_text(text: str, max_tokens: int = 1500) -> List[str]:
    """Split text into word‑based chunks for LLM windows.

    This simple implementation splits on whitespace and groups every
    ``max_tokens`` words. You may replace it with a tokenizer-based
    implementation if you need exact token counts.
    """
    words = text.split()
    chunks: List[str] = []
    for i in range(0, len(words), max_tokens):
        chunks.append(" ".join(words[i : i + max_tokens]))
    return chunks


def combine_chunk_summaries(
    chunks: List[str], summary_func: Callable[[str], str], recurse: bool = True
) -> str:
    """Create a single summary from multiple chunk summaries.

    If ``recurse`` is True the combined text will be summarised again to
    reduce redundancy and stay within context windows.
    """
    partials: List[str] = []
    for chunk in chunks:
        partials.append(summary_func(chunk))

    combined = "\n".join(partials)
    if recurse and len(combined.split()) > 1500:
        # recursively summarise the concatenated partials
        return summary_func(combined)
    return combined


if __name__ == "__main__":
    # basic smoke test
    text = "This is a long document. " * 100
    print(generate_summary(text[:1000]))


if __name__ == "__main__":
    # simple test
    text = "This is a long document. " * 100
    print(summarize_with_transformers(text[:1000]))
