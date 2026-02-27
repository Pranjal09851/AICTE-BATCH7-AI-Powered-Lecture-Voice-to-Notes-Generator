import whisper
from typing import Optional, Dict, Any

# wrapper around Whisper ASR

def transcribe_audio(
    file_path: str,
    model_name: str = "base",
    language: Optional[str] = None,
    fp16: bool = True,
    **kwargs: Any,
) -> str:
    """Load a whisper model and transcribe an audio file to text.

    Parameters
    ----------
    file_path : str
        Path to the audio file (.mp3, .wav, etc.)
    model_name : str
        Whisper model size (tiny, base, small, medium, large).
    language : Optional[str]
        Force the language (e.g. "en", "hi"). If None, Whisper will
        attempt to detect automatically.
    fp16 : bool
        Use half precision. When running on CPU-only, set this to ``False``
        to avoid errors.
    **kwargs : Any
        Additional keyword args passed through to ``model.transcribe``

    Returns
    -------
    str
        Transcribed text.
    """
    # cache the model if you expect multiple calls
    model = whisper.load_model(model_name)
    options: Dict[str, Any] = {}
    if language:
        options["language"] = language
    options["fp16"] = fp16
    options.update(kwargs)
    result = model.transcribe(file_path, **options)
    return result.get("text", "")


def test_transcription(file_path: str, **kwargs):
    """Helper that prints a transcription and some diagnostics."""
    print("> Transcribing", file_path, kwargs)
    text = transcribe_audio(file_path, **kwargs)
    print(text)
    return text


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Quick transcription using Whisper")
    parser.add_argument("audio", help="Path to audio file to transcribe")
    parser.add_argument("--model", default="base", help="Whisper model to use")
    parser.add_argument("--language", help="Force language (eg. en, hi)")
    parser.add_argument("--no-fp16", dest="fp16", action="store_false", help="Disable fp16 inference (useful on CPU)")
    args = parser.parse_args()
    test_transcription(args.audio, model_name=args.model, language=args.language, fp16=args.fp16)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Quick transcription using Whisper")
    parser.add_argument("audio", help="Path to audio file to transcribe")
    parser.add_argument("--model", default="base", help="Whisper model to use")
    args = parser.parse_args()
    print(transcribe_audio(args.audio, args.model))
