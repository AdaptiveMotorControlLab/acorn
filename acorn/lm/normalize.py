"""Text cleanup before ``char_cer`` / ``wer``, as in the paper's language scorers.

Handwriting (NLP): ``>`` becomes a space, ``~`` a period, ``#`` is dropped. Speech: lowercase,
``"- "`` becomes a space, ``"--"`` is dropped and ``" '"`` becomes ``"'"``. Both keep their
punctuation, then strip and collapse runs of whitespace. With ``detach_punct=True`` (default),
NLP WER treats ``.`` ``,`` ``?`` ``!`` ``;`` ``:`` as their own words; apostrophes stay inside
tokens (``don't``). ``detach_punct=False`` keeps the plain whitespace split.
"""

from __future__ import annotations

_NLP_WORD_PUNCT = frozenset(".,?;:!")


def _collapse_spaces(text: str) -> str:
    return " ".join(text.split())


def normalize_nlp(text: str) -> str:
    return _collapse_spaces(text.replace(">", " ").replace("~", ".").replace("#", ""))


def normalize_speech(text: str) -> str:
    text = text.lower().replace("- ", " ").replace("--", "").replace(" '", "'")
    return _collapse_spaces(text)


def normalize_text(text: str, task_key: str) -> str:
    if task_key == "nlp":
        return normalize_nlp(text)
    if task_key == "speech":
        return normalize_speech(text)
    raise ValueError(f"Unknown task_key {task_key!r}")


def _detach_nlp_punct(token: str) -> list[str]:
    """Peel leading/trailing sentence punctuation into their own tokens."""
    if not token:
        return []
    leading: list[str] = []
    i = 0
    while i < len(token) and token[i] in _NLP_WORD_PUNCT:
        leading.append(token[i])
        i += 1
    j = len(token)
    while j > i and token[j - 1] in _NLP_WORD_PUNCT:
        j -= 1
    mid = token[i:j]
    trailing = [ch for ch in token[j:] if ch in _NLP_WORD_PUNCT]
    out = leading
    if mid:
        out.append(mid)
    out.extend(trailing)
    return out


def words(text: str, task_key: str, detach_punct: bool = True) -> list[str]:
    parts = normalize_text(text, task_key).split(" ")
    if task_key != "nlp" or not detach_punct:
        return parts
    out: list[str] = []
    for part in parts:
        out.extend(_detach_nlp_punct(part))
    return out


def cleanup_nbest_text(text: str) -> str:
    """Hypothesis cleanup inside CORP ``gpt2_lm_decode`` before neural scoring."""
    hyp = text.strip()
    hyp = hyp.replace(">", "")
    hyp = hyp.replace("  ", " ")
    hyp = hyp.replace(" ,", ",")
    hyp = hyp.replace(" .", ".")
    hyp = hyp.replace(" ?", "?")
    return hyp
