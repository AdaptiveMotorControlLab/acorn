"""HTML tables of decoded versus target sentences with character-level error marks.

Pure Python (no matplotlib). The markup uses inline styles, inherited text colour and
translucent borders, so it reads well in light and dark Jupyter, VS Code and Colab themes.
"""

from __future__ import annotations

import html
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from acorn.viz.palette import ACORN, color_for, display_name

__all__ = [
    "align_chars",
    "prediction_comparison_html",
    "predictions_html",
    "show_prediction_comparison",
    "show_predictions",
]

_MARK = (
    f"background:rgba(255,85,187,0.38);box-shadow:inset 0 -2px 0 {ACORN};"
    "border-radius:2px;padding:0 1px;"
)
_MISSING = (
    f"box-shadow:inset 0 -2px 0 {ACORN};border-radius:2px;padding:0 1px;"
    "opacity:0.75;text-decoration:line-through;"
)
_BORDER = "1px solid rgba(128,128,128,0.35)"
_MONO = "ui-monospace,SFMono-Regular,Menlo,Consolas,'DejaVu Sans Mono',monospace"


def align_chars(ref: Sequence[str], hyp: Sequence[str]) -> list[tuple[str, str | None, str | None]]:
    """Levenshtein alignment of two sequences.

    Returns ``(op, ref_token, hyp_token)`` triples where ``op`` is ``"match"``,
    ``"sub"``, ``"ins"`` (extra token in ``hyp``) or ``"del"`` (token missing from ``hyp``).
    """
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    out: list[tuple[str, str | None, str | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            op = "match" if ref[i - 1] == hyp[j - 1] else "sub"
            out.append((op, ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            out.append(("del", ref[i - 1], None))
            i -= 1
        else:
            out.append(("ins", None, hyp[j - 1]))
            j -= 1
    out.reverse()
    return out


def _default_normalize(text: str) -> str:
    from acorn.lm.normalize import normalize_nlp

    return normalize_nlp(str(text)).lower()


def _cell_char(ch: str) -> str:
    return html.escape(ch)


def _decoded_html(ops: list[tuple[str, str | None, str | None]], *, sep: str = "") -> str:
    parts: list[str] = []
    for op, ref_ch, hyp_ch in ops:
        if op == "match":
            parts.append(_cell_char(hyp_ch or ""))
        elif op == "del":
            shown = "·" if ref_ch == " " else html.escape(ref_ch or "")
            parts.append(f'<span style="{_MISSING}">{shown}</span>')
        else:
            parts.append(f'<span style="{_MARK}">{_cell_char(hyp_ch or "")}</span>')
    return sep.join(parts)


def _error_rate(ops: list[tuple[str, str | None, str | None]]) -> float:
    n_ref = sum(1 for op, _, _ in ops if op != "ins")
    n_err = sum(1 for op, _, _ in ops if op != "match")
    return n_err / n_ref if n_ref else 0.0


def _table(title: str, rows: list[tuple[float, str, str]], metric: str) -> str:
    th = f"text-align:left;padding:4px 10px;border-bottom:{_BORDER};opacity:0.75;font-weight:600;"
    td = f"text-align:left;vertical-align:top;padding:4px 10px;border-bottom:{_BORDER};"
    head = (
        f'<tr><th style="{th}width:5em">{html.escape(metric)}</th>'
        f'<th style="{th}width:40%">Target</th><th style="{th}">Decoded</th></tr>'
    )
    body = "".join(
        f'<tr><td style="{td}font-variant-numeric:tabular-nums;">{err:.3f}</td>'
        f'<td style="{td}">{html.escape(ref)}</td>'
        f'<td style="{td}font-family:{_MONO};font-size:0.92em;line-height:1.5;'
        f'white-space:pre-wrap;word-break:break-word;">{dec}</td></tr>'
        for err, ref, dec in rows
    )
    caption = (
        f'<div style="font-weight:600;margin:14px 0 4px 0;">{html.escape(title)}</div>'
        if title
        else ""
    )
    return (
        f'{caption}<table style="border-collapse:collapse;width:100%;table-layout:fixed;'
        f'font-size:0.95em;"><thead>{head}</thead><tbody>{body}</tbody></table>'
    )


def _pick(indices: list[int], errors: list[float], n: int, order: str) -> list[int]:
    if order == "first":
        return indices[:n]
    if order == "worst":
        return sorted(indices, key=lambda i: (-errors[i], i))[:n]
    if order == "best":
        return sorted(indices, key=lambda i: (errors[i], i))[:n]
    raise ValueError("order must be 'first', 'best' or 'worst'")


def predictions_html(
    refs: Sequence[str],
    hyps: Sequence[str],
    *,
    n: int = 8,
    order: str = "first",
    n_seen: int | None = None,
    metric: str = "CER",
    errors: Sequence[float] | None = None,
    normalize: Callable[[str], str] | None = None,
    tokens: bool = False,
) -> str:
    """Build the HTML for :func:`show_predictions` (see there for the parameters)."""
    if len(refs) != len(hyps):
        raise ValueError(f"refs ({len(refs)}) and hyps ({len(hyps)}) must have the same length")
    norm: Callable[[str], str]
    if tokens:
        # Space-separated tokens (phonemes): align whole tokens, show them space-separated.
        def _norm_tokens(text: str) -> str:
            return " ".join(str(text).split())

        norm = _norm_tokens

        def units(text: str) -> list[str]:
            return norm(text).split(" ") if norm(text) else []

        sep = " "
    else:
        norm = normalize or _default_normalize

        def units(text: str) -> list[str]:
            return list(norm(text))

        sep = ""
    ops_all = [align_chars(units(r), units(h)) for r, h in zip(refs, hyps, strict=True)]
    errs = [float(e) for e in errors] if errors is not None else [_error_rate(o) for o in ops_all]
    if len(errs) != len(refs):
        raise ValueError("errors must have one value per sentence")

    def rows(indices: list[int]) -> list[tuple[float, str, str]]:
        return [
            (errs[i], norm(refs[i]), _decoded_html(ops_all[i], sep=sep))
            for i in _pick(indices, errs, n, order)
        ]

    everything = list(range(len(refs)))
    if n_seen is not None and 0 < n_seen < len(refs):
        body = _table("Seen days", rows(everything[:n_seen]), metric)
        body += _table("Unseen days", rows(everything[n_seen:]), metric)
    else:
        body = _table("", rows(everything), metric)
    unit = "token" if tokens else "character"
    legend = (
        '<div style="margin-top:8px;font-size:0.85em;opacity:0.8;">'
        f'<span style="{_MARK}">marked</span> wrong or extra {unit} &nbsp; '
        f'<span style="{_MISSING}">struck</span> missing {unit}</div>'
    )
    return f'<div class="acorn-predictions">{body}{legend}</div>'


def show_predictions(
    refs: Sequence[str],
    hyps: Sequence[str],
    *,
    n: int = 8,
    order: str = "first",
    n_seen: int | None = None,
    metric: str = "CER",
    errors: Sequence[float] | None = None,
    normalize: Callable[[str], str] | None = None,
    tokens: bool = False,
) -> Any:
    """Show decoded versus target sentences as an HTML table with error marks.

    Wrong or extra characters are highlighted in ACORN pink and missing characters are
    struck through. The table adapts to light and dark notebook themes.

    Parameters
    ----------
    refs, hyps : sequence of str
        Target and decoded sentences, in the same order.
    n : int, optional
        Rows to show (per section when ``n_seen`` splits seen and unseen days).
    order : {"first", "best", "worst"}, optional
        Which sentences to show: the first ones in the data (default, no cherry-picking),
        the lowest-error ones, or the highest-error ones.
    n_seen : int, optional
        Number of leading sentences from seen days; adds "Seen days" and "Unseen days"
        sections (see :func:`acorn.eval.sentence_errors`).
    metric : str, optional
        Name of the error column (``"CER"``, ``"PER"``, ``"WER"``).
    errors : sequence of float, optional
        Per-sentence errors to display; computed from the characters when omitted.
    normalize : callable, optional
        Text normalization applied before alignment (default: ACORN's text cleanup and
        lower-casing). Ignored when ``tokens`` is true.
    tokens : bool, optional
        Treat every sentence as space-separated tokens (e.g. the phoneme sequences that
        :func:`acorn.eval.sentence_errors` returns for speech) and align whole tokens
        instead of characters.

    Returns
    -------
    None or str
        The table is displayed and ``None`` returned when IPython is available;
        otherwise the HTML string is returned (see :func:`predictions_html` to always
        get the string).
    """
    markup = predictions_html(
        refs,
        hyps,
        n=n,
        order=order,
        n_seen=n_seen,
        metric=metric,
        errors=errors,
        normalize=normalize,
        tokens=tokens,
    )
    try:
        from IPython.display import HTML, display
    except ImportError:
        return markup
    shown = HTML(markup)
    display(shown)
    return None


def _spread(indices: list[int], n: int) -> list[int]:
    """``n`` evenly spaced items of ``indices`` (all of them when there are fewer)."""
    if n >= len(indices):
        return indices
    if n <= 1:
        return indices[:n]
    step = (len(indices) - 1) / (n - 1)
    return [indices[round(k * step)] for k in range(n)]


def _comparison_table(
    title: str,
    rows: list[tuple[int, str, list[tuple[float, str]]]],
    methods: list[str],
    metric: str,
) -> str:
    th = f"text-align:left;padding:4px 10px;border-bottom:{_BORDER};opacity:0.75;font-weight:600;"
    td = f"text-align:left;vertical-align:top;padding:4px 10px;border-bottom:{_BORDER};"
    mono = (
        f"font-family:{_MONO};font-size:0.92em;line-height:1.5;"
        "white-space:pre-wrap;word-break:break-word;"
    )
    head = f'<th style="{th}width:4.5em">#</th><th style="{th}width:26%">Target</th>'
    for name in methods:
        swatch = (
            f'<span style="display:inline-block;width:0.7em;height:0.7em;border-radius:50%;'
            f'background:{color_for(name)};margin-right:0.4em;"></span>'
        )
        head += f'<th style="{th}">{swatch}{html.escape(display_name(name))}</th>'
        head += f'<th style="{th}width:4.5em">{html.escape(metric)}</th>'
    body = ""
    for index, ref, cells in rows:
        body += (
            f'<tr><td style="{td}opacity:0.6;font-variant-numeric:tabular-nums;white-space:nowrap;">{index}</td>'
            f'<td style="{td}">{html.escape(ref)}</td>'
        )
        for err, decoded in cells:
            body += (
                f'<td style="{td}{mono}">{decoded}</td>'
                f'<td style="{td}font-variant-numeric:tabular-nums;">{err:.3f}</td>'
            )
        body += "</tr>"
    caption = (
        f'<div style="font-weight:600;margin:14px 0 4px 0;">{html.escape(title)}</div>'
        if title
        else ""
    )
    return (
        f'{caption}<table style="border-collapse:collapse;width:100%;table-layout:fixed;'
        f'font-size:0.95em;"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'
    )


def prediction_comparison_html(
    refs: Sequence[str],
    hyps: Mapping[str, Sequence[str]],
    *,
    n: int = 6,
    order: str = "first",
    n_seen: int | None = None,
    metric: str = "CER",
    errors: Mapping[str, Sequence[float]] | None = None,
    normalize: Callable[[str], str] | None = None,
    tokens: bool = False,
) -> str:
    """Build the HTML for :func:`show_prediction_comparison` (see there for the parameters)."""
    methods = list(hyps)
    if not methods:
        raise ValueError("hyps must hold at least one method")
    for name in methods:
        if len(hyps[name]) != len(refs):
            raise ValueError(
                f"hyps[{name!r}] ({len(hyps[name])}) and refs ({len(refs)}) must have the "
                "same length"
            )
    if errors is not None and set(errors) != set(methods):
        raise ValueError("errors must have one entry per method in hyps")
    norm: Callable[[str], str]
    if tokens:

        def _norm_tokens(text: str) -> str:
            return " ".join(str(text).split())

        norm = _norm_tokens

        def units(text: str) -> list[str]:
            return norm(text).split(" ") if norm(text) else []

        sep = " "
    else:
        norm = normalize or _default_normalize

        def units(text: str) -> list[str]:
            return list(norm(text))

        sep = ""
    ops = {
        name: [align_chars(units(r), units(h)) for r, h in zip(refs, hyps[name], strict=True)]
        for name in methods
    }
    errs = {
        name: [float(e) for e in errors[name]]
        if errors is not None
        else [_error_rate(o) for o in ops[name]]
        for name in methods
    }
    if any(len(errs[name]) != len(refs) for name in methods):
        raise ValueError("errors must have one value per sentence")
    lead = errs[methods[0]]

    def pick(indices: list[int]) -> list[int]:
        if order == "spread":
            return _spread(indices, n)
        return _pick(indices, lead, n, order)  # first / best / worst (by the first method)

    def rows(indices: list[int]) -> list[tuple[int, str, list[tuple[float, str]]]]:
        return [
            (
                i,
                norm(refs[i]),
                [(errs[name][i], _decoded_html(ops[name][i], sep=sep)) for name in methods],
            )
            for i in pick(indices)
        ]

    everything = list(range(len(refs)))
    if n_seen is not None and 0 < n_seen < len(refs):
        body = _comparison_table("Seen days", rows(everything[:n_seen]), methods, metric)
        body += _comparison_table("Unseen days", rows(everything[n_seen:]), methods, metric)
    else:
        body = _comparison_table("", rows(everything), methods, metric)
    unit = "token" if tokens else "character"
    legend = (
        '<div style="margin-top:8px;font-size:0.85em;opacity:0.8;">'
        f'<span style="{_MARK}">marked</span> wrong or extra {unit} &nbsp; '
        f'<span style="{_MISSING}">struck</span> missing {unit}</div>'
    )
    return f'<div class="acorn-predictions">{body}{legend}</div>'


def show_prediction_comparison(
    refs: Sequence[str],
    hyps: Mapping[str, Sequence[str]],
    *,
    n: int = 6,
    order: str = "first",
    n_seen: int | None = None,
    metric: str = "CER",
    errors: Mapping[str, Sequence[float]] | None = None,
    normalize: Callable[[str], str] | None = None,
    tokens: bool = False,
) -> Any:
    """Show the target sentences next to what each method decoded, with error marks.

    Like :func:`show_predictions`, but one decoded column (and its error) per method, so
    two models can be read against the same targets. Wrong or extra characters are
    highlighted and missing characters are struck through. The table adapts to light and
    dark notebook themes.

    Parameters
    ----------
    refs : sequence of str
        Target sentences.
    hyps : dict[str, sequence of str]
        ``{method name: decoded sentences}``, each in the order of ``refs``. Column
        headers use the paper spelling and colour of the method.
    n : int, optional
        Rows to show (per section when ``n_seen`` splits seen and unseen days).
    order : {"first", "spread", "best", "worst"}, optional
        Which sentences to show: the first ones in the data (default), ``n`` evenly spaced
        ones across the section (a deterministic sample that reaches the later days), or
        the lowest- or highest-error ones of the first method in ``hyps``.
    n_seen : int, optional
        Number of leading sentences from seen days; adds "Seen days" and "Unseen days"
        sections (see :func:`acorn.eval.sentence_errors`).
    metric : str, optional
        Name of the error columns (``"CER"``, ``"PER"``, ``"WER"``).
    errors : dict[str, sequence of float], optional
        Per-sentence errors to display for each method; computed from the characters
        when omitted.
    normalize : callable, optional
        Text normalization applied before alignment (default: ACORN's text cleanup and
        lower-casing). Ignored when ``tokens`` is true.
    tokens : bool, optional
        Treat every sentence as space-separated tokens (phonemes) and align whole tokens.

    Returns
    -------
    None or str
        The table is displayed and ``None`` returned when IPython is available;
        otherwise the HTML string is returned (see :func:`prediction_comparison_html`).
    """
    markup = prediction_comparison_html(
        refs,
        hyps,
        n=n,
        order=order,
        n_seen=n_seen,
        metric=metric,
        errors=errors,
        normalize=normalize,
        tokens=tokens,
    )
    try:
        from IPython.display import HTML, display
    except ImportError:
        return markup
    display(HTML(markup))
    return None
