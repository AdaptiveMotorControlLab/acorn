"""Live view of a language decoder at work, one figure redrawn in place while a stream is decoded."""

from __future__ import annotations

import base64
import io
import time
from typing import Any

import numpy as np

from acorn.viz.palette import ACORN, ACORN_DARK, ACORN_MULTI, INK, MUTED, style_context

__all__ = ["LiveDecoding"]

# How the handwriting vocabulary is written out: ``>`` is the space and ``~`` the full stop.
_READABLE = {">": " ", "~": "."}
_GRID = "#E4E7EB"
_PANEL = "#F6F7F9"
# Activity above an electrode's average, from white through the ACORN colours.
_ACTIVITY = ("#FFFFFF", "#FFE3F3", ACORN_MULTI, ACORN, ACORN_DARK, "#5B1140")
_MONO = "DejaVu Sans Mono"
_LEFT, _WIDTH = 0.062, 0.913  # the panels share their left edge and their width


def _wrap(text: str, width: int = 44) -> list[str]:
    """Break ``text`` into lines at spaces. The lines joined give ``text`` back."""
    lines, line = [], ""
    for word in text.replace(" ", " \0").split("\0"):
        if line and len((line + word).rstrip()) > width:
            lines.append(line)
            line = ""
        line += word
    return [*lines, line]


class LiveDecoding:
    """Live view of a language decoder reading a stream.

    The figure is redrawn in place on every :meth:`update`. The neural activity of the last few
    seconds enters from the right, each decoded symbol sits under the moment it was produced,
    the text grows below, and a small panel tracks the latency of the updates against the time
    between two model steps. Symbols newer than ``settle_s`` are drawn in the ACORN colour
    while the model is still reading them. :meth:`replay` then swaps the live figure for a
    recording of it, which is what a saved notebook keeps.

    Parameters
    ----------
    session : acorn.data.SequenceSession
        Gives the vocabulary and the blank index.
    labels : sequence of int, optional
        Target of the stream (for example ``session.test.labels[i]``), shown as the prompt.
    n_bins : int
        Length of the whole stream in time bins, for the clock and the progress bar.
    bin_s : float
        Duration of one time bin in seconds.
    kernel, stride : int, optional
        Patch length and step of the model, in time bins. The model makes one output step
        every ``stride`` bins. The defaults are those of the language recipes.
    window_s : float, optional
        Seconds of activity on screen.
    settle_s : float, optional
        Symbols produced from the last ``settle_s`` seconds are drawn as still being read.
    title : str, optional
        Heading of the figure.

    Attributes
    ----------
    prompt, text : str
        The target and the text decoded so far.
    latency_ms : list of float
        Latency of every update.

    Examples
    --------
    >>> screen = viz.LiveDecoding(session, labels, n_bins=len(x), bin_s=0.02)  # doctest: +SKIP
    >>> for received, logits, latency_ms in decode(stream(x)):  # doctest: +SKIP
    ...     screen.update(received, logits, latency_ms)
    >>> screen.replay()  # doctest: +SKIP
    """

    def __init__(
        self,
        session: Any,
        labels: Any = None,
        *,
        n_bins: int,
        bin_s: float,
        kernel: int = 32,
        stride: int = 4,
        window_s: float = 8.0,
        settle_s: float = 1.5,
        title: str = "Real-time decoding",
    ):
        if n_bins <= 0 or bin_s <= 0:
            raise ValueError("n_bins and bin_s must be positive")
        self.vocab = [_READABLE.get(str(symbol), str(symbol)) for symbol in session.vocab]
        self.blank = int(session.blank_index)
        self._sep = "" if all(len(symbol) == 1 for symbol in self.vocab[1:]) else " "
        self.prompt = (
            self._sep.join(self.vocab[int(i)] for i in labels) if labels is not None else ""
        )
        self.text = ""
        self.latency_ms: list[float] = []
        self.n_bins, self.bin_s = int(n_bins), float(bin_s)
        self.kernel, self.stride = int(kernel), int(stride)
        self.window_s, self.settle_s = float(window_s), float(settle_s)
        self.step_ms = 1000.0 * self.stride * self.bin_s
        self._window_bins = round(self.window_s / self.bin_s)
        self._seconds: list[float] = []
        self._frames: list[tuple[float, bytes]] = []
        self._handle: Any = None
        with style_context():
            self._build(title)

    # ------------------------------------------------------------------ the figure

    def _build(self, title: str) -> None:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.colors import LinearSegmentedColormap
        from matplotlib.figure import Figure
        from matplotlib.patches import Rectangle

        fig = self.fig = Figure(figsize=(11, 6.3), dpi=100, facecolor="white")
        FigureCanvasAgg(fig)

        # Header with the status, the title, the clock and a progress bar.
        self._status = fig.text(_LEFT, 0.945, "", fontsize=11, fontweight="bold", va="center")
        fig.text(0.135, 0.945, title, fontsize=15, fontweight="bold", color=INK, va="center")
        self._clock = fig.text(
            _LEFT + _WIDTH,
            0.945,
            "",
            fontsize=10.5,
            color=MUTED,
            family=_MONO,
            ha="right",
            va="center",
        )
        fig.add_artist(Rectangle((_LEFT, 0.905), _WIDTH, 0.006, color=_GRID, lw=0))
        self._progress: Any = fig.add_artist(
            Rectangle((_LEFT, 0.905), 0.0, 0.006, color=ACORN, lw=0)
        )

        # Neural activity, entering from the right.
        ax = self._ax_activity = fig.add_axes((_LEFT, 0.485, _WIDTH, 0.37))
        self._image = ax.imshow(
            np.zeros((2, 2)),
            aspect="auto",
            interpolation="nearest",
            cmap=LinearSegmentedColormap.from_list("acorn_activity", _ACTIVITY),
            vmin=0.0,
            vmax=1.3,
            extent=(-self.window_s, 0, 1, 0),
        )
        ax.set_ylabel("Neural feature (channel)", color=MUTED)
        ax.tick_params(axis="x", bottom=False, labelbottom=False)
        ax.tick_params(axis="y", length=0, labelsize=8.5, colors=MUTED)
        ax.grid(False)
        ax.set_title(
            "Neural activity entering the model", loc="left", fontsize=10.5, color=MUTED, pad=6
        )
        ax.axvline(0, color=ACORN, lw=3)

        # Decoded symbols, each under the moment it was produced.
        ax = fig.add_axes((_LEFT, 0.385, _WIDTH, 0.085))
        ax.set_xlim(-self.window_s, 0)
        ax.set_ylim(0, 1)
        ax.axvspan(-self.settle_s, 0, color=ACORN, alpha=0.10, lw=0)
        ax.axvline(0, color=ACORN, lw=3)
        ax.set_yticks([])
        ax.set_ylabel(
            "Decoded", color=MUTED, fontsize=9, rotation=0, ha="right", va="center", labelpad=6
        )
        ticks = np.arange(-self.window_s, 0.1, 2.0)
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{-t:.0f} s ago" for t in ticks[:-1]] + ["now"])
        ax.tick_params(axis="x", length=0, labelsize=8.5, colors=MUTED)
        ax.grid(False)
        for side in ("top", "left", "right"):
            ax.spines[side].set_visible(False)
        self._symbols = [
            ax.text(0, 0.5, "", fontsize=15, fontweight="bold", family=_MONO, ha="center",
                    va="center", clip_on=True)
            for _ in range(48)
        ]  # fmt: skip

        # Prompt and decoded text.
        ax = fig.add_axes((_LEFT, 0.045, 0.64, 0.265))
        ax.set_axis_off()
        ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, color=_PANEL, lw=0))
        label: dict[str, Any] = {"fontsize": 8.5, "fontweight": "bold", "va": "center"}
        body: dict[str, Any] = {"fontsize": 16, "family": _MONO, "va": "top"}
        ax.text(0.03, 0.87, "Prompt", color=MUTED, **label)
        ax.text(0.03, 0.77, "\n".join(_wrap(self.prompt)), color="#8B929B", **body)
        ax.text(0.03, 0.43, "Decoded live", color=ACORN_DARK, **label)
        self._settled = ax.text(0.03, 0.33, "", color=INK, fontweight="bold", **body)
        self._newest = ax.text(0.03, 0.33, "", color=ACORN, fontweight="bold", **body)

        # Latency of the updates.
        ax = self._ax_latency = fig.add_axes((0.765, 0.085, 0.21, 0.115))
        fig.text(0.765, 0.287, "Latency", color=MUTED, fontsize=8.5, fontweight="bold")
        self._rate = fig.text(0.975, 0.287, "", fontsize=8.5, color=MUTED, ha="right")
        self._latency = fig.text(
            0.765, 0.225, "", fontsize=24, fontweight="bold", color=INK, family=_MONO
        )
        (self._trace,) = ax.plot([], [], color=ACORN, lw=1.6)
        ax.axhline(self.step_ms, color=MUTED, lw=1, ls=(0, (4, 3)))
        ax.text(
            1.0, self.step_ms, f"next model step due at {self.step_ms:.0f} ms ", fontsize=7.5,
            color=MUTED, ha="right", va="bottom", transform=ax.get_yaxis_transform(),
        )  # fmt: skip
        ax.set_xlim(0, self.n_bins * self.bin_s)
        ax.tick_params(axis="both", length=0, labelsize=8, colors=MUTED)
        ax.set_xlabel("seconds into the stream", fontsize=8, color=MUTED, labelpad=2)
        ax.grid(False)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)

    # ------------------------------------------------------------------ updates

    def update(self, received: Any, logits: Any, latency_ms: float) -> None:
        """Draw the state of the stream after one update of the decoder.

        Parameters
        ----------
        received : array-like of shape (time bins, features)
            Everything that has arrived so far.
        logits : array-like of shape (steps, classes)
            The model's output for it, one row per model step. A torch tensor works too.
        latency_ms : float
            How long the model took for this update.
        """
        if hasattr(received, "detach"):
            received = received.detach().cpu().numpy()
        if hasattr(logits, "detach"):
            logits = logits.detach().float().cpu().numpy()
        received = np.asarray(received, dtype=np.float32)
        best = np.asarray(logits).argmax(axis=-1)
        n = len(received)
        now, done = n * self.bin_s, n >= self.n_bins

        # Greedy CTC merges repeats and drops blanks. A symbol is dated at the centre of its patch.
        first = np.flatnonzero((np.diff(best, prepend=-1) != 0) & (best != self.blank))
        symbols = [self.vocab[i] for i in best[first]]
        ages = [now - (self.stride * int(step) + self.kernel / 2) * self.bin_s for step in first]
        self.text = self._sep.join(symbols)
        self.latency_ms.append(float(latency_ms))
        self._seconds.append(now)

        with style_context():
            self._draw_header(now, done)
            self._draw_activity(received)
            self._draw_symbols(symbols, ages, done)
            self._draw_latency(now)
            self.fig.canvas.draw()
        self._show_frame()

    def _draw_header(self, now: float, done: bool) -> None:
        self._status.set_text("■ DONE" if done else "● LIVE")
        self._status.set_color(MUTED if done else ACORN)
        self._clock.set_text(f"{now:4.1f} s of {self.n_bins * self.bin_s:.1f} s")
        self._progress.set_width(_WIDTH * min(1.0, now / (self.n_bins * self.bin_s)))

    def _draw_activity(self, received: np.ndarray) -> None:
        from scipy.signal import lfilter

        # A running average over time, for the picture only. It uses no later time bins.
        recent = lfilter([0.25], [1, -0.75], received[-(self._window_bins + 40) :], axis=0)
        recent = recent[-self._window_bins :]
        window = np.full((self._window_bins, received.shape[1]), np.nan, dtype=np.float32)
        window[self._window_bins - len(recent) :] = recent
        self._image.set_data(window.T)
        self._image.set_extent((-self.window_s, 0, received.shape[1], 0))
        self._ax_activity.set_yticks([1, received.shape[1] // 2, received.shape[1]])

    def _draw_symbols(self, symbols: list[str], ages: list[float], done: bool) -> None:
        shown = [(s, -age) for s, age in zip(symbols, ages, strict=True) if age < self.window_s]
        shown = shown[-len(self._symbols) :]
        for artist, (symbol, x) in zip(self._symbols, shown, strict=False):
            artist.set_text("·" if symbol == " " else symbol)
            artist.set_x(x)
            settled = done or x < -self.settle_s
            artist.set_color(MUTED if symbol == " " else INK if settled else ACORN)
        for artist in self._symbols[len(shown) :]:
            artist.set_text("")

        # The text, with the part that is still being read in the ACORN colour.
        n_settled = len(symbols) if done else sum(age > self.settle_s for age in ages)
        text = self._sep.join(symbols)
        cut = len(self._sep.join(symbols[:n_settled])) + (len(self._sep) if n_settled else 0)
        settled_lines, newest_lines, count = [], [], 0
        for line in _wrap(text):
            k = min(max(cut - count, 0), len(line))
            settled_lines.append(line[:k])
            newest_lines.append(" " * k + line[k:])
            count += len(line)
        self._settled.set_text("\n".join(settled_lines))
        self._newest.set_text("\n".join(newest_lines) + ("" if done else "▌"))

    def _draw_latency(self, now: float) -> None:
        recent = float(np.median(self.latency_ms[-12:]))
        self._latency.set_text(f"{recent:.0f} ms" if recent >= 10 else f"{recent:.1f} ms")
        self._rate.set_text(f"{len(self.latency_ms) / max(now, 1e-6):.0f} updates per second")
        self._trace.set_data(self._seconds, self.latency_ms)
        top = max(1.3 * self.step_ms, 1.15 * max(self.latency_ms))
        self._ax_latency.set_ylim(0, top)
        self._ax_latency.set_yticks(
            [0, self.step_ms] if top < 3 * self.step_ms else [0, round(top, -2)]
        )

    # ------------------------------------------------------------------ display and recording

    def _show_frame(self) -> None:
        from PIL import Image

        canvas: Any = self.fig.canvas
        frame = Image.frombuffer("RGBA", canvas.get_width_height(), canvas.buffer_rgba())
        buffer = io.BytesIO()
        frame.convert("RGB").save(buffer, "jpeg", quality=88)
        if not self._frames:
            self._t0 = time.perf_counter()
        self._frames.append((time.perf_counter() - self._t0, buffer.getvalue()))
        self._push({"image/jpeg": base64.b64encode(buffer.getvalue()).decode()})

    def _push(self, bundle: dict[str, str]) -> None:
        try:
            from IPython.display import display
        except ImportError:  # pragma: no cover - outside a notebook nothing is shown
            return
        if self._handle is None:
            self._handle = display(bundle, raw=True, display_id=True)
        else:
            self._handle.update(bundle, raw=True)

    def replay(self, *, width: int = 880, limit_mb: float = 3.5) -> None:
        """Swap the live figure for a recording of it.

        The recording is an animated image that plays at the speed of the live run and is
        marked as a replay. Its frame rate and quality are lowered, if needed, until it is
        smaller than ``limit_mb``, so that a saved notebook stays light.
        """
        if not self._frames:
            raise ValueError("nothing to replay, call update() first")
        movie = b""
        for fps, quality in ((8, 45), (8, 30), (6, 30), (5, 25)):
            movie = self._movie(fps, width, quality)
            if len(movie) <= limit_mb * 2**20:
                break
        html = (
            '<figure style="margin:0">'
            '<img alt="Replay of the live run" style="width:100%;max-width:1100px" '
            f'src="data:image/webp;base64,{base64.b64encode(movie).decode()}">'
            f'<figcaption style="font:13px sans-serif;color:{MUTED};margin-top:2px">'
            "Replay of the live run, at the speed at which it happened. "
            "Run this cell to see it live.</figcaption></figure>"
        )
        self._push(
            {"text/html": html, "image/jpeg": base64.b64encode(self._frames[-1][1]).decode()}
        )

    def _movie(self, fps: int, width: int, quality: int) -> bytes:
        from PIL import Image, ImageDraw, ImageFont

        keep = [0]
        for i, (t, _) in enumerate(self._frames):
            if t - self._frames[keep[-1]][0] >= 1 / fps:
                keep.append(i)
        if keep[-1] != len(self._frames) - 1:
            keep.append(len(self._frames) - 1)
        stamps = [self._frames[i][0] for i in keep]
        durations = [
            max(20, round(1000 * (b - a))) for a, b in zip(stamps, stamps[1:], strict=False)
        ]
        durations.append(2500)  # hold the last frame before the loop restarts

        from matplotlib import font_manager

        font_file = font_manager.findfont("DejaVu Sans:bold")
        images = []
        for i in keep:
            image: Any = Image.open(io.BytesIO(self._frames[i][1]))
            height = round(width * image.height / image.width)
            image = image.resize((width, height), Image.Resampling.LANCZOS)
            # The status in the corner said LIVE or DONE. In the recording it says REPLAY.
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 0, round(0.132 * width), round(0.085 * height)), fill="white")
            draw.text(
                (round(_LEFT * width), round(0.055 * height)),
                "▶ REPLAY",
                fill=MUTED,
                anchor="lm",
                font=ImageFont.truetype(font_file, round(0.0115 * width)),
            )
            images.append(image)
        movie = io.BytesIO()
        images[0].save(
            movie,
            "webp",
            save_all=True,
            append_images=images[1:],
            duration=durations,
            loop=0,
            quality=quality,
            method=4,
        )
        return movie.getvalue()
