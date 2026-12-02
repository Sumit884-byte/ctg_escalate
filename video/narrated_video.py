"""narrated_video: storyboard -> narrated, captioned MP4 (matplotlib frames + neural TTS + ffmpeg).

A storyboard is a Python file that defines scenes and calls `main()`:

    from narrated_video import Scene, S, main, bg, heading, txt, panel, theme
    def sc_title(fig, i, f):                      # i = index of the line being spoken, f = 0..1 through scene
        bg(fig, "dark")
        txt(fig, 0.5, 0.55, "My Project", 80, "extrabold", theme.WHITE, ha="center", k=0)
    SCENES = [Scene("title", [S("My Project."), S("It does one thing well.")], sc_title)]
    if __name__ == "__main__":
        main(SCENES, out="demo.mp4", target_s=90)

Design system
  - Fonts: Inter (text), JetBrains Mono (code), Font Awesome 6 Free Solid (icons), loaded from $NV_FONT_DIR
    (default ~/.cache/narrated-video/fonts); falls back to DejaVu Sans if missing.
  - Helpers take `k=<line index>`: the element appears when line k starts, with an eased fade + rise.
    `count(k, target)` gives a count-up value. `ctx` exposes t_line / t_scene for custom animation.
  - Scenes crossfade into each other; captions are a rounded lower-third pill.

CLI flags understood by main():
    --preview DIR         save stills (first and last line of every scene) instead of rendering
    --voice NAME          Kokoro voice (default af_heart). Try am_michael, bf_emma, bm_george, af_bella...
    --tts kokoro|say      TTS backend (say = macOS fallback, robotic)
    --audition "TEXT"     write one WAV per voice in --voices (comma list) to --preview DIR or ./audition
    --target SECONDS      override target length

Requirements: numpy, matplotlib, ffmpeg on PATH; Kokoro: `pip install kokoro-onnx soundfile` with
kokoro-v1.0.onnx + voices-v1.0.bin in $KOKORO_DIR (default ~/.cache/kokoro-onnx).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

SR = 24000  # Kokoro's native sample rate; everything is mixed at this rate
ENTRANCE_S = 0.8  # seconds over which entrance animations (fade/rise/count-up) play
XFADE_S = 0.35  # scene crossfade

theme = SimpleNamespace(
    BG="#f8fafc", SURFACE="#ffffff", LINE="#e2e8f0", INK="#0f172a", MUTED="#64748b", WHITE="#ffffff",
    NAVY="#1e3a8a", BLUE="#2563eb", RED="#dc2626", GREEN="#059669", AMBER="#d97706", PURPLE="#7c3aed",
    DARK_TOP="#0b1220", DARK_BOTTOM="#1e3a8a", DARK_MUTED="#a5b4cf", CAPTION_BG="#0f172a",
)

# Font Awesome 6 Free Solid code points (extend as needed)
ICONS = {
    "baby": "", "user-doctor": "", "stethoscope": "", "scale": "",
    "warning": "", "circle-check": "", "check": "", "xmark": "", "circle-xmark": "",
    "plug": "", "heart-pulse": "", "database": "", "lock": "", "wave": "",
    "user-nurse": "", "bell": "", "hospital": "", "terminal": "", "chart": "",
    "pregnant": "", "search": "", "flask": "", "brain": "", "gauge": "",
    "clock": "", "signal": "", "arrow-right": "", "wrench": "", "code": "",
    "eye": "", "bolt": "", "lightbulb": "", "rotate": "", "filter": "",
}

# ----------------------------------------------------------------------------------------- fonts
FONT_DIR = Path(os.environ.get("NV_FONT_DIR", Path.home() / ".cache" / "narrated-video" / "fonts"))
_FONT_FILES = {
    "regular": "Inter-Regular.ttf", "medium": "Inter-Medium.ttf", "semibold": "Inter-SemiBold.ttf",
    "bold": "Inter-Bold.ttf", "extrabold": "Inter-ExtraBold.ttf", "mono": "JetBrainsMono-Regular.ttf",
    "monobold": "JetBrainsMono-Bold.ttf", "icon": "fa-solid-900.otf",
}
_FONT_CACHE: dict = {}
for _f in _FONT_FILES.values():
    if (FONT_DIR / _f).exists():
        fm.fontManager.addfont(str(FONT_DIR / _f))
HAVE_FONTS = (FONT_DIR / _FONT_FILES["regular"]).exists()


def font(weight: str = "regular", size: float = 20) -> fm.FontProperties:
    """FontProperties for a weight: regular|medium|semibold|bold|extrabold|mono|monobold|icon."""
    path = FONT_DIR / _FONT_FILES[weight]
    if path.exists():
        return fm.FontProperties(fname=str(path), size=size)
    fallback = {"mono": "DejaVu Sans Mono", "monobold": "DejaVu Sans Mono"}.get(weight, "DejaVu Sans")
    w = "bold" if weight in ("bold", "extrabold", "semibold", "monobold") else "normal"
    return fm.FontProperties(family=fallback, weight=w, size=size)


# ----------------------------------------------------------------------------------------- animation ctx
ctx = SimpleNamespace(line=0, t_line=99.0, t_scene=99.0, frac=1.0)


def ease(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return 1 - (1 - x) ** 3  # ease-out cubic


def appear(k: int | None, delay: float = 0.0, dur: float = 0.45) -> float:
    """0..1 entrance progress of an element revealed at line k (None = always fully visible)."""
    if k is None or ctx.line > k:
        return 1.0
    if ctx.line < k:
        return 0.0
    return ease((ctx.t_line - delay) / dur)


def count(k: int | None, target: float, dur: float = ENTRANCE_S) -> float:
    """Count-up value toward target for an element revealed at line k."""
    return target * appear(k, dur=dur)


# ----------------------------------------------------------------------------------------- storyboard
@dataclass
class Scene:
    name: str
    lines: list[tuple[str, str]]  # (caption shown on screen, text spoken)
    draw: Callable  # draw(fig, line_index, fraction_through_scene)
    anim: bool = False  # True: redraw at 12 fps throughout (for continuous animation on f)


def S(caption: str, spoken: str | None = None) -> tuple[str, str]:
    """One narration line. `spoken` lets you spell things for the voice ("P H", "A U ROC")."""
    return (caption, spoken or caption)


# ----------------------------------------------------------------------------------------- drawing helpers
def bg(fig, kind: str = "light"):
    """Slide background: 'light' (flat) or 'dark' (vertical navy gradient with a soft glow)."""
    if kind == "light":
        fig.set_facecolor(theme.BG)
        return
    ax = fig.add_axes([0, 0, 1, 1], zorder=-10)
    ax.set_axis_off()
    h, w = 270, 480
    yy, xx = np.mgrid[0:h, 0:w]
    t = (yy / h)[..., None]
    top = np.array(matplotlib.colors.to_rgb(theme.DARK_TOP))
    bot = np.array(matplotlib.colors.to_rgb(theme.DARK_BOTTOM))
    img = top * (1 - t * 0.85) + bot * (t * 0.85)
    glow = np.exp(-(((xx - w * 0.82) / (w * 0.35)) ** 2 + ((yy - h * 0.15) / (h * 0.45)) ** 2))[..., None]
    img = np.clip(img + glow * np.array([0.06, 0.10, 0.22]), 0, 1)
    ax.imshow(img, aspect="auto", extent=[0, 1, 0, 1], origin="upper", interpolation="bilinear")


def txt(fig, x, y, s, size=20, weight="regular", color=None, ha="left", va="baseline", k=None, delay=0.0,
        rise=0.014, alpha=1.0, **kw):
    p = appear(k, delay)
    if p <= 0:
        return None
    return fig.text(x, y - rise * (1 - p), s, fontproperties=font(weight, size), color=color or theme.INK,
                    ha=ha, va=va, alpha=alpha * p, **kw)


def icon(fig, x, y, name, size=28, color=None, ha="center", va="center", k=None, delay=0.0, alpha=1.0):
    p = appear(k, delay)
    if p <= 0:
        return None
    glyph = ICONS.get(name, name)
    return fig.text(x, y - 0.012 * (1 - p), glyph, fontproperties=font("icon", size), color=color or theme.INK,
                    ha=ha, va=va, alpha=alpha * p)


def panel(fig, rect, k=None, delay=0.0, fc=None, ec=None, radius=0.035, shadow=True, glass=False, lw=1.2,
          accent=None):
    """Rounded card with a soft drop shadow. Returns an axes (transAxes coordinates) to draw inside,
    or None while hidden. glass=True gives a translucent card for dark slides. accent = left stripe colour."""
    p = appear(k, delay)
    if p <= 0:
        return None
    x, y, w, h = rect
    ax = fig.add_axes([x, y - 0.02 * (1 - p), w, h])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    aspect = (w * fig.get_figwidth()) / (h * fig.get_figheight())
    rs = radius / max(aspect, 1e-3) if aspect > 1 else radius
    face = matplotlib.colors.to_rgba(fc or (theme.WHITE if not glass else (1, 1, 1, 0.07)))
    edge = matplotlib.colors.to_rgba(ec or (theme.LINE if not glass else (1, 1, 1, 0.22)))
    face, edge = (*face[:3], face[3] * p), (*edge[:3], edge[3] * p)  # fade multiplies, never replaces, alpha
    box = FancyBboxPatch((0.004, 0.006), 0.992, 0.988, boxstyle=f"round,pad=0,rounding_size={rs:.4f}",
                         fc=face, ec=edge, lw=lw, transform=ax.transAxes, mutation_aspect=aspect, clip_on=False)
    if shadow and not glass:
        box.set_path_effects([pe.withSimplePatchShadow(offset=(0, -5), shadow_rgbFace=(0.06, 0.09, 0.16),
                                                       alpha=0.10 * p, rho=0.6)])
    ax.add_patch(box)
    if accent:
        ax.add_patch(FancyBboxPatch((0.004, 0.006), 0.012, 0.988, boxstyle="square,pad=0", fc=accent, ec="none",
                                    transform=ax.transAxes, alpha=p))
    ax._nv_alpha = p  # noqa: SLF001  (so callers can fade inner content)
    return ax


def ptxt(ax, x, y, s, size=18, weight="regular", color=None, ha="left", va="center", **kw):
    """Text inside a panel, faded with it."""
    if ax is None:
        return None
    return ax.text(x, y, s, fontproperties=font(weight, size), color=color or theme.INK, ha=ha, va=va,
                   transform=ax.transAxes, alpha=getattr(ax, "_nv_alpha", 1.0), **kw)


def picon(ax, x, y, name, size=26, color=None, ha="center", va="center"):
    if ax is None:
        return None
    return ax.text(x, y, ICONS.get(name, name), fontproperties=font("icon", size), color=color or theme.INK,
                   ha=ha, va=va, transform=ax.transAxes, alpha=getattr(ax, "_nv_alpha", 1.0))


def badge(ax, x, y, r, color, icon_name, size=24, bg_alpha=0.13):
    """Round icon badge inside a panel; r is in panel-height units, corrected for the panel's aspect ratio."""
    if ax is None:
        return
    pos, fig = ax.get_position(), ax.figure
    aspect = (pos.width * fig.get_figwidth()) / (pos.height * fig.get_figheight())
    p = getattr(ax, "_nv_alpha", 1.0)
    ax.add_patch(matplotlib.patches.Ellipse((x, y), 2 * r / aspect, 2 * r, transform=ax.transAxes,
                                            fc=matplotlib.colors.to_rgba(color, bg_alpha * p), ec="none"))
    picon(ax, x, y, icon_name, size, color)


def heading(fig, kicker: str, title: str, dark: bool = False, k: int | None = None):
    accent = theme.AMBER if dark else theme.BLUE
    p = appear(k)
    fig.add_artist(Rectangle((0.06, 0.895), 0.022 * p, 0.006, color=accent, transform=fig.transFigure))
    txt(fig, 0.06, 0.915, kicker.upper(), 15, "bold", accent, k=k)
    txt(fig, 0.06, 0.82, title, 40, "bold", theme.WHITE if dark else theme.INK, k=k, delay=0.05)


def pill(fig, x, y, text, color, icon_name=None, size=18, k=None, delay=0.0, ha="left", dark=False):
    """Rounded tag. (x, y) is the left-centre (ha='left') or centre (ha='center')."""
    p = appear(k, delay)
    if p <= 0:
        return None
    t = fig.text(x, y, ("      " if icon_name else "") + text, fontproperties=font("semibold", size), color=color,
                 ha=ha, va="center", alpha=p,
                 bbox=dict(boxstyle="round,pad=0.55,rounding_size=0.9",
                           fc=matplotlib.colors.to_rgba(color, (0.16 if dark else 0.10) * p),
                           ec=matplotlib.colors.to_rgba(color, 0.55 * p), lw=1.4))
    if icon_name:  # place the glyph in the reserved leading space, measured from the rendered text
        bb = t.get_window_extent(fig.canvas.get_renderer())
        fig.text(bb.x0 / fig.bbox.width + 0.003, y, ICONS[icon_name], fontproperties=font("icon", size * 0.9),
                 color=color, ha="left", va="center", alpha=p)
    return t


def stat_tile(fig, rect, value: str, label: str, source: str, color, icon_name=None, k=None, dark=False):
    """Big-number tile. `value` may contain '{}' and be paired with count-up via a callable; pass a str."""
    ax = panel(fig, rect, k=k, glass=dark)
    if ax is None:
        return None
    if icon_name:
        badge(ax, 0.5, 0.80, 0.085, color, icon_name, 26, bg_alpha=0.18)
    ptxt(ax, 0.5, 0.56, value, 60, "extrabold", color, ha="center")
    ptxt(ax, 0.5, 0.33, label, 18, "medium", theme.WHITE if dark else theme.INK, ha="center", linespacing=1.45)
    ptxt(ax, 0.5, 0.09, source, 11.5, "regular", theme.DARK_MUTED if dark else theme.MUTED, ha="center")
    return ax


def bullets(fig, items, k0=0, x=0.08, y0=0.68, dy=0.11, size=25, icon_name="check", color=None):
    """Icon bullets; item j appears at line k0 + j."""
    for j, item in enumerate(items):
        ic, txt_, c = (item if isinstance(item, tuple) else (icon_name, item, color or theme.BLUE))
        icon(fig, x, y0 - j * dy + 0.008, ic, size * 0.85, c, k=k0 + j)
        txt(fig, x + 0.03, y0 - j * dy, txt_, size, "medium", k=k0 + j, va="center")


def code_box(fig, lines, rect=(0.2, 0.42, 0.6, 0.2), size=22, k=None):
    ax = panel(fig, rect, k=k, fc="#0f172a", ec="#1e293b", shadow=True)
    if ax is None:
        return None
    for j, c in enumerate(["#ef4444", "#f59e0b", "#22c55e"]):
        ax.add_patch(matplotlib.patches.Circle((0.035 + j * 0.03, 0.86), 0.012, transform=ax.transAxes, fc=c,
                                               ec="none"))
    for j, ln in enumerate(lines):
        ax.text(0.04, 0.62 - j * (0.5 / max(len(lines), 1)), ln, fontproperties=font("mono", size),
                color="#a7f3d0", transform=ax.transAxes, va="center")
    return ax


def style_axes(ax, dark=False, grid=True):
    """Modern chart look: no top/right spines, light grid, Inter tick labels."""
    c = theme.DARK_MUTED if dark else theme.MUTED
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(theme.LINE if not dark else (1, 1, 1, 0.25))
    ax.tick_params(colors=c, labelsize=13, length=0, pad=6)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontproperties(font("regular", 13))
    if grid:
        ax.grid(color=theme.LINE if not dark else (1, 1, 1, 0.08), lw=1)
    ax.set_axisbelow(True)


# backwards-compatible helpers (v1 storyboards)
def header(fig, kicker, title):
    heading(fig, kicker, title)


def card(fig, x, y, w, h, color, title, body="", title_size=26, body_size=17, k=None):
    ax = panel(fig, (x, y, w, h), k=k, accent=color)
    ptxt(ax, 0.08, 0.68 if body else 0.5, title, title_size, "bold", color)
    if body:
        ptxt(ax, 0.08, 0.30, body, body_size, "regular", linespacing=1.4)
    return ax


# ----------------------------------------------------------------------------------------- TTS
class KokoroTTS:
    def __init__(self, voice="af_heart", lang="en-us"):
        from kokoro_onnx import Kokoro

        d = Path(os.environ.get("KOKORO_DIR", Path.home() / ".cache" / "kokoro-onnx"))
        model, voices = d / "kokoro-v1.0.onnx", d / "voices-v1.0.bin"
        if not model.exists() or not voices.exists():
            sys.exit(f"Kokoro model files missing in {d}. Download kokoro-v1.0.onnx and voices-v1.0.bin from "
                     "https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0")
        self.k = Kokoro(str(model), str(voices))
        self.voice, self.lang = voice, lang
        self.speed = 1.0

    def synth(self, text: str) -> np.ndarray:
        samples, sr = self.k.create(text, voice=self.voice, speed=float(self.speed), lang=self.lang)
        a = np.asarray(samples, np.float32)
        if sr != SR:
            a = np.interp(np.arange(0, len(a), sr / SR), np.arange(len(a)), a).astype(np.float32)
        return a

    def adjust(self, ratio: float):  # ratio > 1 means "speak faster"
        self.speed = float(np.clip(self.speed * ratio, 0.85, 1.25))


class SayTTS:
    """macOS `say` fallback. Note: sandboxes may silently block speech synthesis (empty output)."""

    def __init__(self, voice="Samantha"):
        self.voice, self.rate = voice, 180

    def synth(self, text: str) -> np.ndarray:
        with tempfile.TemporaryDirectory() as td:
            aiff, wav = Path(td) / "a.aiff", Path(td) / "a.wav"
            subprocess.run(["say", "-v", self.voice, "-r", str(self.rate), "-o", str(aiff), text], check=True)
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(aiff), "-ar", str(SR), "-ac", "1",
                            str(wav)], check=True)
            return read_wav(wav)

    def adjust(self, ratio: float):
        self.rate = int(round(self.rate * ratio))


def read_wav(path) -> np.ndarray:
    with wave.open(str(path)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768


def write_wav(path, a: np.ndarray):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(a, -1, 1) * 32767).astype(np.int16).tobytes())


def trim(a: np.ndarray, thresh=0.01, pad_s=0.04) -> np.ndarray:
    idx = np.flatnonzero(np.abs(a) > thresh)
    if len(idx) == 0:
        return a
    p = int(pad_s * SR)
    return a[max(0, idx[0] - p): idx[-1] + p]


def make_tts(kind: str, voice: str | None):
    if kind == "say":
        return SayTTS(voice or "Samantha")
    return KokoroTTS(voice or "af_heart")


# ----------------------------------------------------------------------------------------- rendering
@dataclass
class Settings:
    out: Path
    target_s: float
    fps: int = 24
    size: tuple[int, int] = (1920, 1080)
    gap_s: float = 0.32  # pause after each line
    scene_gap_s: float = 0.55  # extra pause after a scene's last line
    tail_s: float = 1.5  # silence left at the end
    captions: bool = True
    progress: bool = True


def _caption(fig, text):
    fig.text(0.5, 0.045, text, fontproperties=font("medium", 23), color="white", ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.62,rounding_size=1.0", fc=matplotlib.colors.to_rgba(theme.CAPTION_BG, 0.82),
                       ec="none"))


def _render(fig, sc: Scene, li, frac, tsec, st: Settings):
    fig.clf()
    fig.set_facecolor(theme.BG)
    sc.draw(fig, li, frac)
    if st.captions:
        _caption(fig, sc.lines[li][0])
    if st.progress:
        fig.add_artist(Rectangle((0, 0), tsec / st.target_s, 0.005, color=theme.AMBER, transform=fig.transFigure))
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba()).copy()


def _new_fig(st: Settings):
    plt.rcParams.update({"font.family": "Inter" if HAVE_FONTS else "DejaVu Sans", "text.color": theme.INK,
                         "axes.labelcolor": theme.INK, "xtick.color": theme.MUTED, "ytick.color": theme.MUTED,
                         "axes.edgecolor": theme.LINE})
    return plt.figure(figsize=(st.size[0] / 100, st.size[1] / 100), dpi=100, facecolor=theme.BG)


def preview(scenes, out_dir: Path, st: Settings):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig = _new_fig(st)
    for si, sc in enumerate(scenes):
        for li in sorted({0, len(sc.lines) - 1}):
            ctx.line, ctx.t_line, ctx.t_scene, ctx.frac = li, 99.0, 99.0, 0.95
            _render(fig, sc, li, 0.95, st.target_s * 0.4, st)
            fig.savefig(out_dir / f"{si:02d}_{sc.name}_{li}.png", dpi=50, facecolor=theme.BG)
    print(f"previews -> {out_dir}  (fonts: {'Inter/FontAwesome' if HAVE_FONTS else 'fallback DejaVu'})")


def _synth_all(scenes, tts):
    clips = []
    for sc in scenes:
        row = []
        for _, spoken in sc.lines:
            a = trim(tts.synth(spoken))
            if len(a) < SR * 0.2:
                sys.exit(f"TTS produced no audio for {spoken!r} (blocked by a sandbox?)")
            row.append(a)
        clips.append(row)
    return clips


def _length(clips, st):
    return sum(len(c) / SR + st.gap_s for row in clips for c in row) + st.scene_gap_s * len(clips)


def build(scenes, st: Settings, tts):
    if not HAVE_FONTS:
        print(f"warning: fonts not found in {FONT_DIR}; using DejaVu Sans (see SKILL.md setup)", flush=True)
    goal = st.target_s - st.tail_s
    clips = _synth_all(scenes, tts)
    for _ in range(4):
        T = _length(clips, st)
        if abs(T - goal) < 1.0 or (T < goal and getattr(tts, "speed", 1) <= 0.85):
            break
        speech = sum(len(c) / SR for row in clips for c in row)
        tts.adjust(speech / max(goal - (T - speech), 1.0))
        print(f"narration {T:.1f}s vs goal {goal:.1f}s -> re-synthesizing", flush=True)
        clips = _synth_all(scenes, tts)
    T = _length(clips, st)
    if T > st.target_s:
        sys.exit(f"narration {T:.1f}s exceeds target {st.target_s}s even at max speed: shorten the script")
    pace = f"speed {tts.speed:.2f}x" if hasattr(tts, "speed") else f"rate {tts.rate}"
    print(f"narration {T:.1f}s (target {st.target_s}s, {pace})", flush=True)

    timeline, audio, t = [], [], 0.0
    for si, sc in enumerate(scenes):
        for li, c in enumerate(clips[si]):
            last_scene_line = li == len(clips[si]) - 1
            dur = len(c) / SR + st.gap_s + (st.scene_gap_s if last_scene_line else 0)
            if si == len(scenes) - 1 and last_scene_line:
                dur = st.target_s - t
            timeline.append((si, li, t, t + dur))
            seg = np.zeros(int(round(dur * SR)), np.float32)
            seg[:len(c)] = c[:len(seg)]
            audio.append(seg)
            t += dur
    audio = np.concatenate(audio)
    audio *= 0.9 / max(np.abs(audio).max(), 1e-6)
    tmp = Path(tempfile.mkdtemp(prefix="narrated_video_"))
    wav = tmp / "narration.wav"
    write_wav(wav, audio)

    span = {}
    for si, _, a, b in timeline:
        s0, s1 = span.get(si, (a, b))
        span[si] = (min(s0, a), max(s1, b))
    st.out.parent.mkdir(parents=True, exist_ok=True)
    W, H = st.size
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
                           "-s", f"{W}x{H}", "-r", str(st.fps), "-i", "-", "-i", str(wav),
                           "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p",
                           "-af", "loudnorm=I=-16:TP=-1.5:LRA=11", "-ar", "48000",
                           "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", str(st.out)],
                          stdin=subprocess.PIPE)
    fig = _new_fig(st)
    key, buf, ti, renders = None, None, 0, 0
    prev_scene_last, cur_scene = None, -1
    ent_steps = int(ENTRANCE_S * st.fps) + 1
    for fi in range(int(st.target_s * st.fps)):
        tsec = fi / st.fps
        while ti < len(timeline) - 1 and tsec >= timeline[ti][3]:
            ti += 1
        si, li, l0, _ = timeline[ti]
        sc = scenes[si]
        s0, s1 = span[si]
        if si != cur_scene:
            prev_scene_last, cur_scene = buf, si
        frac = (tsec - s0) / max(s1 - s0, 1e-6)
        ctx.line, ctx.t_line, ctx.t_scene, ctx.frac = li, tsec - l0, tsec - s0, frac
        k = (si, li, round(frac * (s1 - s0) * 12) if sc.anim else 0, min(int((tsec - l0) * st.fps), ent_steps),
             int(tsec / st.target_s * 400) if st.progress else 0)
        if k != key:
            buf, key = _render(fig, sc, li, frac, tsec, st), k
            renders += 1
        out = buf
        if prev_scene_last is not None and tsec - s0 < XFADE_S:
            a = ease((tsec - s0) / XFADE_S)
            out = (prev_scene_last.astype(np.float32) * (1 - a) + buf.astype(np.float32) * a).astype(np.uint8)
        ff.stdin.write(out.tobytes())
    ff.stdin.close()
    if ff.wait() != 0:
        sys.exit("ffmpeg failed")
    print(f"rendered {renders} unique frames, {st.target_s:.0f}s -> {st.out}")
    return timeline


def audition(text: str, voices: list[str], out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    for v in voices:
        a = trim(KokoroTTS(v).synth(text))
        write_wav(out_dir / f"{v}.wav", a)
        print(f"{out_dir / (v + '.wav')}  {len(a) / SR:.1f}s")


def main(scenes, out, target_s: float, voice: str = "af_heart", tts: str = "kokoro", **settings):
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", type=Path)
    ap.add_argument("--voice", default=voice)
    ap.add_argument("--tts", default=tts, choices=["kokoro", "say"])
    ap.add_argument("--target", type=float, default=target_s)
    ap.add_argument("--audition")
    ap.add_argument("--voices", default="af_heart,af_bella,am_michael,am_fenrir,bf_emma,bm_george")
    a = ap.parse_args()
    st = Settings(out=Path(out), target_s=a.target, **settings)
    if a.audition:
        return audition(a.audition, a.voices.split(","), a.preview or Path("audition"))
    if a.preview:
        return preview(scenes, a.preview, st)
    return build(scenes, st, make_tts(a.tts, a.voice))
