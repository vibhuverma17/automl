"""Draw the animated GIF used by the README and docs/index.html.

    uv run --with pillow python docs/gifs/make_gifs.py
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
W, H, S = 840, 360, 2
BG, INK, MUTED, PANEL, EDGE = "#ffffff", "#1f2328", "#656d76", "#f6f8fa", "#d0d7de"
IDLE, ACTIVE, DONE, TEST = "#eef1f4", "#f76707", "#8fb4ff", "#2da44e"
FONTS = ["/System/Library/Fonts/SFNS.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
STEPS = ["Prepare", "Pick a model", "Cross-validate", "Rank"]
# 5-fold AUC of five models from experiments/tabular/pycaret/results, in the order they are tried here
MODELS = [("Decision tree", .653), ("Random forest", .824), ("Logistic regression", .844), ("LightGBM", .835), ("Gradient boosting", .846)]


def font(size: int):
    path = next((p for p in FONTS if Path(p).exists()), None)
    return ImageFont.truetype(path, size * S) if path else ImageFont.load_default(size=size * S)


def frame(active: int, board: list[tuple[str, float]], caption: str, test: bool = False) -> Image.Image:
    img = Image.new("RGB", (W * S, H * S), BG)
    d = ImageDraw.Draw(img)

    def text(x, y, s, size=15, fill=INK, anchor="mm"):
        d.text((x * S, y * S), s, font=font(size), fill=fill, anchor=anchor)

    def box(x0, y0, x1, y1, fill, edge=EDGE):
        d.rounded_rectangle([x0 * S, y0 * S, x1 * S, y1 * S], radius=8 * S, fill=fill, outline=edge, width=S)

    text(28, 26, "What an AutoML search does", 21, anchor="lm")
    for i, name in enumerate(STEPS):
        x = 110 + i * 155
        on = i == active
        box(x - 65, 58, x + 65, 98, ACTIVE if on else IDLE, ACTIVE if on else EDGE)
        text(x, 78, name, 14, "#ffffff" if on else INK)
        if i < 3:
            d.line([(x + 68) * S, 78 * S, (x + 87) * S, 78 * S], fill=MUTED, width=2 * S)
    box(665, 58, 812, 98, TEST if test else IDLE, TEST if test else EDGE)
    text(738, 78, "Test once", 14, "#ffffff" if test else MUTED)

    text(28, 122, "Leaderboard (cross-validated AUC)", 13, MUTED, "lm")
    for r, (name, score) in enumerate(sorted(board, key=lambda b: -b[1])):
        y = 146 + r * 30
        width = (score - .5) / .4 * 480
        text(185, y, name, 14, anchor="rm")
        d.rounded_rectangle([200 * S, (y - 9) * S, (200 + width) * S, (y + 9) * S], radius=4 * S,
                            fill=(TEST if test else ACTIVE) if r == 0 and (test or active == 3) else DONE)
        text(210 + width, y, f"{score:.3f}", 13, MUTED, "lm")
    d.rounded_rectangle([24 * S, 302 * S, (W - 24) * S, 346 * S], radius=10 * S, fill=PANEL, outline=EDGE)
    text(W / 2, 324, caption, 16)
    return img.resize((W, H), Image.LANCZOS).quantize(64)


def search() -> None:
    frames, durations = [frame(0, [], "Fill gaps, encode categories, scale numbers")], [1200]
    for i, (name, score) in enumerate(MODELS):
        frames += [frame(1, MODELS[:i], f"Try: {name}"), frame(2, MODELS[:i], "Train on four folds, score on the fifth, five times"),
                   frame(3, MODELS[:i + 1], f"{name} scores {score:.3f}")]
        durations += [500, 600, 800]
    frames.append(frame(-1, MODELS, "The winner meets the held-out test set once, next to a simple baseline", test=True))
    durations.append(2600)
    frames[0].save(HERE / "automl_search.gif", save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)


if __name__ == "__main__":
    search()
