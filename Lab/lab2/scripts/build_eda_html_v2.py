import base64
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import datasets
from torchvision.transforms import functional as TF

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"
OUT_PATH = BASE_DIR / "outputs" / "eda_visual_v2.html"

SEED = 42
SIDE = 32
PER_CLASS = 400
UNBIASED_PER_CLASS = 200
EXTREME_PER_TAG = 40
SPRITE_COLS = 64
HIST_BINS = 32
DUP_THRESHOLD = 0.90
DUP_LEVELS = [0.90, 0.95, 0.98]
CROP_PAD = 4

NORM_SCHEMES = {
    "ImageNet": ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    "0.5": ([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
}


def num(value: float, digits: int = 2) -> str:
    return f"{float(value):.{digits}f}"


def load_train() -> tuple[np.ndarray, np.ndarray, list[str]]:
    train_ds = datasets.CIFAR10(DATA_DIR, train=True, download=False)
    images = train_ds.data
    labels = np.array(train_ds.targets, dtype=np.int64)
    assert images.shape == (50000, SIDE, SIDE, 3) and images.dtype == np.uint8
    assert np.bincount(labels, minlength=10).tolist() == [5000] * 10
    return images, labels, train_ds.classes


def count_exact_duplicates(images: np.ndarray) -> int:
    return len(images) - len({hashlib.sha256(img.tobytes()).digest() for img in images})


def image_stats(images: np.ndarray) -> dict[str, np.ndarray]:
    rgb = images.astype(np.float32)
    luma = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    laplacian = (
        luma[:, :-2, 1:-1]
        + luma[:, 2:, 1:-1]
        + luma[:, 1:-1, :-2]
        + luma[:, 1:-1, 2:]
        - 4 * luma[:, 1:-1, 1:-1]
    )
    high = rgb.max(axis=3)
    saturation = (high - rgb.min(axis=3)) / np.maximum(high, 1)
    return {
        "brightness": luma.mean(axis=(1, 2)) / 255,
        "contrast": luma.std(axis=(1, 2)) / 255,
        "sharpness": laplacian.var(axis=(1, 2)),
        "saturation": saturation.mean(axis=(1, 2)),
    }


def channel_stats(images: np.ndarray) -> dict:
    counts = np.stack([np.bincount(images[..., ch].ravel(), minlength=256) for ch in range(3)])
    levels = np.arange(256) / 255
    total = counts.sum(axis=1)
    mean = (counts * levels).sum(axis=1) / total
    std = np.sqrt((counts * levels**2).sum(axis=1) / total - mean**2)
    binned = counts.reshape(3, HIST_BINS, -1).sum(axis=2) / total[:, None] * 100
    schemes = {**NORM_SCHEMES, "CIFAR-10": (mean.tolist(), std.tolist())}
    after = [
        {
            "name": name,
            "mean": np.round((mean - np.array(mu)) / np.array(sigma), 2).tolist(),
            "std": np.round(std / np.array(sigma), 2).tolist(),
        }
        for name, (mu, sigma) in schemes.items()
    ]
    return {
        "mean": np.round(mean, 4).tolist(),
        "std": np.round(std, 4).tolist(),
        "hist": np.round(binned, 3).tolist(),
        "after": after,
    }


def find_near_duplicates(images: np.ndarray, device: torch.device) -> list[tuple[int, int, float]]:
    flat = torch.from_numpy(images.reshape(len(images), -1)).to(device).float()
    flat -= flat.mean(dim=1, keepdim=True)
    flat /= flat.norm(dim=1, keepdim=True).clamp_min(1e-6)
    pairs = []
    for start in range(0, len(flat), 2500):
        sims = flat[start : start + 2500] @ flat[start:].T
        rows, cols = (sims > DUP_THRESHOLD).nonzero(as_tuple=True)
        values = sims[rows, cols].cpu().tolist()
        for row, col, value in zip(rows.cpu().tolist(), cols.cpu().tolist(), values):
            if row < col:
                pairs.append((start + row, start + col, value))
    return sorted(pairs, key=lambda pair: -pair[2])


def project_pca(images: np.ndarray) -> tuple[np.ndarray, list[float]]:
    flat = torch.from_numpy(images.reshape(len(images), -1)).float() / 255
    flat -= flat.mean(dim=0)
    eigenvalues, eigenvectors = torch.linalg.eigh(flat.T @ flat / (len(flat) - 1))
    top = eigenvectors[:, [-1, -2]]
    ratio = (eigenvalues[[-1, -2]] / eigenvalues.sum() * 100).tolist()
    return (flat @ top).numpy(), ratio


def centroid_confusion(images: np.ndarray, labels: np.ndarray) -> tuple[float, np.ndarray]:
    flat = torch.from_numpy(images.reshape(len(images), -1)).float() / 255
    targets = torch.from_numpy(labels)
    centroids = torch.stack([flat[targets == c].mean(dim=0) for c in range(10)])
    nearest = torch.cdist(flat, centroids).argmin(dim=1)
    matrix = torch.zeros(10, 10)
    matrix.index_put_((targets, nearest), torch.ones(len(flat)), accumulate=True)
    return float((nearest == targets).float().mean() * 100), (matrix / 50).numpy()


def quantiles(values: np.ndarray) -> list[float]:
    return [float(f"{q:.4g}") for q in np.quantile(values, [0.05, 0.25, 0.5, 0.75, 0.95])]


def pick_samples(
    members: np.ndarray, stats: dict[str, np.ndarray], rng: np.random.Generator
) -> dict[int, list[str]]:
    shuffled = rng.permutation(members)
    tags = {int(i): ["random"] for i in shuffled[:UNBIASED_PER_CLASS]}
    extremes = {
        "dark": stats["brightness"][members],
        "bright": -stats["brightness"][members],
        "flat": stats["contrast"][members],
        "blurry": stats["sharpness"][members],
        "sharp": -stats["sharpness"][members],
    }
    for tag, keys in extremes.items():
        for i in members[np.argsort(keys)[:EXTREME_PER_TAG]]:
            tags.setdefault(int(i), []).append(tag)
    for i in shuffled[UNBIASED_PER_CLASS:]:
        if len(tags) >= PER_CLASS:
            break
        tags.setdefault(int(i), ["extra"])
    return tags


class Sprite:
    def __init__(self, images: np.ndarray):
        self.images = images
        self.tiles: dict[int, int] = {}

    def tile(self, index: int) -> int:
        return self.tiles.setdefault(int(index), len(self.tiles))

    def encode(self) -> str:
        rows = -(-len(self.tiles) // SPRITE_COLS)
        canvas = np.zeros((rows * SIDE, SPRITE_COLS * SIDE, 3), dtype=np.uint8)
        for index, position in self.tiles.items():
            top = position // SPRITE_COLS * SIDE
            left = position % SPRITE_COLS * SIDE
            canvas[top : top + SIDE, left : left + SIDE] = self.images[index]
        return encode_image(Image.fromarray(canvas), lossless=True)


def encode_image(image: Image.Image, lossless: bool) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="WEBP", lossless=lossless, quality=90)
    return "data:image/webp;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def preview_transforms(image: np.ndarray) -> list[dict]:
    original = Image.fromarray(image)
    shifted = {
        mode: TF.crop(TF.pad(original, CROP_PAD, padding_mode=mode), 0, 0, SIDE, SIDE)
        for mode in ("constant", "reflect")
    }
    views = [
        ("Original 32×32", original, "Raw CIFAR-10 input."),
        ("Resize(224)", TF.resize(original, 224), "The input size ResNet18 used on ImageNet."),
    ]
    for name, (mu, sigma) in NORM_SCHEMES.items():
        tensor = TF.normalize(TF.to_tensor(original), mu, sigma)
        note = (
            f"Values from {num(tensor.min())} to {num(tensor.max())}. "
            "Colors look odd because the plot clips values to [0, 1]."
        )
        views.append((f"Normalize({name})", TF.to_pil_image(tensor.clamp(0, 1)), note))
    views += [
        ("HorizontalFlip", TF.hflip(original), "Mirrored left to right; the label is unchanged."),
        ("Crop, black border", shifted["constant"], "Default padding=4, shifted by up to 4 pixels."),
        ("Crop, reflect border", shifted["reflect"], "Same shift; the border mirrors the image."),
    ]
    return [
        {"title": title, "img": encode_image(view, lossless=view.width == SIDE), "note": note}
        for title, view, note in views
    ]


def build_payload() -> dict:
    images, labels, names = load_train()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    rng = np.random.default_rng(SEED)
    stats = image_stats(images)
    channels = channel_stats(images)
    pairs = find_near_duplicates(images, device)
    projected, pca_ratio = project_pca(images)
    centroid_acc, confusion = centroid_confusion(images, labels)
    sprite = Sprite(images)

    def describe(index: int) -> dict:
        return {
            "t": sprite.tile(index),
            "i": int(index),
            "c": int(labels[index]),
            "b": round(float(stats["brightness"][index]), 3),
            "k": round(float(stats["contrast"][index]), 3),
            "s": round(float(stats["sharpness"][index])),
        }

    samples = []
    for c in range(10):
        chosen = pick_samples(np.where(labels == c)[0], stats, rng)
        for index, tags in chosen.items():
            point = [round(float(v), 2) for v in projected[index]]
            samples.append({**describe(index), "g": tags, "p": point})

    levels = []
    for level in DUP_LEVELS:
        kept = [pair for pair in pairs if pair[2] > level]
        levels.append({
            "level": level,
            "pairs": len(kept),
            "images": len({i for pair in kept for i in pair[:2]}),
            "conflicts": sum(1 for i, j, _ in kept if labels[i] != labels[j]),
        })

    confusable = sorted(
        (
            {"a": a, "b": b, "ab": round(float(confusion[a, b]), 1), "ba": round(float(confusion[b, a]), 1)}
            for a in range(10)
            for b in range(a + 1, 10)
        ),
        key=lambda row: -(row["ab"] + row["ba"]),
    )[:8]

    typical = []
    for c in range(10):
        members = np.where(labels == c)[0]
        gaps = sum(
            np.abs(stats[key][members] - np.median(stats[key][members])) / stats[key][members].std()
            for key in ("brightness", "contrast", "sharpness")
        )
        index = int(members[np.argmin(gaps)])
        typical.append({"i": index, "views": preview_transforms(images[index])})

    return {
        "names": names,
        "side": SIDE,
        "cols": SPRITE_COLS,
        "total": len(images),
        "exact": count_exact_duplicates(images),
        "channels": channels,
        "imagenet": {"mean": NORM_SCHEMES["ImageNet"][0], "std": NORM_SCHEMES["ImageNet"][1]},
        "dist": {key: [quantiles(values[labels == c]) for c in range(10)] for key, values in stats.items()},
        "samples": samples,
        "pca": [round(v, 1) for v in pca_ratio],
        "centroidAcc": round(centroid_acc, 1),
        "confusable": confusable,
        "transforms": typical,
        "levels": levels,
        "pairs": [
            {"a": describe(i), "b": describe(j), "cos": round(value, 7)} for i, j, value in pairs
        ],
        "outliers": {
            "dark": [describe(i) for i in np.argsort(stats["brightness"])[:14]],
            "bright": [describe(i) for i in np.argsort(-stats["brightness"])[:14]],
            "flat": [describe(i) for i in np.argsort(stats["contrast"])[:14]],
            "blurry": [describe(i) for i in np.argsort(stats["sharpness"])[:14]],
        },
        "sprite": sprite.encode(),
    }


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CIFAR-10: Exploring the Training Data</title>
<style>
:root { color-scheme: light; --page: #f9f9f9; --surface: #ffffff; --ink: #191919; --ink-2: #666666; --line: #e7e7e7; --accent: #257de0; --wash: #cce3fd; --s1: #257de0; --s2: #f47230; --s3: #00b894; --red: #ec4647; --green: #008a17; --blue: #257de0; --rest: #cfcfcf; --critical: #dc3c3d; }
@media (prefers-color-scheme: dark) { :root:where(:not([data-theme="light"])) { color-scheme: dark; --page: #0b0b0b; --surface: #191919; --ink: #efefef; --ink-2: #9c9c9c; --line: #303030; --accent: #338ced; --wash: #0e3d7e; --s1: #338ced; --s2: #e76624; --s3: #00a888; --red: #eb6263; --green: #0aac23; --blue: #338ced; --rest: #4a4a4a; } }
:root[data-theme="dark"] { color-scheme: dark; --page: #0b0b0b; --surface: #191919; --ink: #efefef; --ink-2: #9c9c9c; --line: #303030; --accent: #338ced; --wash: #0e3d7e; --s1: #338ced; --s2: #e76624; --s3: #00a888; --red: #eb6263; --green: #0aac23; --blue: #338ced; --rest: #4a4a4a; }
* { box-sizing: border-box; }
body { margin: 0; font: 14px/1.5 system-ui, -apple-system, sans-serif; background: var(--page); color: var(--ink); }
header { background: var(--surface); border-bottom: 1px solid var(--line); padding: 14px 24px 0; position: sticky; top: 0; z-index: 5; }
.head { display: flex; justify-content: space-between; align-items: center; gap: 16px; max-width: 1240px; margin: 0 auto; }
h1 { font-size: 18px; margin: 0; }
h2 { font-size: 15px; margin: 0 0 4px; }
p { margin: 0 0 12px; }
.muted { color: var(--ink-2); }
.tabs { display: flex; gap: 4px; max-width: 1240px; margin: 10px auto 0; overflow-x: auto; }
.tabs button { border: 0; background: none; color: var(--ink-2); font: inherit; padding: 8px 12px; cursor: pointer; border-bottom: 2px solid transparent; white-space: nowrap; }
.tabs button[aria-selected="true"] { color: var(--ink); font-weight: 600; border-color: var(--accent); }
main { max-width: 1240px; margin: 0 auto; padding: 20px 24px 60px; }
section[hidden] { display: none; }
.card { background: var(--surface); border: 1px solid var(--line); border-radius: 10px; padding: 16px; margin-bottom: 16px; min-width: 0; }
.finding { border-left: 3px solid var(--accent); padding: 2px 0 2px 12px; margin: 0 0 18px; max-width: 900px; }
.grid { display: grid; gap: 16px; }
.kpis { grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); margin-bottom: 16px; }
.kpis .card { margin: 0; }
.kpis b { display: block; font-size: 24px; line-height: 1.3; }
.three { grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); }
.two { grid-template-columns: repeat(auto-fit, minmax(min(460px, 100%), 1fr)); }
.side { grid-template-columns: minmax(0, 1fr) 300px; align-items: start; }
@media (max-width: 900px) { .side { grid-template-columns: minmax(0, 1fr); } }
.controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 12px; }
.btn, select { font: inherit; font-size: 13px; color: var(--ink); background: var(--surface); border: 1px solid var(--line); border-radius: 7px; padding: 5px 10px; cursor: pointer; }
.btn:hover, select:hover { border-color: var(--ink-2); }
.btn[aria-pressed="true"] { border-color: var(--accent); box-shadow: inset 0 0 0 1px var(--accent); font-weight: 600; }
.btn:disabled { opacity: 0.4; cursor: default; }
:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: 13px; }
th, td { text-align: right; padding: 6px 10px; border-bottom: 1px solid var(--line); font-variant-numeric: tabular-nums; white-space: nowrap; }
th:first-child, td:first-child { text-align: left; }
th { color: var(--ink-2); font-weight: 500; }
details { margin-top: 10px; }
summary { cursor: pointer; color: var(--ink-2); font-size: 13px; }
svg { display: block; width: 100%; height: auto; }
svg text { fill: var(--ink-2); font-size: 11px; font-variant-numeric: tabular-nums; }
.row { display: grid; grid-template-columns: 90px 1fr 60px; gap: 12px; align-items: center; padding: 4px 0; border-radius: 4px; }
.track { position: relative; height: 16px; }
.track i { position: absolute; display: block; }
.whisker { top: 7px; height: 2px; background: var(--ink-2); opacity: 0.55; }
.box { top: 2px; height: 12px; background: var(--accent); border-radius: 4px; }
.mid { top: 0; width: 2px; height: 16px; background: var(--ink); box-shadow: 0 0 0 1px var(--surface); }
.row:hover .box { filter: brightness(1.12); }
.row span:last-child { text-align: right; font-variant-numeric: tabular-nums; }
.wall { display: grid; grid-template-columns: repeat(auto-fill, minmax(72px, 1fr)); gap: 8px; }
.tile { border: 0; padding: 0; background: none; color: var(--ink-2); font: inherit; font-size: 11px; cursor: pointer; text-align: left; min-width: 0; }
.tile canvas, .pixel { width: 100%; aspect-ratio: 1; display: block; image-rendering: pixelated; border-radius: 4px; }
.tile span { display: block; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.smooth { width: 100%; aspect-ratio: 1; display: block; border-radius: 4px; }
.pixel, .smooth, .tile canvas { box-shadow: 0 0 0 1px var(--line); }
.views { display: grid; grid-template-columns: repeat(auto-fill, minmax(250px, 1fr)); gap: 20px; }
.views h2 { margin-top: 8px; }
.pair { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
.pairs { display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); gap: 16px; }
.warn { color: var(--ink); font-weight: 600; }
.warn::before { content: "▲ "; color: var(--critical); }
.legend { display: flex; flex-wrap: wrap; gap: 14px; margin-bottom: 8px; font-size: 13px; }
.dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px; vertical-align: -1px; }
#scatter { width: 100%; aspect-ratio: 16 / 11; display: block; cursor: crosshair; }
#tip { position: fixed; pointer-events: none; background: var(--surface); border: 1px solid var(--line); border-radius: 7px; box-shadow: 0 4px 16px rgba(0, 0, 0, 0.16); padding: 6px 10px; font-size: 12px; z-index: 20; max-width: 260px; }
#tip b { display: block; font-size: 13px; }
dialog { border: 1px solid var(--line); border-radius: 12px; background: var(--surface); color: var(--ink); width: min(620px, calc(100% - 32px)); padding: 18px; }
dialog::backdrop { background: rgba(0, 0, 0, 0.55); }
</style>
</head>
<body>
<header>
<div class="head"><h1>CIFAR-10: Exploring the Training Data</h1><button class="btn" id="theme" type="button">Light / dark</button></div>
<div class="tabs" role="tablist">
<button role="tab" type="button" id="tab-overview" aria-controls="overview">1. Overview</button>
<button role="tab" type="button" id="tab-wall" aria-controls="wall">2. Sample images</button>
<button role="tab" type="button" id="tab-pca" aria-controls="pca">3. PCA 2D</button>
<button role="tab" type="button" id="tab-transforms" aria-controls="transforms">4. Transforms</button>
<button role="tab" type="button" id="tab-outliers" aria-controls="outliers">5. Outliers and duplicates</button>
</div>
</header>
<main>
<section id="overview" role="tabpanel" aria-labelledby="tab-overview">
<p class="finding" data-note="overview"></p>
<div class="grid kpis" id="kpis"></div>
<div class="card">
<h2>Pixel value distribution by color channel</h2>
<p class="muted">Share of pixels (%) in each value range, on a [0, 1] scale.</p>
<div class="grid three" id="hists"></div>
<details><summary>Show table</summary><div class="scroll" id="histTable"></div></details>
</div>
<div class="grid two">
<div class="card"><h2>Mean and std compared with ImageNet</h2><p class="muted">Computed on 50,000 training images.</p><div class="scroll" id="meanTable"></div></div>
<div class="card"><h2>Data after Normalize</h2><p class="muted">The closer to mean 0 and std 1, the better the match with pre-training.</p><div class="scroll" id="afterTable"></div></div>
</div>
<div class="card">
<h2>Image properties by class</h2>
<p class="muted">Thick bar: middle 50% of images. Thin line: 5% to 95%. Vertical mark: median.</p>
<div class="controls"><label>Metric <select id="metric"><option value="brightness">Brightness</option><option value="contrast">Contrast</option><option value="sharpness">Sharpness</option><option value="saturation">Color saturation</option></select></label></div>
<div id="dist"></div>
<details><summary>Show table</summary><div class="scroll" id="distTable"></div></details>
</div>
</section>
<section id="wall" role="tabpanel" aria-labelledby="tab-wall" hidden>
<p class="finding" data-note="wall"></p>
<div class="card">
<div class="controls" id="classPills"></div>
<div class="controls">
<label>Image group <select id="tag"><option value="">All</option><option value="random">Random</option><option value="dark">Darkest</option><option value="bright">Brightest</option><option value="flat">Lowest contrast</option><option value="blurry">Blurriest</option><option value="sharp">Sharpest</option></select></label>
<label>Sort by <select id="sort"><option value="">Default</option><option value="b">Dark → bright</option><option value="k">Low → high contrast</option><option value="s">Blurry → sharp</option></select></label>
<button class="btn" id="prev" type="button">Previous</button><button class="btn" id="next" type="button">Next</button>
<span class="muted" id="pageInfo"></span>
</div>
<div class="wall" id="tiles"></div>
</div>
</section>
<section id="pca" role="tabpanel" aria-labelledby="tab-pca" hidden>
<p class="finding" data-note="pca"></p>
<div class="grid side">
<div class="card">
<h2>2,000 random images projected from pixel space</h2>
<p class="muted">Select up to 3 classes to color. The other classes are shown in gray.</p>
<div class="controls" id="pcaPills"></div>
<div class="legend" id="pcaLegend"></div>
<canvas id="scatter" role="img" aria-label="PCA scatter plot by class"></canvas>
</div>
<div>
<div class="card"><h2 id="peekTitle">Hover over a point</h2><canvas class="pixel" id="peek" width="32" height="32"></canvas><p class="muted" id="peekMeta" style="margin:8px 0 0;">Click a point to see a larger image.</p></div>
<div class="card"><h2>Closest class pairs</h2><p class="muted">Share of A images whose nearest class mean is B, and vice versa.</p><div class="scroll" id="confTable"></div></div>
</div>
</div>
</section>
<section id="transforms" role="tabpanel" aria-labelledby="tab-transforms" hidden>
<p class="finding" data-note="transforms"></p>
<div class="card"><div class="controls" id="viewPills"></div><p class="muted" id="viewInfo"></p><div class="views" id="views"></div></div>
</section>
<section id="outliers" role="tabpanel" aria-labelledby="tab-outliers" hidden>
<p class="finding" data-note="outliers"></p>
<div class="card"><h2>Near-duplicates in the training set</h2><p class="muted">Pixel cosine similarity after subtracting each image's mean.</p><div class="scroll" id="levelTable"></div></div>
<div class="card">
<h2>Browse the pairs</h2>
<div class="controls"><label>Cosine <select id="band"><option value="0.98,1.1">above 0.98</option><option value="0.95,0.98">0.95 – 0.98</option><option value="0.9,0.95">0.90 – 0.95</option></select></label><button class="btn" id="onlyConflict" type="button" aria-pressed="false">Different labels only</button><button class="btn" id="morePairs" type="button">Show more</button><span class="muted" id="pairInfo"></span></div>
<div class="pairs" id="pairs"></div>
</div>
<div id="extremes"></div>
</section>
</main>
<div id="tip" hidden></div>
<dialog id="viewer">
<div class="controls" style="justify-content:space-between;"><h2 id="viewerTitle"></h2><button class="btn" id="viewerClose" type="button">Close</button></div>
<div class="grid" style="grid-template-columns:1fr 1fr;">
<div><canvas class="pixel" id="viewerRaw" width="32" height="32"></canvas><p class="muted">Original 32×32 pixels</p></div>
<div><canvas class="smooth" id="viewerSmooth" width="224" height="224"></canvas><p class="muted">Resized to 224×224</p></div>
</div>
<p class="muted" id="viewerMeta" style="margin:0;"></p>
</dialog>
<script>
const DATA = __DATA__;
const NOTES = __NOTES__;
const $ = (id) => document.getElementById(id);
const fmt = (v, d = 2) => v.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
const int = (v) => v.toLocaleString('en-US');
const cssVar = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

function el(tag, props = {}, ...kids) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key in node && key !== 'style') node[key] = value;
    else node.setAttribute(key, value);
  }
  node.append(...kids);
  return node;
}

function svgEl(tag, attrs, text) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  if (text !== undefined) node.textContent = text;
  return node;
}

function table(head, rows) {
  const body = rows.map((row) => el('tr', {}, ...row.map((cell) => (cell instanceof Node ? el('td', {}, cell) : el('td', {}, String(cell))))));
  return el('table', {}, el('thead', {}, el('tr', {}, ...head.map((h) => el('th', { scope: 'col' }, h)))), el('tbody', {}, ...body));
}

const tip = $('tip');
function showTip(x, y, strong, text) {
  tip.replaceChildren(el('b', {}, strong), text);
  tip.hidden = false;
  tip.style.left = Math.min(x + 14, innerWidth - tip.offsetWidth - 8) + 'px';
  tip.style.top = Math.min(y + 14, innerHeight - tip.offsetHeight - 8) + 'px';
}
function bindTip(node, strong, text) {
  node.addEventListener('pointermove', (e) => showTip(e.clientX, e.clientY, strong, text));
  node.addEventListener('pointerleave', () => { tip.hidden = true; });
  node.addEventListener('focus', () => { const r = node.getBoundingClientRect(); showTip(r.left, r.bottom, strong, text); });
  node.addEventListener('blur', () => { tip.hidden = true; });
}

const sprite = new Image();
function drawTile(canvas, tile, smooth = false) {
  const ctx = canvas.getContext('2d');
  ctx.imageSmoothingEnabled = smooth;
  ctx.imageSmoothingQuality = 'high';
  const side = DATA.side;
  ctx.drawImage(sprite, (tile % DATA.cols) * side, Math.floor(tile / DATA.cols) * side, side, side, 0, 0, canvas.width, canvas.height);
}
function tileButton(item, caption, detail) {
  const canvas = el('canvas', { width: 32, height: 32 });
  drawTile(canvas, item.t);
  return el('button', { type: 'button', className: 'tile', title: `#${item.i} ${DATA.names[item.c]}`, onclick: () => openViewer(item) }, canvas, el('span', {}, caption), detail ? el('span', {}, detail) : '');
}
const describe = (item) => `Brightness ${fmt(item.b)}, contrast ${fmt(item.k)}, sharpness ${int(item.s)}`;
function openViewer(item) {
  $('viewerTitle').textContent = `${DATA.names[item.c]}, training image #${item.i}`;
  drawTile($('viewerRaw'), item.t);
  drawTile($('viewerSmooth'), item.t, true);
  $('viewerMeta').textContent = describe(item);
  $('viewer').showModal();
}
$('viewerClose').onclick = () => $('viewer').close();
$('viewer').onclick = (e) => { if (e.target === $('viewer')) $('viewer').close(); };

const tabs = [...document.querySelectorAll('[role=tab]')];
function openTab(name) {
  tabs.forEach((tab) => {
    const active = tab.getAttribute('aria-controls') === name;
    tab.setAttribute('aria-selected', active);
    tab.tabIndex = active ? 0 : -1;
    $(tab.getAttribute('aria-controls')).hidden = !active;
  });
  if (name === 'pca') drawScatter();
}
tabs.forEach((tab, index) => {
  tab.onclick = () => { history.replaceState(null, '', '#/' + tab.getAttribute('aria-controls')); openTab(tab.getAttribute('aria-controls')); };
  tab.onkeydown = (e) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (!step) return;
    const target = tabs[(index + step + tabs.length) % tabs.length];
    target.focus();
    target.click();
  };
});
document.querySelectorAll('[data-note]').forEach((node) => { node.textContent = NOTES[node.dataset.note]; });

function renderOverview() {
  const base = DATA.levels[0];
  [
    ['Training images', int(DATA.total), '10 classes, 5,000 images each'],
    ['Exact duplicates', int(DATA.exact), 'Checked with SHA-256'],
    ['Duplicates or near-duplicates', int(base.images), `${fmt(base.images / DATA.total * 100)}% of images, pixel cosine > ${fmt(base.level)}`],
    ['Accuracy from raw pixels', fmt(DATA.centroidAcc, 1) + '%', 'Assign each image to the nearest class mean'],
  ].forEach(([label, value, note]) => $('kpis').append(el('div', { className: 'card' }, label, el('b', {}, value), el('span', { className: 'muted' }, note))));

  const channels = [['R (red)', '--red'], ['G (green)', '--green'], ['B (blue)', '--blue']];
  const top = Math.ceil(Math.max(...DATA.channels.hist.flat()));
  const bins = DATA.channels.hist[0].length;
  const W = 340, H = 180, left = 30, bottom = 22, plotW = W - left - 6, plotH = H - bottom - 8;
  const range = (i) => `${fmt(i / bins)} – ${fmt((i + 1) / bins)}`;
  channels.forEach(([label, color], c) => {
    const chart = svgEl('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `Histogram of channel ${label}` });
    [0, top / 2, top].forEach((v) => {
      const y = 8 + plotH - (v / top) * plotH;
      chart.append(svgEl('line', { x1: left, x2: W - 6, y1: y, y2: y, style: 'stroke:var(--line)' }));
      chart.append(svgEl('text', { x: left - 6, y: y + 4, 'text-anchor': 'end' }, v.toLocaleString('en-US')));
    });
    const step = plotW / bins;
    DATA.channels.hist[c].forEach((value, i) => {
      const h = (value / top) * plotH;
      const bar = svgEl('rect', { x: left + i * step + 1, y: 8 + plotH - h, width: step - 2, height: h, rx: 2, style: `fill:var(${color})` });
      const hit = svgEl('rect', { x: left + i * step, y: 8, width: step, height: plotH, fill: 'transparent' });
      bindTip(hit, fmt(value, 1) + '% of pixels', `Channel ${label}, value ${range(i)}`);
      chart.append(bar, hit);
    });
    [0, 0.5, 1].forEach((v) => chart.append(svgEl('text', { x: left + v * plotW, y: H - 5, 'text-anchor': v === 0 ? 'start' : v === 1 ? 'end' : 'middle' }, v.toLocaleString('en-US'))));
    $('hists').append(el('div', {}, el('h2', {}, label), chart));
  });
  $('histTable').append(table(['Value range', 'R (%)', 'G (%)', 'B (%)'], Array.from({ length: bins }, (_, i) => [range(i), ...DATA.channels.hist.map((h) => fmt(h[i]))])));
  $('meanTable').append(table(['Channel', 'Mean CIFAR-10', 'Mean ImageNet', 'Std CIFAR-10', 'Std ImageNet'], ['R', 'G', 'B'].map((name, c) => [name, fmt(DATA.channels.mean[c], 3), fmt(DATA.imagenet.mean[c], 3), fmt(DATA.channels.std[c], 3), fmt(DATA.imagenet.std[c], 3)])));
  $('afterTable').append(table(['Normalize setting', 'Mean R / G / B', 'Std R / G / B'], DATA.channels.after.map((row) => [row.name, row.mean.map((v) => fmt(Math.abs(v) < 0.005 ? 0 : v)).join(' / '), row.std.map((v) => fmt(v)).join(' / ')])));
}

function renderDist() {
  const key = $('metric').value;
  const rows = DATA.dist[key];
  const digits = key === 'sharpness' ? 0 : 2;
  const low = Math.min(...rows.map((q) => q[0]));
  const high = Math.max(...rows.map((q) => q[4]));
  const pos = (v) => ((v - low) / (high - low)) * 100;
  const show = (v) => fmt(v, digits);
  const lines = rows.map((q, c) => {
    const track = el('div', { className: 'track' },
      el('i', { className: 'whisker', style: `left:${pos(q[0])}%;width:${pos(q[4]) - pos(q[0])}%` }),
      el('i', { className: 'box', style: `left:${pos(q[1])}%;width:${pos(q[3]) - pos(q[1])}%` }),
      el('i', { className: 'mid', style: `left:${pos(q[2])}%` }));
    const row = el('div', { className: 'row', tabIndex: 0 }, el('span', {}, DATA.names[c]), track, el('span', {}, show(q[2])));
    bindTip(row, `Median ${show(q[2])}`, `${DATA.names[c]}: 50% of images between ${show(q[1])} and ${show(q[3])}`);
    return row;
  });
  const axis = el('div', { className: 'row muted' }, el('span'), el('div', { style: 'display:flex;justify-content:space-between' }, el('span', {}, show(low)), el('span', {}, show(high))), el('span', {}, 'median'));
  $('dist').replaceChildren(...lines, axis);
  $('distTable').replaceChildren(table(['Class', '5%', '25%', 'Median', '75%', '95%'], rows.map((q, c) => [DATA.names[c], ...q.map(show)])));
}

const PAGE = 120;
let wallClass = 3;
let wallPage = 0;
function renderWall() {
  const tag = $('tag').value;
  const sort = $('sort').value;
  const list = DATA.samples.filter((s) => (wallClass < 0 || s.c === wallClass) && (!tag || s.g.includes(tag)));
  if (sort) list.sort((a, b) => a[sort] - b[sort]);
  const pages = Math.max(1, Math.ceil(list.length / PAGE));
  wallPage = Math.min(wallPage, pages - 1);
  const slice = list.slice(wallPage * PAGE, (wallPage + 1) * PAGE);
  $('tiles').replaceChildren(...slice.map((s) => tileButton(s, DATA.names[s.c], sort && (sort === 's' ? int(s.s) : fmt(s[sort])))));
  $('pageInfo').textContent = `${int(list.length)} images, page ${wallPage + 1}/${pages}`;
  $('prev').disabled = wallPage === 0;
  $('next').disabled = wallPage >= pages - 1;
  [...$('classPills').children].forEach((b) => b.setAttribute('aria-pressed', Number(b.dataset.c) === wallClass));
}
['All classes', ...DATA.names].forEach((name, i) => $('classPills').append(el('button', { type: 'button', className: 'btn', 'data-c': i - 1, onclick: () => { wallClass = i - 1; wallPage = 0; renderWall(); } }, name)));
$('tag').onchange = $('sort').onchange = () => { wallPage = 0; renderWall(); };
$('prev').onclick = () => { wallPage -= 1; renderWall(); };
$('next').onclick = () => { wallPage += 1; renderWall(); };

const cloud = DATA.samples.filter((s) => s.g.includes('random'));
const bounds = [0, 1].map((axis) => { const v = cloud.map((s) => s.p[axis]); return [Math.min(...v), Math.max(...v)]; });
const slots = [3, 5, 8];
let placed = [];
DATA.names.forEach((name, c) => $('pcaPills').append(el('button', { type: 'button', className: 'btn', onclick: () => toggleClass(c) }, name)));
function toggleClass(c) {
  const used = slots.indexOf(c);
  const free = slots.indexOf(null);
  if (used >= 0) slots[used] = null;
  else if (free >= 0) slots[free] = c;
  drawScatter();
}
function drawScatter() {
  const canvas = $('scatter');
  const ratio = devicePixelRatio || 1;
  const W = canvas.clientWidth, H = canvas.clientHeight;
  if (!W) return;
  canvas.width = W * ratio;
  canvas.height = H * ratio;
  const ctx = canvas.getContext('2d');
  ctx.scale(ratio, ratio);
  const pad = 28;
  const x = (v) => pad + ((v - bounds[0][0]) / (bounds[0][1] - bounds[0][0])) * (W - pad - 8);
  const y = (v) => H - pad - ((v - bounds[1][0]) / (bounds[1][1] - bounds[1][0])) * (H - pad - 8);
  ctx.strokeStyle = cssVar('--line');
  ctx.beginPath();
  ctx.moveTo(pad, 8); ctx.lineTo(pad, H - pad); ctx.lineTo(W - 8, H - pad);
  ctx.stroke();
  const colors = ['--s1', '--s2', '--s3'].map(cssVar);
  const rest = cssVar('--rest');
  const ring = cssVar('--surface');
  placed = cloud.map((s) => ({ s, x: x(s.p[0]), y: y(s.p[1]), slot: slots.indexOf(s.c) }));
  placed.filter((p) => p.slot < 0).forEach((p) => { ctx.fillStyle = rest; ctx.beginPath(); ctx.arc(p.x, p.y, 2.5, 0, 7); ctx.fill(); });
  placed.filter((p) => p.slot >= 0).forEach((p) => { ctx.fillStyle = colors[p.slot]; ctx.strokeStyle = ring; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(p.x, p.y, 4.5, 0, 7); ctx.fill(); ctx.stroke(); });
  ctx.fillStyle = cssVar('--ink-2');
  ctx.font = '12px system-ui';
  ctx.fillText(`PC1 (${fmt(DATA.pca[0], 1)}% of variance)`, W / 2 - 60, H - 8);
  ctx.save();
  ctx.translate(14, H / 2 + 60);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText(`PC2 (${fmt(DATA.pca[1], 1)}% of variance)`, 0, 0);
  ctx.restore();
  const full = !slots.includes(null);
  [...$('pcaPills').children].forEach((b, c) => { const on = slots.includes(c); b.setAttribute('aria-pressed', on); b.disabled = full && !on; });
  $('pcaLegend').replaceChildren(...slots.map((c, i) => (c === null ? '' : el('span', {}, el('i', { className: 'dot', style: `background:var(--s${i + 1})` }), DATA.names[c]))), el('span', { className: 'muted' }, el('i', { className: 'dot', style: 'background:var(--rest)' }), 'Other classes'));
}
function nearest(e) {
  const box = $('scatter').getBoundingClientRect();
  const mx = e.clientX - box.left, my = e.clientY - box.top;
  let best = null, gap = 24 ** 2;
  placed.forEach((p) => { const d = (p.x - mx) ** 2 + (p.y - my) ** 2 + (p.slot < 0 ? 40 : 0); if (d < gap) { gap = d; best = p.s; } });
  return best;
}
$('scatter').onpointermove = (e) => {
  const s = nearest(e);
  if (!s) return;
  $('peekTitle').textContent = `${DATA.names[s.c]} #${s.i}`;
  $('peekMeta').textContent = describe(s);
  drawTile($('peek'), s.t);
};
$('scatter').onclick = (e) => { const s = nearest(e); if (s) openViewer(s); };
$('confTable').append(table(['Pair A / B', 'A → B', 'B → A'], DATA.confusable.map((r) => [`${DATA.names[r.a]} / ${DATA.names[r.b]}`, fmt(r.ab, 1) + '%', fmt(r.ba, 1) + '%'])));

function renderViews(c) {
  const item = DATA.transforms[c];
  $('viewInfo').textContent = `Training image #${item.i}, class ${DATA.names[c]}.`;
  $('views').replaceChildren(...item.views.map((v) => el('div', {}, el('img', { className: v.title.startsWith('Resize') ? 'smooth' : 'pixel', src: v.img, alt: v.title }), el('h2', {}, v.title), el('span', { className: 'muted' }, v.note))));
  [...$('viewPills').children].forEach((b, i) => b.setAttribute('aria-pressed', i === c));
}
DATA.names.forEach((name, c) => $('viewPills').append(el('button', { type: 'button', className: 'btn', onclick: () => renderViews(c) }, name)));

let conflictOnly = false;
let pairLimit = 12;
function renderPairs() {
  const [low, high] = $('band').value.split(',').map(Number);
  const list = DATA.pairs.filter((p) => p.cos > low && p.cos <= high && (!conflictOnly || p.a.c !== p.b.c));
  const shown = list.slice(0, pairLimit);
  $('pairs').replaceChildren(...shown.map((p) => el('div', {},
    el('div', { className: 'pair' }, tileButton(p.a, DATA.names[p.a.c]), tileButton(p.b, DATA.names[p.b.c])),
    el('span', { className: 'muted' }, `cosine ${fmt(p.cos, 3)} `), p.a.c !== p.b.c ? el('span', { className: 'warn' }, 'different labels') : '')));
  $('pairInfo').textContent = `Showing ${int(shown.length)} of ${int(list.length)} pairs`;
  $('morePairs').disabled = shown.length >= list.length;
  $('onlyConflict').setAttribute('aria-pressed', conflictOnly);
}
$('onlyConflict').onclick = () => { conflictOnly = !conflictOnly; pairLimit = 12; renderPairs(); };
$('band').onchange = () => { pairLimit = 12; renderPairs(); };
$('morePairs').onclick = () => { pairLimit += 24; renderPairs(); };
function renderOutliers() {
  $('levelTable').append(table(['Cosine threshold', 'Pairs', 'Images', '% of training images', 'Pairs with different labels'], DATA.levels.map((r) => ['> ' + fmt(r.level), int(r.pairs), int(r.images), fmt(r.images / DATA.total * 100) + '%', int(r.conflicts)])));
  [['dark', 'Darkest', 'b'], ['bright', 'Brightest', 'b'], ['flat', 'Lowest contrast', 'k'], ['blurry', 'Blurriest', 's']].forEach(([key, title, field]) => {
    $('extremes').append(el('div', { className: 'card' }, el('h2', {}, title), el('div', { className: 'wall' }, ...DATA.outliers[key].map((item) => tileButton(item, DATA.names[item.c], field === 's' ? int(item.s) : fmt(item[field]))))));
  });
  renderPairs();
}

$('theme').onclick = () => {
  const dark = document.documentElement.dataset.theme ? document.documentElement.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
  document.documentElement.dataset.theme = dark ? 'light' : 'dark';
  drawScatter();
};
$('metric').onchange = renderDist;
addEventListener('resize', drawScatter);
renderOverview();
renderDist();
renderViews(3);
sprite.onload = () => {
  renderWall();
  renderOutliers();
  drawTile($('peek'), cloud.find((s) => s.c === 3).t);
};
sprite.src = DATA.sprite;
const start = location.hash.slice(2);
openTab(tabs.some((t) => t.getAttribute('aria-controls') === start) ? start : 'overview');
</script>
</body>
</html>
"""


def write_notes(data: dict) -> dict[str, str]:
    imagenet, half = data["channels"]["after"][:2]
    loosest = data["levels"][0]
    conflicts = [{pair["a"]["c"], pair["b"]["c"]} for pair in data["pairs"] if pair["a"]["c"] != pair["b"]["c"]]
    with_airplane = sum(data["names"].index("airplane") in classes for classes in conflicts)
    shifts = np.abs(np.arange(2 * CROP_PAD + 1) - CROP_PAD)
    worst_border = 100 * (1 - (1 - CROP_PAD / SIDE) ** 2)
    mean_border = 100 * (1 - (1 - shifts.mean() / SIDE) ** 2)
    return {
        "overview": (
            f"We use Normalize(ImageNet). It brings the std to about {num(np.mean(imagenet['std']), 1)}, "
            f"close to the pre-training conditions, while Normalize(0.5) gives a std of only about {num(np.mean(half['std']), 1)}. "
            "The classes are balanced, so accuracy is a suitable metric."
        ),
        "wall": (
            "Images of the same class vary widely in pose, color, distance and background. "
            "Airplanes, ships and birds often appear against sky or water, so the model might learn the background instead of the object. "
            "We check this with Grad-CAM after training."
        ),
        "pca": (
            "Raw pixels do not separate the classes: the colors overlap, and assigning each image to the nearest class mean "
            f"is correct for only {num(data['centroidAcc'], 0)}% of images. This is why we need features from a pre-trained CNN. "
            "The table of class pairs reflects only color and background and does not predict CNN errors: our trained model confuses "
            "cat and dog most often, yet this pair is not in the table."
        ),
        "transforms": (
            "Horizontal flipping is safe for all 10 classes. Cropping with a black border removes on average "
            f"{num(mean_border, 0)}% of the image area and at most {num(worst_border, 0)}%. "
            "If cropping is used, a reflect border is the better choice."
        ),
        "outliers": (
            "The object is still visible in the darkest and brightest images, so none are removed. Many images are true duplicates with different colors, "
            "so after splitting the data we remove "
            f"every training image whose cosine similarity with a validation image exceeds {num(loosest['level'])}. "
            f"Of the {len(conflicts)} pairs with different labels, {with_airplane} include an airplane. These images usually share only "
            "a similar sky, so they do not indicate wrong labels."
        ),
    }


def main() -> None:
    data = build_payload()
    notes = write_notes(data)
    html = HTML_TEMPLATE.replace("__NOTES__", json.dumps(notes, ensure_ascii=False))
    html = html.replace("__DATA__", json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(html, encoding="utf-8")
    print(f"{OUT_PATH} | {OUT_PATH.stat().st_size / 2**20:.1f} MiB | {len(data['samples'])} sample images")


if __name__ == "__main__":
    main()
