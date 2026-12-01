"""Build a MobileNetV3-Small feature cache for the Stanford Dogs 80% subset.

The row ordering is reconstructed exactly like ``test/build_dogs_cache.py`` and
``test/resume_dogs_cache.py``: class directories are sorted by name, images are
taken in ``Path.glob("*.jpg")`` order, and ``np.arange(total)`` is shuffled with
seed 42 before taking the first 16,464 entries.  The generated labels are
checked against ``dogs_vgg_cache/train_labels.npy`` before any cache is written.

Only ``model.features`` is used (no classifier), with 128x128 inputs.  Three
views per image are pooled with adaptive average and adaptive max pooling over
the spatial axes; the two 576-d vectors are concatenated into 1152 float16
values per view.  Extraction is CPU-only and resumable via ``progress.json``.

Run with ``python experiments/build_mobilenet_cache.py`` (optionally
``--batch 256``).  No multiprocessing is used; torch threads are capped at 8.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import kagglehub
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import torchvision.models as models
from PIL import Image
from torchvision.models import MobileNet_V3_Small_Weights


try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass  # already configured by the embedding process
torch.set_num_threads(min(8, os.cpu_count() or 1))
torch.backends.mkldnn.enabled = True


DATASET = "jessicali9530/stanford-dogs-dataset"
SEED = 42
N_TRAIN = 16_464
N_VIEWS = 3
INPUT_SIZE = 128
CROP_FRACTION = 0.90
FEATURE_CHANNELS = 576  # final width of mobilenet_v3_small features
POOLED_DIM = 2 * FEATURE_CHANNELS  # avg pool + max pool
MODEL_NAME = "mobilenet_v3_small"
WEIGHTS_NAME = "IMAGENET1K_V1"
DEFAULT_BATCH = 128

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)  # ImageNet
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
RESAMPLE = Image.Resampling.BILINEAR
FLIP_LEFT_RIGHT = getattr(getattr(Image, "Transpose", Image), "FLIP_LEFT_RIGHT")

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "dogs_mobilenet_cache"
CACHE = OUT_DIR / "train_views_128.npy"
LABELS = OUT_DIR / "labels.npy"
PROGRESS = OUT_DIR / "progress.json"
MANIFEST = OUT_DIR / "manifest.json"
PATHS_FILE = OUT_DIR / "paths.txt"
LEGACY_LABELS = REPO_ROOT / "dogs_vgg_cache" / "train_labels.npy"


@dataclass
class Subset:
    dataset_root: str
    images_root: str
    classes: list[str]
    paths: list[str]
    labels: np.ndarray
    indices: np.ndarray
    total_images: int


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def load_subset() -> Subset:
    """Reconstruct the legacy shuffled subset and verify its labels."""
    dataset_root = Path(kagglehub.dataset_download(DATASET))
    images_root = dataset_root / "images" / "Images"
    if not images_root.is_dir():
        raise FileNotFoundError(f"Stanford Dogs image directory not found: {images_root}")

    classes = sorted(entry.name for entry in images_root.iterdir() if entry.is_dir())
    paths: list[str] = []
    labels: list[int] = []
    for label, name in enumerate(classes):
        # Same (unsorted) glob order as the legacy VGG cache builder.
        class_images = list((images_root / name).glob("*.jpg"))
        paths.extend(str(image) for image in class_images)
        labels.extend([label] * len(class_images))

    total = len(paths)
    if total < N_TRAIN:
        raise ValueError(f"only {total} images found; need at least {N_TRAIN}")

    all_labels = np.asarray(labels, dtype=np.int32)
    indices = np.arange(total)
    np.random.seed(SEED)
    np.random.shuffle(indices)
    chosen = indices[:N_TRAIN]
    generated_labels = all_labels[chosen]

    if not LEGACY_LABELS.is_file():
        raise FileNotFoundError(f"legacy labels missing, cannot verify subset: {LEGACY_LABELS}")
    expected_labels = np.load(LEGACY_LABELS)
    if (generated_labels.shape != expected_labels.shape
            or not np.array_equal(generated_labels, expected_labels)):
        raise ValueError(
            "reconstructed subset labels do not match dogs_vgg_cache/train_labels.npy; "
            "refusing to build an out-of-order cache"
        )

    return Subset(
        dataset_root=str(dataset_root),
        images_root=str(images_root),
        classes=classes,
        paths=[paths[int(index)] for index in chosen],
        labels=generated_labels.astype(np.int32, copy=False),
        indices=np.asarray(chosen, dtype=np.int64),
        total_images=total,
    )


def prepare_outputs(labels: np.ndarray) -> np.memmap:
    """Create (or reopen) labels.npy and the feature memmap."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if LABELS.is_file():
        existing = np.load(LABELS)
        if existing.shape != labels.shape or not np.array_equal(existing, labels):
            raise ValueError(f"existing {LABELS} does not match the verified subset labels")
    else:
        tmp = LABELS.with_name(LABELS.name + ".tmp")
        with tmp.open("wb") as handle:
            np.save(handle, labels)
        os.replace(tmp, LABELS)

    shape = (N_TRAIN, N_VIEWS, POOLED_DIM)
    if not CACHE.is_file():
        cache = np.lib.format.open_memmap(
            CACHE, mode="w+", dtype=np.float16, shape=shape)
        cache.flush()
    else:
        cache = np.load(CACHE, mmap_mode="r+")
        if cache.shape != shape or cache.dtype != np.dtype(np.float16):
            raise ValueError(
                f"existing cache has shape={cache.shape}, dtype={cache.dtype}; "
                f"expected {shape}, float16"
            )
    return cache


def read_progress() -> int:
    """Return the number of completed rows; tolerate a truncated/corrupt file."""
    if not PROGRESS.is_file():
        return 0
    try:
        payload = json.loads(PROGRESS.read_text(encoding="utf-8"))
        done = int(payload["completed_rows"])
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"warning: ignoring unreadable progress file: {exc}", flush=True)
        return 0
    if not 0 <= done <= N_TRAIN:
        raise ValueError(f"progress.json completed_rows={done} outside [0, {N_TRAIN}]")
    return done


def write_progress(done: int) -> None:
    # Flush the memmap before recording progress so a crash can only redo work.
    _atomic_write_json(PROGRESS, {"completed_rows": int(done), "updated_epoch": time.time()})


def build_model() -> torch.nn.Module:
    weights = getattr(MobileNet_V3_Small_Weights, WEIGHTS_NAME)
    model = models.mobilenet_v3_small(weights=weights)
    features = model.features
    features.eval().to(memory_format=torch.channels_last) #type: ignore
    return features


def load_batch_views(paths: list[str], start: int, end: int) -> list[torch.Tensor]:
    """Decode a row range once and return the three normalized view tensors."""
    batches: list[list[np.ndarray]] = [[] for _ in range(N_VIEWS)]
    for offset, path in enumerate(paths[start:end]):
        row = start + offset
        try:
            with Image.open(path) as image:
                rgb = image.convert("RGB")
                base = rgb.resize((INPUT_SIZE, INPUT_SIZE), RESAMPLE)
                flipped = base.transpose(FLIP_LEFT_RIGHT)
                width, height = rgb.size
                crop_w = max(1, round(width * CROP_FRACTION))
                crop_h = max(1, round(height * CROP_FRACTION))
                left = (width - crop_w) // 2
                top = (height - crop_h) // 2
                cropped = rgb.crop(
                    (left, top, left + crop_w, top + crop_h)
                ).resize((INPUT_SIZE, INPUT_SIZE), RESAMPLE)
        except Exception as exc:
            raise RuntimeError(f"failed to decode row {row}: {path}") from exc

        for bucket, view in zip(batches, (base, flipped, cropped)):
            array = np.asarray(view, dtype=np.float32) / 255.0
            bucket.append((array - MEAN) / STD)

    tensors: list[torch.Tensor] = []
    for bucket in batches:
        array = np.stack(bucket)  # (B, 128, 128, 3)
        tensor = torch.from_numpy(array).permute(0, 3, 1, 2).contiguous()
        tensors.append(tensor.to(memory_format=torch.channels_last))
    return tensors


def save_paths(paths: list[str]) -> None:
    _atomic_write_text(PATHS_FILE, "".join(f"{path}\n" for path in paths))


def save_manifest(subset: Subset, elapsed: float, batch_size: int) -> None:
    indices_hash = hashlib.sha256(subset.indices.tobytes()).hexdigest()
    weights_url = MobileNet_V3_Small_Weights.IMAGENET1K_V1.url
    manifest: dict[str, Any] = {
        "dataset": DATASET,
        "dataset_root": subset.dataset_root,
        "images_root": subset.images_root,
        "classes": subset.classes,
        "subset": {
            "seed": SEED,
            "total_images": subset.total_images,
            "image_count": N_TRAIN,
            "fraction": "80%",
            "indices_sha256": indices_hash,
            "selection": "np.arange(total); np.random.seed(42); "
                         "np.random.shuffle(indices); chosen = indices[:16464]",
            "order": "classes sorted by name; images in Path.glob('*.jpg') order",
        },
        "image_count": N_TRAIN,
        "labels": {
            "file": LABELS.name,
            "dtype": "int32",
            "sha256": _sha256_file(LABELS),
            "verified_against": str(LEGACY_LABELS),
        },
        "cache": {
            "file": CACHE.name,
            "dtype": "float16",
            "shape": [N_TRAIN, N_VIEWS, POOLED_DIM],
            "sha256": _sha256_file(CACHE),
        },
        "model": {
            "name": MODEL_NAME,
            "weights": WEIGHTS_NAME,
            "weight_url": weights_url,
            "feature_source": "model.features only (classifier unused)",
        },
        "preprocessing": {
            "input_size": [INPUT_SIZE, INPUT_SIZE],
            "channel_order": "RGB",
            "scale": 1.0 / 255.0,
            "normalization": {
                "source": "ImageNet",
                "mean": MEAN.tolist(),
                "std": STD.tolist(),
            },
            "resampling": "PIL.Image.Resampling.BILINEAR",
            "memory_format": "torch.channels_last",
            "views": [
                {
                    "index": 0,
                    "name": "resize",
                    "description": "original RGB resized to 128x128 (bilinear)",
                },
                {
                    "index": 1,
                    "name": "horizontal_flip",
                    "description": "horizontal flip of view 0",
                },
                {
                    "index": 2,
                    "name": "center_crop_90",
                    "description": "center crop 90% of original width and height, "
                                   "then resize to 128x128 (bilinear)",
                    "crop_fraction": CROP_FRACTION,
                },
            ],
            "pooling": "adaptive average pool and adaptive max pool over the "
                       "spatial axes, concatenated along channels",
            "features_per_view": POOLED_DIM,
            "threads": torch.get_num_threads(),
            "batch_size": batch_size,
            "multiprocessing": False,
        },
        "elapsed_seconds": round(elapsed, 3),
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "numpy": np.__version__,
        },
    }
    _atomic_write_json(MANIFEST, manifest)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the Stanford Dogs MobileNetV3 cache.")
    parser.add_argument("--batch", type=int, choices=(128, 256), default=DEFAULT_BATCH,
                        help="images per forward pass (default: 128)")
    parser.add_argument("--threads", type=int, default=None,
                        help="torch thread limit, capped at 8 (default: min(8, CPUs))")
    args = parser.parse_args(argv)
    if args.threads is not None:
        torch.set_num_threads(max(1, min(8, args.threads)))

    start_time = time.perf_counter()
    subset = load_subset()
    cache = prepare_outputs(subset.labels)
    save_paths(subset.paths)

    start = read_progress()
    print(
        f"dataset={subset.images_root} classes={len(subset.classes)} "
        f"rows={N_TRAIN} resume_at={start} batch={args.batch} "
        f"threads={torch.get_num_threads()}",
        flush=True,
    )

    features = build_model()
    last_report = time.perf_counter()
    for begin in range(start, N_TRAIN, args.batch):
        end = min(begin + args.batch, N_TRAIN)
        tensors = load_batch_views(subset.paths, begin, end)
        for view_index, tensor in enumerate(tensors):
            with torch.inference_mode():
                feature_map = features(tensor)
                avg = F.adaptive_avg_pool2d(feature_map, (1, 1)).flatten(1)
                maximum = F.adaptive_max_pool2d(feature_map, (1, 1)).flatten(1)
                pooled = torch.cat((avg, maximum), dim=1)
                if pooled.shape[1] != POOLED_DIM:
                    raise RuntimeError(
                        f"unexpected pooled width {pooled.shape[1]}; expected {POOLED_DIM}")
                result = pooled.cpu().to(torch.float16).numpy()
            cache[begin:end, view_index, :] = result

        cache.flush()
        write_progress(end)  # progress is only durable after the memmap flush

        now = time.perf_counter()
        elapsed = now - start_time
        if end == N_TRAIN or now - last_report >= 20.0:
            processed = max(1, end - start)
            eta = (elapsed / processed) * (N_TRAIN - end)
            rate = processed / max(elapsed, 1e-6)
            print(f"{end}/{N_TRAIN} elapsed={elapsed:.0f}s eta={eta:.0f}s "
                  f"rate={rate:.1f}img/s", flush=True)
            last_report = now

    cache.flush()
    del cache
    elapsed = time.perf_counter() - start_time
    save_paths(subset.paths)
    save_manifest(subset, elapsed, args.batch)
    print(f"done: {N_TRAIN} rows, {MANIFEST.name} written in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
