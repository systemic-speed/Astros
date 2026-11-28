"""Resume the Stanford Dogs block4 cache with native torch CPU inference.

Uses the same Keras VGG16 weights, preprocessing, and ordering as the original
build script, but runs torch convs directly (channels_last) for a large speedup.
"""

import os
import time
from pathlib import Path

import h5py
import kagglehub
import numpy as np
import torch
import torchvision.models as models
from PIL import Image

torch.set_num_interop_threads(1)
torch.set_num_threads(min(8, os.cpu_count() or 1))
torch.backends.mkldnn.enabled = True

SEED = 42
N_TRAIN = 16464
BATCH = 64
MEANS = np.array([103.939, 116.779, 123.68], dtype=np.float32)
WEIGHTS = Path(r"C:\Users\kaart\.keras\models\vgg16_weights_tf_dim_ordering_tf_kernels_notop.h5")
OUT_DIR = Path("./dogs_vgg_cache")
CACHE = OUT_DIR / "train_128_fixed.npy"
LABELS = OUT_DIR / "train_labels.npy"


def load_paths_and_labels():
    root = Path(kagglehub.dataset_download(
        "jessicali9530/stanford-dogs-dataset")) / "images" / "Images"
    classes = sorted(d.name for d in root.iterdir() if d.is_dir())
    paths: list[str] = []
    labels: list[int] = []
    for index, name in enumerate(classes):
        images = list((root / name).glob("*.jpg"))
        paths.extend(str(image) for image in images)
        labels.extend([index] * len(images))
    labels_array = np.asarray(labels, dtype="int32")
    indices = np.arange(len(paths))
    np.random.seed(SEED)
    np.random.shuffle(indices)
    chosen = indices[:N_TRAIN]
    expected = np.load(LABELS)
    if not np.array_equal(labels_array[chosen], expected):
        raise ValueError("saved labels do not match the reconstructed ordering")
    return [paths[i] for i in chosen]


def build_model():
    features = models.vgg16(weights=None).features[:24]
    names = [
        "block1_conv1", "block1_conv2",
        "block2_conv1", "block2_conv2",
        "block3_conv1", "block3_conv2", "block3_conv3",
        "block4_conv1", "block4_conv2", "block4_conv3",
    ]
    convs = [module for module in features if isinstance(module, torch.nn.Conv2d)]
    with h5py.File(WEIGHTS, "r") as h5:
        for module, name in zip(convs, names):
            group = h5[name]
            kernel = group[f"{name}_W_1:0"][()].transpose(3, 2, 0, 1).copy()
            bias = group[f"{name}_b_1:0"][()]
            module.weight.data.copy_(torch.from_numpy(kernel))
            module.bias.data.copy_(torch.from_numpy(bias))
    features.eval().to(memory_format=torch.channels_last)
    return features


def load_batch(paths, start, count):
    images = []
    for path in paths[start:start + count]:
        image = np.asarray(
            Image.open(path).convert("RGB").resize(
                (128, 128), Image.Resampling.NEAREST), dtype=np.float32)
        bgr = image[:, :, ::-1].copy()
        bgr -= MEANS
        images.append(bgr)
    x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).contiguous()
    return x.to(memory_format=torch.channels_last)


def main():
    start_time = time.perf_counter()
    paths = load_paths_and_labels()
    out = np.load(CACHE, mmap_mode="r+")
    valid = np.any(out != 0, axis=(1, 2, 3))
    start = int(np.argmax(~valid)) if not valid.all() else N_TRAIN
    if start == 0 or start > N_TRAIN:
        raise ValueError(f"unexpected cache progress: {start}")
    print(f"resuming from row {start}/{N_TRAIN}", flush=True)

    features = build_model()
    for begin in range(start, N_TRAIN, BATCH):
        end = min(begin + BATCH, N_TRAIN)
        x = load_batch(paths, begin, end - begin)
        with torch.inference_mode():
            result = features(x).cpu().numpy().transpose(0, 2, 3, 1)
        out[begin:end] = result.astype("float16")
        if (begin // BATCH) % 10 == 0 or end == N_TRAIN:
            elapsed = time.perf_counter() - start_time
            print(f"  {end}/{N_TRAIN} elapsed={elapsed:.1f}s", flush=True)

    out.flush()
    if not np.any(out != 0, axis=(1, 2, 3)).all():
        raise ValueError("cache still contains empty rows")
    print(f"done in {time.perf_counter() - start_time:.1f}s", flush=True)


if __name__ == "__main__":
    main()
