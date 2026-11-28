"""Create the Stanford Dogs cache files, then fill them with torch inference.

The original train_128.npy is left untouched because its ordering diverges
after ~1400 rows.  This script writes train_labels.npy, initializes an empty
train_128_fixed.npy, and delegates extraction to resume_dogs_cache.py.
"""

from pathlib import Path

import kagglehub
import numpy as np

import resume_dogs_cache as resume


def main() -> None:
    resume.OUT_DIR.mkdir(exist_ok=True)
    root = Path(kagglehub.dataset_download(
        "jessicali9530/stanford-dogs-dataset")) / "images" / "Images"
    classes = sorted(d.name for d in root.iterdir() if d.is_dir())
    labels: list[int] = []
    for index, name in enumerate(classes):
        labels.extend([index] * len(list((root / name).glob("*.jpg"))))

    labels_array = np.asarray(labels, dtype="int32")
    indices = np.arange(len(labels_array))
    np.random.seed(resume.SEED)
    np.random.shuffle(indices)
    chosen = indices[:resume.N_TRAIN]

    np.save(resume.LABELS, labels_array[chosen])
    cache = np.lib.format.open_memmap(
        resume.CACHE, mode="w+", dtype="float16",
        shape=(resume.N_TRAIN, 8, 8, 512))
    cache.flush()
    del cache
    print(f"initialized {resume.CACHE}; filling cache now", flush=True)
    resume.main()


if __name__ == "__main__":
    main()
