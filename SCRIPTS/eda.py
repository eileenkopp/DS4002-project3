"""Download HaGRID annotations and save cropped rock/paper/scissors images locally.

Downloads the annotation files, samples 1,500 images per gesture (fist, palm, peace),
crops each hand, resizes it to 224 x 224, and saves the images and a metadata CSV
per gesture in DATA/rps_data. Run from the project root: python3 SCRIPTS/eda.py
"""

import argparse
from urllib.request import urlretrieve
from zipfile import ZipFile

from remotezip import RemoteZip
import io, os, json, random, glob
from pathlib import Path
from PIL import Image
import pandas as pd

# HaGRID gesture -> our label. HaGRID's own "rock" class is the "rock on" sign, not a fist, so it is left out.
GESTURE_MAP = {"fist": "rock", "palm": "paper", "peace": "scissors"}

# Everything is built relative to the project root so the script works from any machine.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "DATA"
ANN_DIR = DATA_DIR / "ann"          # where the annotation JSON files get unzipped
OUT = DATA_DIR / "rps_data"         # where the cropped images and CSVs end up

# Download links from the HaGRID GitHub README (annotations, and one image archive per gesture).
ANNOTATIONS_URL = "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid_v2/annotations_with_landmarks/annotations.zip"
BASE = "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid/hagrid_dataset_new_554800/hagrid_dataset"


def prepare_annotations():
    """Make sure the annotation JSONs are on disk, downloading them only if needed."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # If every gesture already has its JSON file, there's nothing to do.
    if all(glob.glob(str(ANN_DIR / "**" / f"{gesture}.json"), recursive=True)
           for gesture in GESTURE_MAP):
        return

    archive = DATA_DIR / "annotations.zip"
    if not archive.exists():
        print("Downloading annotations...", flush=True)
        # Download to a .part file first, so a half-finished download is never mistaken for a good one.
        temporary = archive.with_suffix(".zip.part")
        urlretrieve(ANNOTATIONS_URL, temporary)
        temporary.replace(archive)

    print("Extracting annotations...", flush=True)
    with ZipFile(archive) as zipped:
        zipped.extractall(ANN_DIR)


def find_ann(gesture):
    """Return the path to the annotation file for one gesture, preferring the train split."""
    paths = sorted(glob.glob(str(ANN_DIR / "**" / f"{gesture}.json"), recursive=True))
    if not paths:
        raise FileNotFoundError(f"No {gesture}.json found under {ANN_DIR}")
    # Use the train file if there is one, otherwise just take the first match.
    train = [p for p in paths if "train" in p]
    return (train or paths)[0]


def process(gesture, n_images=1500, pad=0.15):
    """Sample images for one gesture, crop out each hand, and save the crops plus a metadata CSV."""
    with open(find_ann(gesture), encoding="utf-8") as source:
        ann = json.load(source)

    label = GESTURE_MAP[gesture]
    (OUT / label).mkdir(parents=True, exist_ok=True)
    rows = []  # one metadata row per saved crop

    # Download only the sampled images, not the whole ~40 GB archive.
    with RemoteZip(f"{BASE}/{gesture}.zip") as z:
        # Map each image ID (filename without extension) to its full path inside the zip.
        names = {Path(n).stem: n for n in z.namelist() if n.endswith(".jpg")}

        # Only keep images that appear in both the annotations and the zip.
        # Fixed seed so the same images are picked every run.
        keys = [k for k in ann if k in names]
        random.seed(0); random.shuffle(keys)

        for k in keys[:n_images]:
            a = ann[k]
            img = Image.open(io.BytesIO(z.read(names[k]))).convert("RGB")
            W, H = img.size

            # A photo can contain several hands, so loop over every box in it.
            for i, (box, lab) in enumerate(zip(a["bboxes"], a["labels"])):
                # Skip hands making a different gesture than the one we're collecting.
                if lab != gesture:
                    continue

                # Boxes are fractions of the image size; convert to pixels with 15% padding, kept inside the photo.
                x, y, w, h = box
                x0, y0 = max(0, (x - pad*w)*W), max(0, (y - pad*h)*H)
                x1, y1 = min(W, (x + w + pad*w)*W), min(H, (y + h + pad*h)*H)

                # Crop, resize to the model's input size, and save.
                dest = OUT / label / f"{k}_{i}.jpg"
                os.makedirs(dest.parent, exist_ok=True)
                img.crop((x0, y0, x1, y1)).resize((224, 224)).save(dest, quality=90)

                # Save the path relative to the project folder so it works on any computer.
                # user_id lets us later split train/test by person and avoid leakage.
                rows.append({"file": dest.relative_to(PROJECT_ROOT).as_posix(), "label": label, "user_id": a.get("user_id")})

    pd.DataFrame(rows, columns=["file", "label", "user_id"]).to_csv(f"{OUT}/{label}_meta.csv", index=False)
    print(gesture, "→", label, ":", len(rows), "hand images saved")


def main():
    # Optional flag so you can do a quick test run with fewer images.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-images", type=int, default=1500,
                        help="Source images per gesture (default: 1500).")
    args = parser.parse_args()
    if args.n_images < 1:
        parser.error("--n-images must be at least 1")

    prepare_annotations()
    for gesture in GESTURE_MAP:
        process(gesture, n_images=args.n_images)


if __name__ == "__main__":
    main()
