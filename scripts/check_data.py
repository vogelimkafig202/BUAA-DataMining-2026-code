"""Verify original downloads by SHA-256 or check extracted data structurally."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.data import DATA, course_data

TEMPLATE = "course-report-template.zip"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_folder(name, archive):
    files = set(archive.namelist())
    if name == "Cluster.zip":
        labels = json.loads(archive.read("Cluster/cluster_labels.json"))
        images = {f for f in files if f.startswith("Cluster/dataset/") and f.endswith(".png")}
        require(images == {"Cluster/dataset/" + f for f in labels}, "Image/label mismatch")
        require(sorted(Counter(labels.values()).values()) == [100] * 6, "Expected six groups of 100")
    elif name == "Image_Anomaly_Detection.zip":
        base = "Image_Anomaly_Detection/"
        labels = json.loads(archive.read(base + "image_anomaly_labels.json"))
        expected = set()
        for category, count in [("hazelnut", 55), ("zipper", 47)]:
            for part, n in [("train/good", 200), ("train/bad", 50), ("test", count)]:
                prefix = f"{base}{category}/{part}/"
                paths = {f[len(base):] for f in files if f.startswith(prefix) and f.endswith(".png")}
                require(len(paths) == n, f"Expected {n} images in {prefix}")
                if part == "test":
                    expected.update(paths)
                    truth = Counter(labels[f]["label"] for f in paths)
                    require(truth == {"good": n - 15, "bad": 15}, f"Wrong class counts for {category}")
        require(expected == set(labels), "Test image/label mismatch")
    elif name == "thyroid.zip":
        for part, n, width in [("train", 1839, 6), ("test", 1933, 7)]:
            with archive.open(f"thyroid/{part}-set.csv") as raw, io.TextIOWrapper(raw, encoding="utf-8-sig") as f:
                header, *rows = csv.reader(f)
            require(len(rows) == n and len(header) == width and all(len(row) == width for row in rows),
                    f"Wrong dimensions for thyroid {part}")
            if part == "train":
                features = header
            else:
                require(header == [*features, "label"], "Inconsistent feature names")
                require(Counter(float(row[-1]) for row in rows) == {0: 1839, 1: 94}, "Unexpected test labels")
    elif name == TEMPLATE:
        required = {"fonts/Simsun.ttc", "styles/acmart.cls", "styles/course-report.sty",
                    "bib/ACM-Reference-Format.bst", "latexmkrc"}
        require(required <= files, f"Missing template assets: {sorted(required - files)}")
    else:
        raise ValueError("No directory check available")


def restore_assets(archive):
    dest = (ROOT / "report").resolve()
    for item in archive.namelist():
        if item.endswith("/") or not item.startswith(("fonts/", "styles/", "bib/ACM-")):
            continue
        path = (dest / item).resolve()
        require(path.is_relative_to(dest / item.split("/")[0]), f"Unexpected template path: {item}")
        content = archive.read(item)
        if path.exists():
            require(path.read_bytes() == content, f"Existing file differs, left unchanged: {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as f:
                f.write(content)
            print("Restored", item)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", action="store_true", help="Check template and restore missing report assets")
    args = parser.parse_args()
    manifest = json.loads(Path(__file__).with_name("data.json").read_text(encoding="utf8"))
    errors = []
    for name, expected in manifest.items():
        if args.report and name != TEMPLATE:
            continue
        path = DATA / name
        try:
            if path.is_file():
                with path.open("rb") as f:
                    digest = hashlib.file_digest(f, "sha256").hexdigest()
                require(digest == expected, "Different course version or damaged file")
                print("OK (SHA-256)", name)
            elif path.suffix == ".zip" and path.with_suffix("").is_dir():
                with course_data(path) as archive:
                    check_folder(name, archive)
                print("OK (structure only, no ZIP hash)", path.stem)
            else:
                raise FileNotFoundError(path)
            if args.report:
                with course_data(path) as archive:
                    restore_assets(archive)
        except (OSError, KeyError, ValueError, csv.Error) as error:
            errors.append(f"{name}: {error}")
    if errors:
        raise SystemExit("\n".join(errors))


if __name__ == "__main__":
    main()
