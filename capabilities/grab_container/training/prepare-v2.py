"""Keep the complete v1 split and append renderer-labeled cavity frames."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from prepare import convert, yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("v1", type=Path)
    parser.add_argument("renders", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.output
    root.mkdir()
    old = args.v1
    for split in ("train", "valid", "mixed", "real_valid"):
        for category in ("images", "labels"):
            shutil.copytree(old / split / category, root / split / category)
    rows = [dict(json.loads(line), scene="table") for line in (old / "manifest.jsonl").read_text().splitlines()]
    ids = {row["index"] for row in rows}
    for source in args.renders:
        for line in (source / "manifest.jsonl").read_text().splitlines():
            row = json.loads(line)
            index = row["index"]
            if index in ids:
                raise ValueError(f"Duplicate index {index}")
            ids.add(index)
            split = "valid" if (index // 2) % 8 == 7 else "train"
            count, luma = convert(source, row, root / split / "images", root / split / "labels")
            rows.append(dict(row, split=split, instances=count, median_luma=luma))
            if split == "train":
                stem = f"sim_{index:06d}"
                for category, extension in (("images", "jpg"), ("labels", "txt")):
                    filename = f"{stem}.{extension}"
                    shutil.copy2(root / split / category / filename, root / "mixed" / category / filename)
    (root / "manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    yaml(root / "synthetic.yaml", "train/images", "valid/images")
    yaml(root / "mixed.yaml", "mixed/images", "valid/images")
    yaml(root / "regression.yaml", "train/images", "real_valid/images")
    with (root / "SHA256SUMS").open("w") as output:
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.name != "SHA256SUMS":
                print(hashlib.sha256(path.read_bytes()).hexdigest(), path.relative_to(root), file=output)
    print(f"{len(rows)} frames with {sum(x['instances'] for x in rows)} masks")


if __name__ == "__main__":
    main()
