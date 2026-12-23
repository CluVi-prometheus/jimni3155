# Resolve project resources independently of the caller's working directory.
import sys as _sys
from pathlib import Path as _BootstrapPath
_sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[1] / "src"))
from cluvi.core.paths import repo_path, cache_root, resource

import json
from pathlib import Path

from cluvi.core.common import load_config
from cluvi.data.dataset import load_data, selected_rows

cfg = load_config("configs/qlora_v11.yaml")
dataset = load_data(cfg)
root = cache_root()

for split in ("validation", "test"):
    rows = selected_rows(dataset, split, cfg)
    output = root / split
    output.mkdir(parents=True, exist_ok=True)

    # Keep original encoded image bytes.
    rows = rows.decode(False) if hasattr(rows, "decode") else rows

    from datasets import Image

    rows = rows.cast_column(
        "images",
        [Image(decode=False)],
    )

    with (output / "records.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            image_files = []
            image_dir = output / "images" / str(row["row_id"])
            image_dir.mkdir(parents=True, exist_ok=True)

            for i, image in enumerate(row["images"] or []):
                path = image_dir / f"{i}.img"
                data = image.get("bytes")

                if data is None:
                    data = Path(image["path"]).read_bytes()

                path.write_bytes(data)
                image_files.append(str(path.relative_to(output)))

            row["images"] = image_files
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"[OK] {split}: {len(rows)} rows")
    print(f"Saved to {output}")
