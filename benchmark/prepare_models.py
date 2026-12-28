"""Fetch and prepare the model files listed in models.json.

* ``source: download``            -> downloaded from the Hugging Face URL in the manifest.
* ``source: requantized_locally`` -> produced with ``llama-quantize --allow-requantize``
  from an already downloaded file of the same model.

Re-quantizing an already quantized file hurts output *quality*, which is why
nobody ships such files.  It does not change the tensor formats or sizes that
a given quantization type produces, so the *speed* of the result is what we
measure here.  The manifest contains one official/re-quantized pair of the
same model and type so this claim can be checked in the data.

Usage:  python benchmark/prepare_models.py --models-dir ../local-models
"""
import argparse
import json
import shutil
import subprocess
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", required=True, type=Path)
    ap.add_argument("--manifest", type=Path, default=HERE / "models.json")
    ap.add_argument("--skip-downloads", action="store_true", help="only build the derived files")
    ap.add_argument("--threads", type=int, default=0, help="threads for llama-quantize (0 = all cores)")
    args = ap.parse_args()
    args.models_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.manifest.read_text())

    for entry in manifest:
        target = args.models_dir / entry["file"]
        if target.exists() or entry["source"] != "download" or args.skip_downloads:
            continue
        print(f"downloading {entry['file']} ...", flush=True)
        tmp = target.with_suffix(".part")
        with urllib.request.urlopen(entry["url"]) as resp, open(tmp, "wb") as out:
            shutil.copyfileobj(resp, out, length=1 << 20)
        tmp.rename(target)

    for entry in manifest:
        target = args.models_dir / entry["file"]
        if target.exists() or entry["source"] != "requantized_locally":
            continue
        src = args.models_dir / entry["derived_from"]
        if not src.exists():
            print(f"skip {entry['file']}: source {src.name} is not available yet")
            continue
        print(f"quantizing {src.name} -> {entry['file']} ({entry['quant']})", flush=True)
        tmp = target.with_suffix(".part")
        cmd = ["llama-quantize", "--allow-requantize", str(src), str(tmp), entry["quant"]]
        if args.threads:
            cmd.append(str(args.threads))
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        tmp.rename(target)

    have = [e["file"] for e in manifest if (args.models_dir / e["file"]).exists()]
    print(f"{len(have)} of {len(manifest)} model files are ready")


if __name__ == "__main__":
    main()
