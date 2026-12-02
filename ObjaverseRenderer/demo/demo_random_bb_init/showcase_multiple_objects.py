"""Render the seed showcase and turntable GIF for several objects.

Run from ObjaverseRenderer/ in the FastGS environment:

    python demo/demo_random_bb_init/showcase_multiple_objects.py --objects Crate Chair
    python demo/demo_random_bb_init/showcase_multiple_objects.py

Without --objects, every object under views/ is rendered. Each object is written
to runs/<object-id>/ exactly as showcase_point_cloud.py writes it.
"""

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from demo.demo_random_bb_init.showcase_point_cloud import DEFAULT_OUTPUT_ROOT, showcase_object  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--objects", nargs="+", help="Object folder names under views/. Default: all objects.")
    parser.add_argument("--views-root", type=Path, default=ROOT / "views")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--blender", default=shutil.which("blender"), help="Blender executable.")
    args = parser.parse_args()

    if not args.blender:
        parser.error("Blender was not found on PATH; pass --blender")
    object_ids = args.objects or sorted(
        path.name for path in args.views_root.iterdir() if (path / "metadata.json").is_file()
    )
    if not object_ids:
        parser.error(f"No rendered objects found under {args.views_root}")

    failures = []
    for number, object_id in enumerate(object_ids, 1):
        print(f"[{number}/{len(object_ids)}] Rendering {object_id}", flush=True)
        try:
            showcase_object(object_id, args.views_root, args.output_root, args.blender)
        except Exception as error:  # keep going so one bad object does not stop the batch
            failures.append(object_id)
            print(f"Failed {object_id}: {error}", file=sys.stderr, flush=True)
    if failures:
        sys.exit(f"Failed objects: {', '.join(failures)}")


if __name__ == "__main__":
    main()
