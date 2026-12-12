"""Command-line demonstration for a local JSON snapshot."""

import argparse
from importlib.resources import as_file, files
from pathlib import Path

from voiceops.dataset import load_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate a VoiceOps dataset and print record counts.")
    parser.add_argument("path", nargs="?", type=Path, help="JSON snapshot (defaults to the bundled demo)")
    args = parser.parse_args()

    try:
        if args.path is None:
            with as_file(files("voiceops").joinpath("data", "rooftop_solar.json")) as path:
                dataset = load_dataset(path)
        else:
            dataset = load_dataset(args.path)
    except (OSError, ValueError) as error:
        parser.exit(1, f"VoiceOps validation failed: {error}\n")

    print("Validated VoiceOps dataset")
    for field in type(dataset).model_fields:
        print(f"{field.replace('_', ' ').capitalize()}: {len(getattr(dataset, field))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
