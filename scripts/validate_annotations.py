from __future__ import annotations

import argparse
from pathlib import Path

from thaana_ocr.data.validation import validate_annotations


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--schema", default="../../schemas/annotation.schema.json")
    args = parser.parse_args()

    errors = validate_annotations(args.annotations, args.schema)
    if errors:
        print(f"Found {len(errors)} annotation issue(s):")
        for error in errors:
            print(f"- {error}")
        raise SystemExit(1)
    print("Annotation file passed schema and consistency checks.")


if __name__ == "__main__":
    main()
