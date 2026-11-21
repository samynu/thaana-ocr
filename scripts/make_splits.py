from __future__ import annotations

import argparse
from thaana_ocr.data.splitting import split_by_document


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    args = parser.parse_args()

    counts = split_by_document(
        args.annotations, args.output_dir, args.seed,
        args.train_ratio, args.validation_ratio
    )
    for split, count in counts.items():
        print(f"{split}: {count} page(s)")


if __name__ == "__main__":
    main()
