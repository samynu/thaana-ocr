from __future__ import annotations

import argparse
from thaana_ocr.preprocessing.images import load_image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    args = parser.parse_args()
    image = load_image(args.image)
    print(f"Image: {args.image}")
    print(f"Size: {image.width} x {image.height}")
    print(f"Mode: {image.mode}")


if __name__ == "__main__":
    main()
