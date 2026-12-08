"""Least-significant-bit (LSB) steganography for RGB images.

The message is UTF-8 encoded and prefixed with a 32-bit length header. Its bits
replace the lowest bit of consecutive channel values (R, G, B, R, G, B, ...),
starting at the top-left pixel. Changing the lowest bit moves a channel value by
at most 1 out of 255, which is invisible to the eye.

The output must be saved losslessly (PNG). JPEG compression rewrites low bits
and destroys the message.

Command line:
    python stego.py hide  input.png output.png "secret text"
    python stego.py reveal output.png
"""

from __future__ import annotations

import sys

import numpy as np
from PIL import Image

HEADER_BITS = 32


def capacity_bytes(image: np.ndarray) -> int:
    """Maximum message length in bytes that fits in `image`."""
    return (image.size - HEADER_BITS) // 8


def _to_bits(data: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(data, dtype=np.uint8))


def hide(image: np.ndarray, message: str) -> np.ndarray:
    """Return a copy of `image` (H x W x 3, uint8) with `message` embedded."""
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("expected an RGB uint8 array of shape (H, W, 3)")
    payload = message.encode("utf-8")
    if len(payload) > capacity_bytes(image):
        raise ValueError(f"message is {len(payload)} bytes, image holds at most {capacity_bytes(image)}")
    header = len(payload).to_bytes(HEADER_BITS // 8, "big")
    bits = _to_bits(header + payload)
    flat = image.flatten()  # copy
    flat[: bits.size] = (flat[: bits.size] & 0xFE) | bits
    return flat.reshape(image.shape)


def reveal(image: np.ndarray) -> str:
    """Extract a message embedded with `hide`."""
    flat = image.reshape(-1)
    length = int.from_bytes(np.packbits(flat[:HEADER_BITS] & 1).tobytes(), "big")
    if length > capacity_bytes(image):
        raise ValueError("no valid message header found")
    bits = flat[HEADER_BITS: HEADER_BITS + 8 * length] & 1
    return np.packbits(bits).tobytes().decode("utf-8")


def psnr(original: np.ndarray, modified: np.ndarray) -> float:
    """Peak signal-to-noise ratio in dB. Above about 40 dB differences are not visible."""
    mse = np.mean((original.astype(float) - modified.astype(float)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def _load(path: str) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"))


def main(argv: list[str]) -> int:
    if len(argv) == 4 and argv[0] == "hide":
        _, src, dst, message = argv
        if not dst.lower().endswith(".png"):
            print("output must be a .png file", file=sys.stderr)
            return 2
        Image.fromarray(hide(_load(src), message)).save(dst)
        print(f"hid {len(message.encode())} bytes in {dst}")
        return 0
    if len(argv) == 2 and argv[0] == "reveal":
        print(reveal(_load(argv[1])))
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
