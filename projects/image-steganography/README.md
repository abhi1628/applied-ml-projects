# Image Steganography (LSB)

Hide a text message inside an image without visible change, and recover it. Implemented from scratch in NumPy.

- Module and command-line tool: [stego.py](stego.py)
- Notebook: [image_steganography.ipynb](image_steganography.ipynb)

## How it works

A 32-bit length header and the UTF-8 message are written, one bit at a time, into the least significant bit of consecutive channel values (R, G, B, R, ...). Each value changes by at most 1 out of 255. Reading the same bits back recovers the message. The output must be saved as PNG; lossy formats rewrite the low bits.

## Results

Using scikit-learn's bundled 640×427 sample image:

| Payload | Channel values changed | PSNR |
|---|---|---|
| 32-byte URL | 147 of 819,840 | 85.6 dB |
| 51 KB (half of capacity) | 205,510 of 819,840 | 54.1 dB |

Capacity is 102,476 bytes. Both stego images are visually identical to the original (differences become visible below roughly 40 dB). Re-saving as JPEG at quality 95 destroys the message; PNG keeps it.

![Cover and stego images with their lowest bit planes](figures/bit_planes.png)

The lowest bit plane is where the method shows: the embedded ASCII text leaves a regular striped pattern where the cover had noise. Practical tools encrypt the payload so its bits look random, and scatter it across the image.

## Run

```
python stego.py hide cover.png secret.png "meet at noon"
python stego.py reveal secret.png
```

## Changes from the first version

The first version used the `stegano` library on a personal photo not included in the repository and called Colab-only file download functions, so it could not run elsewhere. The pixel-difference visualisation idea is kept; the embedding is now implemented directly so the method is visible, and PSNR, capacity and the JPEG test are added.
