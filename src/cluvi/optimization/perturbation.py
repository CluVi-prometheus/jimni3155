import hashlib

import numpy as np
from PIL import Image, ImageFilter


def perturb_images(images, row_id, method, strength, seed=42):
    result = []

    for index, image in enumerate(images):
        image = image.convert("RGB")

        if method == "original":
            result.append(image)
            continue

        if method == "blur":
            radius = min(image.size) * strength

            result.append(
                image.filter(ImageFilter.GaussianBlur(radius))
            )

        elif method == "noise":
            key = f"{seed}:{row_id}:{index}".encode()
            digest = hashlib.sha256(key).digest()
            image_seed = int.from_bytes(digest[:8], "little")

            rng = np.random.default_rng(image_seed)

            pixels = np.asarray(image, dtype=np.float32)
            noise = rng.normal(0, strength, pixels.shape)

            pixels = np.clip(
                pixels + noise, 0, 255
            ).astype(np.uint8)

            result.append(Image.fromarray(pixels))

        else:
            raise ValueError(f"Unknown method: {method}")

    return result
