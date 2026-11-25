import numpy as np

from .constants import IMAGE_HEIGHT, IMAGE_WIDTH, BLOCK_SIZE


def split_into_blocks(image: np.ndarray) -> np.ndarray:
    """
    Suddivide un'immagine 512x512 in blocchi 2x2 non sovrapposti.
    Restituisce un array (65536, 2, 2), ordinato per scansione raster.
    """
    if image.shape != (IMAGE_HEIGHT, IMAGE_WIDTH):
        raise ValueError("L'immagine deve essere 512x512.")
    if image.dtype != np.uint8:
        raise TypeError("L'immagine deve essere uint8.")

    blocks = (
        image.reshape(IMAGE_HEIGHT // BLOCK_SIZE, BLOCK_SIZE,
                      IMAGE_WIDTH // BLOCK_SIZE, BLOCK_SIZE)
        .transpose(0, 2, 1, 3)
        .reshape(-1, BLOCK_SIZE, BLOCK_SIZE)
    )
    return blocks.copy()


def join_blocks(blocks: np.ndarray) -> np.ndarray:
    """Ricomponde 65536 blocchi 2x2 in un'immagine 512x512."""
    expected = (IMAGE_HEIGHT // 2) * (IMAGE_WIDTH // 2)
    if blocks.shape != (expected, 2, 2):
        raise ValueError(f"Attesa forma {(expected, 2, 2)}, ricevuta {blocks.shape}.")
    return (
        blocks.reshape(IMAGE_HEIGHT // 2, IMAGE_WIDTH // 2, 2, 2)
        .transpose(0, 2, 1, 3)
        .reshape(IMAGE_HEIGHT, IMAGE_WIDTH)
    ).astype(np.uint8)
