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
    """Ricompone 65536 blocchi 2x2 in un'immagine 512x512."""
    expected = (IMAGE_HEIGHT // 2) * (IMAGE_WIDTH // 2)
    if blocks.shape != (expected, 2, 2):
        raise ValueError(f"Attesa forma {(expected, 2, 2)}, ricevuta {blocks.shape}.")
    return (
        blocks.reshape(IMAGE_HEIGHT // 2, IMAGE_WIDTH // 2, 2, 2)
        .transpose(0, 2, 1, 3)
        .reshape(IMAGE_HEIGHT, IMAGE_WIDTH)
    ).astype(np.uint8)


def permute_block_indices(
    block_count: int,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Restituisce una permutazione di Sattolo degli indici dei blocchi.

    Con ``permuted_blocks = blocks[permutation]``, dove ``permutation`` è l'array
    restitutito dalla funzione, si ottiene una permutazione dei blocchi.

    È possibile invertire la permutazione:
    ```python
    inv_p = np.argsort(permutation)
    blocks = permuted_blocks[inv_p]
    ```

    È inoltre possibile passare un generatore con seme per riprodurre la stessa permutazione.
    """
    if not isinstance(block_count, (int, np.integer)):
        raise TypeError("block_count deve essere un intero.")
    if rng is not None and not isinstance(rng, np.random.Generator):
        raise TypeError("rng deve essere un numpy.random.Generator.")
    if block_count < 0:
        raise ValueError("block_count non può essere negativo.")

    # Crea un array numpy del tipo [0, 1, 2, ..., block_count - 1]
    permutation = np.arange(block_count, dtype=np.intp)

    if rng is None:
        rng = np.random.default_rng()

    # Algoritmo di Sattolo: selezionando j < i si crea un unico ciclo e
    # si garantisce che un blocco non viene mappato con se stesso.
    for i in range(block_count - 1, 0, -1):
        j = int(rng.integers(0, i))
        permutation[i], permutation[j] = permutation[j], permutation[i]

    return permutation
