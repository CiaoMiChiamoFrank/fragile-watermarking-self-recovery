from pathlib import Path
import numpy as np
from PIL import Image

from .constants import IMAGE_HEIGHT, IMAGE_WIDTH


def load_grayscale_image(path: str | Path) -> np.ndarray:

    """Carica un'immagine convertendola in scala di grigi uint8 512x512."""
    image = Image.open(path).convert("L")

    """array di numeri bidimensionali a 8 bit senza segno (uint8)"""
    array = np.asarray(image, dtype=np.uint8)

    if array.shape != (IMAGE_HEIGHT, IMAGE_WIDTH):
        raise ValueError(
            f"Dimensioni non valide: {array.shape}. "
            f"Attese {(IMAGE_HEIGHT, IMAGE_WIDTH)}."
        )
    return array


def clear_three_lsb(image: np.ndarray) -> np.ndarray:
    """Calcola Z = H & ~7, azzerando i tre bit meno significativi."""
    _validate_image(image)

    """applica una maschera AND a tutti i pixel dell'immagine, 
    azzerando i loro ultimi 3 bit e mantenendo i primi 5, 
    restituendo il risultato come array uint8 """
    return np.bitwise_and(image, np.uint8(0b11111000)).astype(np.uint8)

"""Funzione creata per funzionalità interne di preprocessing, non destinata all'uso esterno."""
def _validate_image(image: np.ndarray) -> None:

    """verifica che l'immagine sia un array numpy 512x512"""
    if not isinstance(image, np.ndarray):
        raise TypeError("L'immagine deve essere un numpy.ndarray.")

    """verifica che sia in formato uint8"""
    if image.dtype != np.uint8:
        raise TypeError("L'immagine deve avere dtype uint8.")
    
    """verifica che sia 512x512"""
    if image.shape != (IMAGE_HEIGHT, IMAGE_WIDTH):
        raise ValueError(
            f"Dimensioni non valide: {image.shape}. "
            f"Attese {(IMAGE_HEIGHT, IMAGE_WIDTH)}."
        )
