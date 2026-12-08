"""Metriche oggettive per la valutazione del watermark e del recovery."""

import numpy as np


def mse(reference: np.ndarray, candidate: np.ndarray) -> float:
    _validate_pair(reference, candidate)
    difference = reference.astype(np.float64) - candidate.astype(np.float64)
    return float(np.mean(difference ** 2))


def psnr(reference: np.ndarray, candidate: np.ndarray,
         data_range: float = 255.0) -> float:
    """PSNR in dB; restituisce inf se le immagini sono identiche."""
    if data_range <= 0:
        raise ValueError("data_range deve essere positivo.")
    error = mse(reference, candidate)
    if error == 0:
        return float("inf")
    return float(10.0 * np.log10((data_range ** 2) / error))


def _validate_pair(reference: np.ndarray, candidate: np.ndarray) -> None:
    if not isinstance(reference, np.ndarray) or not isinstance(candidate, np.ndarray):
        raise TypeError("Le immagini devono essere numpy.ndarray.")
    if reference.shape != candidate.shape:
        raise ValueError("Le immagini devono avere la stessa dimensione.")
    if reference.size == 0:
        raise ValueError("Le immagini non possono essere vuote.")
