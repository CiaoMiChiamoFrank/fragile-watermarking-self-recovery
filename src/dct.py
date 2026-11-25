import numpy as np


def dct_2x2(block: np.ndarray) -> tuple[float, float]:
    """Calcola d11 e d12 con le formule ortonormali."""

    # Controllo sulla forma del blocco
    if block.shape != (2, 2):
        raise ValueError("Il blocco deve essere 2x2.")

    # Estriamo i quattro elementi della matrice e li assegniamo a quattro variabili.
    a, b = int(block[0, 0]), int(block[0, 1])
    c, e = int(block[1, 0]), int(block[1, 1])

    # Calcoliamo d11 e d12 secondo le formule ortonormali. 
    d11 = (a + b + c + e) / 2.0
    d12 = (a - b + c - e) / 2.0

    return d11, d12


def dct_blocks(blocks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Calcola vettori d11 e d12 per tutti i blocchi quantizzati."""

    # Controllo sulla forma dei blocchi
    if blocks.ndim != 3 or blocks.shape[1:] != (2, 2):
        raise ValueError("Attesa forma (numero_blocchi, 2, 2).")

    # Estraiamo i quattro elementi di ciascun blocco e li assegniamo a quattro vettori.
    # 4 vettori perchè qui non abbiamo un singolo blocco ma un array di blocchi, quindi dobbiamo fare l'operazione per tutti i blocchi contemporaneamente.
    a = blocks[:, 0, 0].astype(np.float64)
    b = blocks[:, 0, 1].astype(np.float64)
    c = blocks[:, 1, 0].astype(np.float64)
    e = blocks[:, 1, 1].astype(np.float64)

    # Calcoliamo d11 e d12 secondo le formule ortonormali.
    d11 = (a + b + c + e) / 2.0
    d12 = (a - b + c - e) / 2.0

    return d11, d12
