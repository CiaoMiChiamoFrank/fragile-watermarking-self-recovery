import hmac
import struct
import numpy as np

# CSPRNG stream specifico per il block mapping (basato su HMAC-SHA-256)
def _uint32_mapping_csprng_stream(k_M: bytes, nonce: bytes):
    if not isinstance(k_M, (bytes, bytearray)):
        raise TypeError("k_M deve essere di tipo bytes.")
    if not isinstance(nonce, (bytes, bytearray)):
        raise TypeError("nonce deve essere di tipo bytes.")  
    if len(k_M) < 16:
        raise ValueError("k_M deve essere lunga almeno 16 byte (128 bit).")
    if len(nonce) != 16:
        raise ValueError("nonce deve essere lungo esattamente 16 byte (128 bit).")
    
    counter = 0
    while True:
        digest = hmac.digest(
            k_M,
            b"M" + nonce + counter.to_bytes(4, "big"),
            "sha256",
        )
        # Estrae 8 interi unsigned a 32 bit dai 32 byte dell'HMAC
        for x in struct.unpack(">8I", digest):
            yield x
        counter += 1

def permute_block_indices(block_count: int, k_M: bytes, nonce: bytes) -> np.ndarray:
    """
    Genera una permutazione ciclica di Sattolo.

    Args:
        block_count: Numero totale T di blocchi dell'immagine (es. 65536).
        k_M: Chiave segreta di mappatura (almeno 16 byte / 128 bit; 32 byte consigliati).
        nonce: Nonce pubblico casuale N di esattamente 16 byte (128 bit).

    Returns:
        Un array numpy monodimensionale ``permutation`` di lunghezza ``block_count``
        contenente un unico ciclo di lunghezza T (nessun punto fisso).

    Note:
        Utilizza ``HMAC-SHA-256(k_M, b"M" || nonce || counter)`` come CSPRNG,
        leggendo i 32 byte prodotti a blocchi di 4 byte (unsigned int big-endian)
        e applicando il campionamento per rifiuto per estrarre indici uniformi.

        Con ``permuted_blocks = blocks[permutation]`` si ottiene la permutazione
        dei blocchi; per invertirla:

        ```python
        inv_p = np.argsort(permutation)
        blocks = permuted_blocks[inv_p]
        ```
    """
    if not isinstance(block_count, (int, np.integer)) or isinstance(block_count, bool):
        raise TypeError("block_count deve essere un intero.")
    if block_count < 0:
        raise ValueError("block_count non può essere negativo.")

    # Crea un array numpy del tipo [0, 1, 2, ..., block_count - 1]
    permutation = np.arange(block_count, dtype=np.intp)
    if block_count <= 1:
        return permutation

    # Inizializza CSPRNG utilizzando k_M e nonce
    random_stream = _uint32_mapping_csprng_stream(k_M, nonce)

    # Algoritmo di Sattolo: j uniforme in [0, i - 1] garantisce un unico ciclo
    two_pow_32 = 1 << 32
    for i in range(block_count - 1, 0, -1):
        threshold = (two_pow_32 // i) * i
        while True:
            x = next(random_stream)
            if x < threshold: # Elimina il bias del modulo
                j = x % i
                break
        permutation[i], permutation[j] = permutation[j], permutation[i]

    return permutation