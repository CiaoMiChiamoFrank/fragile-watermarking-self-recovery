import hashlib
import hmac

import numpy as np

from .constants import BLOCK_COUNT, BLOCK_INDEX_BYTES, KEY_MIN_BYTES
from .nonce import validate_nonce



#------------------------------- Funzioni interne di validazione ---------------------------------------------------------
# Controlla che K_enc sia una chiave valida (almeno 128 bit)
def _validate_k_enc(k_enc: bytes) -> None:
    if not isinstance(k_enc, bytes) or len(k_enc) < KEY_MIN_BYTES:
        raise ValueError("K_enc deve essere di tipo bytes e di almeno 128 bit.")

# Controlla che un array contenga un byte per blocco (65.536 valori uint8)
def _validate_byte_array(values: np.ndarray, name: str) -> None:
    if not isinstance(values, np.ndarray):
        raise TypeError(f"{name} deve essere un numpy.ndarray.")
    if values.dtype != np.uint8:
        raise TypeError(f"{name} deve avere dtype uint8.")
    if values.shape != (BLOCK_COUNT,):
        raise ValueError(
            f"{name}: forma non valida {values.shape}. Attesa {(BLOCK_COUNT,)}."
        )
#-----------------------------------------------------------------------------------------------------------------------



#-------------------------------- Keystream ----------------------------------------------------------------------------
# Keystream di 8 bit per un singolo blocco ospitante: ks_b = trunc8( HMAC(K_enc, "E" || N || b) )
"""Calcola il byte di keystream del blocco b: i 8 bit più significativi di HMAC(K_enc, "E" || N || b)."""
def generate_keystream_byte(k_enc: bytes, nonce: bytes, block_index: int) -> int:

    _validate_k_enc(k_enc)
    validate_nonce(nonce)

    # b è codificato su 2 byte big-endian (T = 65.536)
    if not 0 <= int(block_index) < BLOCK_COUNT:
        raise ValueError(f"Indice del blocco fuori intervallo: {block_index}")

    message = b"E" + nonce + int(block_index).to_bytes(BLOCK_INDEX_BYTES, "big")

    # trunc8: il primo byte del digest contiene gli 8 bit più significativi
    return hmac.digest(k_enc, message, hashlib.sha256)[0]

# Keystream per tutti i blocchi dell'immagine: un byte diverso per ogni blocco ospitante
def generate_keystream(
    k_enc: bytes,
    nonce: bytes,
    block_count: int = BLOCK_COUNT,
) -> np.ndarray:

    if not 0 <= block_count <= BLOCK_COUNT:
        raise ValueError(f"block_count fuori intervallo: {block_count}")

    keystream = np.empty(block_count, dtype=np.uint8)
    for index in range(block_count):
        keystream[index] = generate_keystream_byte(k_enc, nonce, index)
    return keystream
#-----------------------------------------------------------------------------------------------------------------------



#-------------------------------- Cifratura e decifratura del recovery ------------------------------------------------
# Cifratura del recovery: C_b = rec[ pi_inv[b] ] XOR ks_b
"""
Cifra il recovery e lo dispone per blocco ospitante.

'permutation' è la permutazione ciclica π: il recovery del blocco
sorgente i viene ospitato nel blocco π(i). Per il blocco ospitante b si prende
quindi il recovery della sorgente π⁻¹(b) e lo si cifra con il keystream di b.

L'output ha la stessa forma e lo stesso tipo dell'input: 8 bit per blocco,
cifrario a flusso senza espansione.
"""
def encrypt_recovery(
    recovery: np.ndarray,
    permutation: np.ndarray,
    k_enc: bytes,
    nonce: bytes,
) -> np.ndarray:

    _validate_byte_array(recovery, "Il recovery")

    # Controlla che permutation sia una vera permutazione di {0, ..., T-1}
    if not isinstance(permutation, np.ndarray) or permutation.shape != (BLOCK_COUNT,):
        raise ValueError(f"La permutazione deve essere un array di forma {(BLOCK_COUNT,)}.")
    if not np.array_equal(np.sort(permutation), np.arange(BLOCK_COUNT)):
        raise ValueError("La permutazione non è valida.")

    # pi_inv[b] è la sorgente il cui recovery viene ospitato nel blocco b
    pi_inv = np.argsort(permutation)

    keystream = generate_keystream(k_enc, nonce)

    return np.bitwise_xor(recovery[pi_inv], keystream).astype(np.uint8)

# Decifratura del recovery: rec_b = C_b XOR ks_b
"""
Decifra il recovery estratto dai blocchi ospitanti.

Il risultato è indicizzato per blocco ospitante: l'elemento h contiene il
recovery della sorgente i tale che π(i) = h. Il recovery di un blocco sorgente i
si legge quindi in posizione h = π(i).

La decifratura non autentica: con una chiave o un nonce errati restituisce byte
errati senza sollevare errori. La verifica spetta al tag di autenticazione.
"""
def decrypt_recovery(
    encrypted: np.ndarray,
    k_enc: bytes,
    nonce: bytes,
) -> np.ndarray:

    _validate_byte_array(encrypted, "Il recovery cifrato")

    keystream = generate_keystream(k_enc, nonce)

    return np.bitwise_xor(encrypted, keystream).astype(np.uint8)
#-----------------------------------------------------------------------------------------------------------------------
