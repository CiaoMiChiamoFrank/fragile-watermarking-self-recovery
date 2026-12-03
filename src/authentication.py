import hashlib
import hmac

import numpy as np

from .constants import (
    BLOCK_COUNT,
    BLOCK_INDEX_BYTES,
    BLOCK_SIZE,
    KEY_MIN_BYTES,
    TAG_BITS
)
from .nonce import validate_nonce



#------------------------------- Funzioni interne di validazione ---------------------------------------------------------
# Controlla che K_mac sia una chiave valida (almeno 128 bit)
def _validate_k_mac(k_mac: bytes) -> None:
    if not isinstance(k_mac, bytes) or len(k_mac) < KEY_MIN_BYTES:
        raise ValueError("K_mac deve essere di tipo bytes e di almeno 128 bit.") #solleva (lancia) un'eccezione

# Controlla che un singolo blocco sia una matrice 2x2 di pixel uint8
def _validate_block(block: np.ndarray) -> None:
    if not isinstance(block, np.ndarray):
        raise TypeError("Il blocco deve essere un numpy.ndarray.")
    if block.dtype != np.uint8:
        raise TypeError("Il blocco deve avere dtype uint8.")
    if block.shape != (BLOCK_SIZE, BLOCK_SIZE):
        raise ValueError(
            f"Il blocco ha forma non valida {block.shape}. Attesa {(BLOCK_SIZE, BLOCK_SIZE)}."
        )

# Controlla che l'array dei blocchi contenga tutti i 65.536 blocchi 2x2 uint8
def _validate_blocks(blocks: np.ndarray) -> None:
    if not isinstance(blocks, np.ndarray):
        raise TypeError("I blocchi devono essere un numpy.ndarray.")
    if blocks.dtype != np.uint8:
        raise TypeError("I blocchi devono avere dtype uint8.")
    if blocks.shape != (BLOCK_COUNT, BLOCK_SIZE, BLOCK_SIZE):
        raise ValueError(
            f"Blocchi: forma non valida {blocks.shape}. "
            f"Attesa {(BLOCK_COUNT, BLOCK_SIZE, BLOCK_SIZE)}."
        )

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



#-------------------------------- Codifica MSB5 ------------------------------------------------------------------------
# MSB5(b): i 5 MSB (pixel >> 3) dei 4 pixel del blocco in ordine raster, 20 bit completati con 4 zeri a 3 byte
"""
Codifica i 5 MSB dei 4 pixel del blocco in 3 byte.

I pixel si leggono in ordine raster (a, b, c, e); ogni valore pixel >> 3 occupa
5 bit, MSB per primo. I 20 bit ottenuti si completano con 4 zeri in coda.
Esempio: [173, 255; 0, 8] -> 10101 11111 00000 00001 0000 -> AF C0 10.

Lo shift elimina i 3 LSB: il risultato è identico per H, per Z = H & ~7 e per
l'immagine marcata W, quindi coincide in embedding e in verifica.
"""
def encode_msb5(block: np.ndarray) -> bytes:

    _validate_block(block)

    value = 0
    for pixel in block.reshape(-1):
        value = (value << 5) | (int(pixel) >> 3)

    # 4 zeri in coda: 20 bit + 4 bit = 24 bit = 3 byte
    return (value << 4).to_bytes(3, "big")
#-----------------------------------------------------------------------------------------------------------------------



#-------------------------------- Tag di autenticazione ----------------------------------------------------------------
# Tag di 4 bit per un singolo blocco ospitante: T_b = trunc4( HMAC(K_mac, "T" || N || b || MSB5(b) || C_b) )
"""
Calcola il tag del blocco b: i 4 bit più significativi di HMAC(K_mac, "T" || N || b || MSB5(b) || C_b).

Schema encrypt-then-MAC: C_b è il recovery già cifrato ospitato nel blocco b.
La stessa funzione serve in verifica (T*[b]) passando i pixel ricevuti e C'_b.
"""
def generate_tag(
    k_mac: bytes,
    nonce: bytes,
    block_index: int,
    block: np.ndarray,
    encrypted_byte: int,
) -> int:

    _validate_k_mac(k_mac)
    validate_nonce(nonce)

    # b è codificato su 2 byte big-endian (T = 65.536)
    if not 0 <= int(block_index) < BLOCK_COUNT:
        raise ValueError(f"Indice del blocco fuori intervallo: {block_index}")

    # C_b è di 8 bit: si codifica su 1 byte
    if not 0 <= int(encrypted_byte) <= 255:
        raise ValueError("Il recovery cifrato deve essere un byte.")

    message = (
        b"T" #etichetta di dominio. Distingue questo HMAC da altri usi della stessa chiave.
        + nonce
        + int(block_index).to_bytes(BLOCK_INDEX_BYTES, "big") #trasforma l'indice del blocco b in 2 byte, così può essere concatenato agli altri pezzi del messaggio su cui si calcola l'HMAC. "big" è l'ordine dei byte (big-endian): prima il byte più significativo 
        + encode_msb5(block)
        + bytes([int(encrypted_byte)])
    )

    # trunc4: i 4 bit più significativi del primo byte del digest
    return hmac.digest(k_mac, message, hashlib.sha256)[0] >> (8 - TAG_BITS)

# Tag per tutti i blocchi dell'immagine: un valore di 4 bit (0...15) per ogni blocco ospitante
def generate_tags(
    blocks: np.ndarray,
    encrypted: np.ndarray,
    k_mac: bytes,
    nonce: bytes,
) -> np.ndarray:

    _validate_blocks(blocks)
    _validate_byte_array(encrypted, "Il recovery cifrato")

    tags = np.empty(BLOCK_COUNT, dtype=np.uint8)
    for index in range(BLOCK_COUNT):
        tags[index] = generate_tag(k_mac, nonce, index, blocks[index], encrypted[index])
    return tags
#-----------------------------------------------------------------------------------------------------------------------



#-------------------------------- Verifica dei tag ---------------------------------------------------------------------
# Verifica: Match[b] = (T'[b] == T*[b])
"""
Ricalcola T*[b] dai pixel ricevuti e da C'_b e lo confronta con il tag estratto T'_b.

Restituisce un array booleano per blocco: False significa che almeno un bit del
blocco (MSB, recovery cifrato o tag) è stato alterato. Il confronto usa
hmac.compare_digest, a tempo costante. L'estrazione di C' e T' dai 3 LSB,
la localizzazione e il recupero non sono compito di questa funzione.
"""
def verify_tags(
    blocks: np.ndarray,
    encrypted: np.ndarray,
    tags: np.ndarray,
    k_mac: bytes,
    nonce: bytes,
) -> np.ndarray:

    _validate_byte_array(tags, "I tag")
    if np.any(tags >> TAG_BITS):
        raise ValueError(f"I tag devono essere valori di {TAG_BITS} bit.")

    expected = generate_tags(blocks, encrypted, k_mac, nonce) #Ricalcola i tag attesi

    match = np.empty(BLOCK_COUNT, dtype=bool) #Confronta uno per uno
    for index in range(BLOCK_COUNT):
        match[index] = hmac.compare_digest(     #confrontano il tag ricevuto con il tag atteso per il blocco index
            bytes([int(tags[index])]), bytes([int(expected[index])])
        )
    return match
#-----------------------------------------------------------------------------------------------------------------------
