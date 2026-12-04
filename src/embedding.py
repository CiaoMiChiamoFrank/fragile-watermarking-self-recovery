import numpy as np

from .constants import (
    BLOCK_COUNT,
    BLOCK_SIZE,
    LSB_BITS,
    PAYLOAD_BITS,
    RECOVERY_BITS,
    TAG_BITS
)



#------------------------------- Funzioni interne di validazione ---------------------------------------------------------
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

# Controlla che i tag siano un array di 65.536 valori di 4 bit (0...15)
def _validate_tags(tags: np.ndarray) -> None:
    _validate_byte_array(tags, "I tag")
    if np.any(tags >> TAG_BITS):
        raise ValueError(f"I tag devono essere valori di {TAG_BITS} bit.")

# Controlla che C_b sia un byte e T_b un valore di 4 bit (versione per il singolo blocco)
def _validate_payload_values(encrypted_byte: int, tag: int) -> None:
    if not 0 <= int(encrypted_byte) < (1 << RECOVERY_BITS):
        raise ValueError("Il recovery cifrato deve essere un byte.")
    if not 0 <= int(tag) < (1 << TAG_BITS):
        raise ValueError(f"Il tag deve essere un valore di {TAG_BITS} bit.")
#-----------------------------------------------------------------------------------------------------------------------



#-------------------------------- Embedding nei 3 LSB ------------------------------------------------------------------
# Payload P_b = C_b || T_b (12 bit, C_b prima, MSB per primo, nessuna permutazione dei bit).
# Il bit di posizione p (0...11) va nel bit di peso 2^(p mod 3) del pixel p div 3, pixel in ordine raster [a b ; c e]:
#   p0, p1, p2   -> pixel a, pesi 1, 2, 4
#   p3, p4, p5   -> pixel b, pesi 1, 2, 4
#   p6, p7, p8   -> pixel c, pesi 1, 2, 4
#   p9, p10, p11 -> pixel e, pesi 1, 2, 4
# p0 è l'MSB di C_b, cioè il bit 11 del payload letto come intero: il bit di posizione p è quindi (P_b >> (11 - p)) & 1.
# Ne segue che i 3 LSB di ogni pixel contengono il gruppo di 3 bit del payload letto al contrario.
# Esempio: C_b = 11000110, T_b = 0011 -> P_b = 110 001 100 011 -> LSB dei pixel 011, 100, 001, 110.

"""
Incorpora P_b = C_b || T_b nei 3 LSB dei 4 pixel di un singolo blocco 2x2.

Ogni pixel diventa (pixel & ~7) | bit del payload: il risultato non dipende dai
3 LSB precedenti, quindi è identico partendo da H o da Z = H & ~7. I 5 MSB non
cambiano, quindi MSB5(b) e il tag restano validi (nessuna dipendenza circolare).
Esempio del documento: pixel 10101000 con bit di payload 101 -> 10101101 (168 -> 173).
"""
def embed_payload_in_block(block: np.ndarray, encrypted_byte: int, tag: int) -> np.ndarray:

    _validate_block(block)
    _validate_payload_values(encrypted_byte, tag)

    # Lo sostamento spostamento << 4 fa posto a destra per i 4 bit del tag, e | ce li inserisce.
    payload = (int(encrypted_byte) << TAG_BITS) | int(tag)

    # Si distribuiscono i 12 bit sui 4 pixel
    lsb = [0] * (BLOCK_SIZE * BLOCK_SIZE)
    for p in range(PAYLOAD_BITS):
        bit = (payload >> (PAYLOAD_BITS - 1 - p)) & 1
        lsb[p // LSB_BITS] |= bit << (p % LSB_BITS) # p // 3 indica in quale pixel va (0, 1, 2 o 3), perché ogni pixel ne riceve 3;

    # (pixel & ~7) | bit del payload
    # Maschera che tiene i 5 MSB e azzera i 3 LSB:
    #   (1 << 3) - 1 = 00000111 (i 3 LSB a 1)
    #   0xFF ^ 00000111 = 11111000 (XOR con 11111111 inverte i bit)
    msb_mask = 0xFF ^ ((1 << LSB_BITS) - 1)

    # block.reshape(-1) mette in fila i 4 pixel in ordine raster [a, b, c, e];
    # zip li accoppia con i rispettivi 3 bit di payload in lsb.
    # Per ogni pixel:
    #   pixel & msb_mask -> azzera i 3 LSB vecchi e lascia invariati i 5 MSB
    #   | value          -> scrive nei 3 LSB i bit del payload
    # Il risultato non dipende dai 3 LSB di partenza (stesso esito da H o da Z).
    # Esempio: 77 (01001101) & 11111000 = 72 (01001000); 72 | 100 = 76 (01001100)
    marked = [(int(pixel) & msb_mask) | value for pixel, value in zip(block.reshape(-1), lsb)]

    # Ricostruisce il blocco 2x2 di pixel uint8 dalla lista di 4 valori: [a, b, c, e] -> [a b ; c e]
    return np.array(marked, dtype=np.uint8).reshape(BLOCK_SIZE, BLOCK_SIZE)

# Embedding per tutti i blocchi dell'immagine: stessa regola, vettorizzata su tutti i 65.536 blocchi
def embed_payload(
    blocks: np.ndarray,
    encrypted: np.ndarray,
    tags: np.ndarray,
) -> np.ndarray:

    _validate_blocks(blocks)
    _validate_byte_array(encrypted, "Il recovery cifrato")
    _validate_tags(tags)

    # uint16 perché 12 bit non entrano in un uint8
    payload = (encrypted.astype(np.uint16) << TAG_BITS) | tags.astype(np.uint16)

    # Valore dei 3 LSB di ciascuno dei 4 pixel di ogni blocco
    lsb = np.zeros((BLOCK_COUNT, BLOCK_SIZE * BLOCK_SIZE), dtype=np.uint8)
    for p in range(PAYLOAD_BITS):
        bit = ((payload >> (PAYLOAD_BITS - 1 - p)) & 1).astype(np.uint8)
        lsb[:, p // LSB_BITS] |= bit << (p % LSB_BITS)

    # (pixel & ~7) | bit del payload
    msb_mask = np.uint8(0xFF ^ ((1 << LSB_BITS) - 1))
    marked = (blocks.reshape(BLOCK_COUNT, -1) & msb_mask) | lsb

    return marked.reshape(BLOCK_COUNT, BLOCK_SIZE, BLOCK_SIZE).astype(np.uint8)
#-----------------------------------------------------------------------------------------------------------------------



#-------------------------------- Estrazione dai 3 LSB -----------------------------------------------------------------
# Estrazione: P'_b = 12 bit dai 3 LSB dei 4 pixel (stessa regola della Fase 7); C'_b = P'_b[0:8], T'_b = P'_b[8:12]
"""
Legge il payload dai 3 LSB di un singolo blocco e lo separa in C'_b (8 bit) e T'_b (4 bit).

È l'inversa esatta di embed_payload_in_block. Non verifica nulla: il confronto
tra T'_b e il tag ricalcolato spetta a verify_tags (Fase 6, sezione 4.2).
"""
def extract_payload_from_block(block: np.ndarray) -> tuple[int, int]:

    _validate_block(block)

    pixels = [int(pixel) for pixel in block.reshape(-1)]

    payload = 0
    for p in range(PAYLOAD_BITS):
        bit = (pixels[p // LSB_BITS] >> (p % LSB_BITS)) & 1
        payload |= bit << (PAYLOAD_BITS - 1 - p)

    return payload >> TAG_BITS, payload & ((1 << TAG_BITS) - 1)

# Estrazione per tutti i blocchi dell'immagine: restituisce C' e T' come array uint8 di 65.536 valori
def extract_payload(blocks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:

    _validate_blocks(blocks)

    pixels = blocks.reshape(BLOCK_COUNT, -1)

    payload = np.zeros(BLOCK_COUNT, dtype=np.uint16)
    for p in range(PAYLOAD_BITS):
        bit = (pixels[:, p // LSB_BITS] >> (p % LSB_BITS)) & 1
        payload |= bit.astype(np.uint16) << (PAYLOAD_BITS - 1 - p)

    encrypted = (payload >> TAG_BITS).astype(np.uint8)
    tags = (payload & ((1 << TAG_BITS) - 1)).astype(np.uint8)
    return encrypted, tags
#-----------------------------------------------------------------------------------------------------------------------
