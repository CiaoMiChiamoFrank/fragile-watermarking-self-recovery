import numpy as np


# La funzione round_half_away_from_zero() arrotonda un numero in virgola mobile al numero intero più vicino,
# con la regola di arrotondare a metà strada lontano da zero. 
# Ad esempio, 2.5 diventa 3, -2.5 diventa -3, 2.4 diventa 2 e -2.4 diventa -2.
def round_half_away_from_zero(value: float) -> int:

    #Se il numero è positivo, aggiungiamo 0.5 e arrotondiamo per difetto.
    if value >= 0:
        return int(np.floor(value + 0.5))
    #Se il numero è negativo, sottraiamo 0.5 e arrotondiamo per eccesso.
    return int(np.ceil(value - 0.5))

# Funzione che codifica i valori d11 e d12 in un singolo byte (8 bit) per il recovery.
def encode_recovery(d11: float, d12: float) -> int:

    # Arrotondiamo d11 e d12 secondo le regole specificate.
    s1 = round_half_away_from_zero(d11)
    # Controlliamo che s1 sia nell'intervallo [-16, 14]. Se non lo è, solleviamo un'eccezione.
    if not -16 <= s1 <= 14:
        raise ValueError(f"d11 arrotondato fuori intervallo: {s1}")

    # Arrotondiamo d12 e limitiamo il risultato all'intervallo [-4, 3].
    #lo limitiamo a [-4, 3] perchè il valore codificato in recovery è rappresentato con 3 bit, quindi può rappresentare solo valori da -4 a 3.
    s2 = round_half_away_from_zero(d12 / 4.0)
    s2 = max(-4, min(3, s2))

    u1 = s1 + 16
    u2 = s2 + 4

    # Combiniamo u1 e u2 in un singolo byte (8 bit) usando l'operatore OR bit a bit.
    return (u1 << 3) | u2

# Funzione che decodifica un byte di recovery in due valori interi (u1, u2).
def decode_recovery(rec: int) -> tuple[int, int]:

    # Controlliamo che il valore di recovery sia un byte valido (tra 0 e 255). Se non lo è, solleviamo un'eccezione.
    if not 0 <= int(rec) <= 255:
        raise ValueError("Il recovery deve essere un byte.")

    # Estraiamo i due valori interi u1 e u2 dal byte di recovery usando operazioni bit a bit.
    u1 = (int(rec) >> 3) & 0b11111
    u2 = int(rec) & 0b111

    # Restituiamo i valori decodificati, sottraendo 16 da u1 e 4 da u2 per ottenere i valori originali.
    return u1 - 16, u2 - 4

# ------------ Funzione che genera il recovery per un singolo blocco dell'immagine. -----------------------------------------------------------
def generate_recovery_for_block(block: np.ndarray) -> int:
    from .quantization import quantize_block
    from .dct import dct_2x2

    quantized = quantize_block(block)
    d11, d12 = dct_2x2(quantized)
    return encode_recovery(d11, d12)
# --------------------------------------------------------------------------------------------------------------------------------------------

#------------- Funzione che usa tutto il processo di quantizzazione e DCT per generare il recovery per tutti i blocchi dell'immagine. -----------
def generate_recovery_for_blocks(blocks: np.ndarray) -> np.ndarray:
    from .quantization import quantize_blocks
    from .dct import dct_blocks

    quantized = quantize_blocks(blocks)
    d11, d12 = dct_blocks(quantized)
    encoded = np.empty(len(blocks), dtype=np.uint8)
    for index, (v11, v12) in enumerate(zip(d11, d12)):
        encoded[index] = encode_recovery(float(v11), float(v12))
    return encoded
# --------------------------------------------------------------------------------------------------------------------------------------------
