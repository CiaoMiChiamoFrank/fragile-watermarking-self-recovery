import numpy as np

# quantize_block() lavora su un singolo blocco 2×2.
# quantize_blocks() lavora contemporaneamente su tutti i blocchi dell'immagine.

def quantize_block(block: np.ndarray) -> np.ndarray:
    """
    Letteralmente la quantizzazione definita nel progetto, viene applicata ai 4 pixel:
      f5 = pixel >> 3
      G  = floor(f5 / 2)
      G' = G - 8
    Restituisce una matrice 2x2 di interi in [-8, 7].
    """

    #controllo sulla forma del blocco
    if block.shape != (2, 2):
        raise ValueError("Il blocco deve essere 2x2.")

    #block.astype(np.uint8)  # Ci assicura che i valori siano uint8
    #shift a destra di 3 bit, eliminiamo i 3 bit meno significativi
    #astype(np.int16)  # Convertiamo i risultati in interi a 16 bit con segno.

    #esmpio: 
    # valore iniziale --> 173 = 10101101 
    # dopo shift di tre --> 10101101 >> 3 = 00010101 = 21
    f5 = np.right_shift(block.astype(np.uint8), 3).astype(np.int16)

    # la funzione floor_divide esegue una divisione intera arrotondando verso il basso.
    g = np.floor_divide(f5, 2)

    # sottraiamo 8 per ottenere il valore finale G' che sarà compreso tra -8 e 7.
    return (g - 8).astype(np.int16)


def quantize_blocks(blocks: np.ndarray) -> np.ndarray:

    # Controllo sulla forma dei blocchi
    if blocks.ndim != 3 or blocks.shape[1:] != (2, 2):
        raise ValueError("Attesa forma (numero_blocchi, 2, 2).")


    # blocks.astype(np.uint8)  # Ci assicura che i valori siano uint8
    # shift a destra di 3 bit, eliminiamo i 3 bit meno significativiqre
    # astype(np.int16)  # Convertiamo i risultati in interi a 16 bit con segno.

    f5 = np.right_shift(blocks.astype(np.uint8), 3).astype(np.int16)

    # la funzione floor_divide esegue una divisione intera arrotondando verso il basso.
    # sottraiamo 8 per ottenere il valore finale G' che sarà compreso tra -8 e 7.
    # astype(np.int16)  # Convertiamo i risultati in interi a 16 bit con segno.
    return (np.floor_divide(f5, 2) - 8).astype(np.int16)


"""
Perché ci sono due funzioni per la quantizzazione? 

1. Perché la prima è utile per lavorare e testare un singolo blocco
2. La seconda è quella che utilizzeremo realmente nel progetto, elaborando tutti i 65.536 blocchi in un'unica operazione vettorializzata.

"""
