"""Pipeline inversa: verifica, localizzazione e self-recovery."""

import numpy as np

from .authentication import verify_tags
from .blocks import join_blocks, split_into_blocks
from .constants import BLOCK_COUNT, IMAGE_HEIGHT, IMAGE_WIDTH
from .encryption import decrypt_recovery
from .embedding import extract_payload
from .keys import derive_subkeys
from .mapping import permute_block_indices
from .nonce import validate_nonce
from .recovery import decode_recovery


PROVENANCE_UNTOUCHED = 0
PROVENANCE_PRIMARY = 1
PROVENANCE_FALLBACK = 2
PROVENANCE_UNRESOLVED = 3

#---------------------------Funzione di supporto per la validazione dell'immagine ricevuta-----------------------------
def _validate_received_image(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray):
        raise TypeError("L'immagine ricevuta deve essere un numpy.ndarray.")
    if image.dtype != np.uint8:
        raise TypeError("L'immagine ricevuta deve avere dtype uint8.")
    if image.shape != (IMAGE_HEIGHT, IMAGE_WIDTH):
        raise ValueError(
            f"Dimensioni non valide: {image.shape}. "
            f"Attese {(IMAGE_HEIGHT, IMAGE_WIDTH)}."
        )
#----------------------------------------------------------------------------------------------------

#---------------- Ricostruzione di un blocco a partire dal byte di recovery fino alla quantizzazione-----------------------------
def _reconstruct_block(recovery_byte: int) -> np.ndarray:

    # 1. Decodifica il byte di recovery per ottenere i coefficienti quantizzati s1 e s2.
    s1, s2 = decode_recovery(int(recovery_byte))

    # 2. Ricostruisce i coefficienti DCT utilizzati nella fase di codifica. d12 viene riportato alla scala originale.
    d11 = s1
    d12 = 4 * s2

    # 3. Ricostruisce i valori approssimati dei quattro pixel del blocco 2x2 a partire dai coefficienti disponibili.
    values = np.array([
        [(d11 + d12) / 2.0, (d11 - d12) / 2.0],
        [(d11 + d12) / 2.0, (d11 - d12) / 2.0],
    ], dtype=np.float64)

    # 4. Arrotonda i valori all'intero più vicino. 
    # Per i valori a metà utilizza la regola half-away-from-zero.
    rounded = np.where(
        values >= 0,
        np.floor(values + 0.5),
        np.ceil(values - 0.5),
    )

    # 5. Limita i valori quantizzati all'intervallo [-8, 7],
    #    corrispondente ai 16 livelli previsti dalla quantizzazione.
    quantized = np.clip(rounded, -8, 7).astype(np.int16)

    # 6. Riporta i valori quantizzati nello spazio dei livelli
    #    di grigio a 8 bit, scegliendo il centro di ogni intervallo
    #    di 16 livelli.
    pixels = 16 * (quantized + 8) + 8

    # 7. Restituisce il blocco ricostruito come matrice di pixel
    #    a 8 bit (valori compresi tra 0 e 255).
    return pixels.astype(np.uint8)
#-------------------------------------------------------------------------------------------------



#---------------------------- Individuazione dei blocchi sospetti considerando i vicini ------------------------------------------------------------------
#match: array contenente il risultato della verifica HMAC per ogni blocco.
#threshold: soglia minima di vicini sospetti. Il valore predefinito è 5.

def _tamper_mask_with_neighborhood(match: np.ndarray, threshold: int = 5) -> np.ndarray:

    #controllo che l'array match abbia la forma corretta e sia di tipo booleano, e che la soglia sia compresa tra 0 e 8.
    if match.shape != (BLOCK_COUNT,) or match.dtype != np.bool_:
        raise ValueError("match deve essere un array booleano di 65.536 elementi.")
    if not 0 <= threshold <= 8:
        raise ValueError("La soglia deve essere compresa tra 0 e 8.")

    # Inverte il risultato della verifica HMAC per ottenere i blocchi sospetti, true passa a fale e viceversa.
    flagged = ~match #utile in modo tale che i blocchi sospetti siano True e quelli validi siano False.
    # Grdid 2D dei blocchi sospetti, con dimensioni 256x256.
    grid = flagged.reshape(IMAGE_HEIGHT // 2, IMAGE_WIDTH // 2)
    # inizializza un array per contare i vicini sospetti per ogni blocco.
    neighbor_count = np.zeros_like(grid, dtype=np.uint8)

    # Per contare i vicini, utilizza un padding per evitare problemi ai bordi e somma i valori dei vicini.
    padded = np.pad(grid, 1, mode="constant", constant_values=False)
    for dr in (-1, 0, 1): #-1 , 0, 1 rappresentano gli spostamenti in righe e colonne per i vicini.
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            neighbor_count += padded[
                1 + dr:1 + dr + grid.shape[0],
                1 + dc:1 + dc + grid.shape[1]
            ]

    # Espande la maschera dei blocchi sospetti includendo anche i blocchi non ancora segnalati
    # che hanno almeno un numero di vicini sospetti pari o superiore alla soglia.
    # La condizione (~grid) seleziona i blocchi non già sospetti, mentre
    # (neighbor_count >= threshold) individua quelli che hanno abbastanza vicini sospetti.
    # L'operatore OR (|) mantiene tutti i blocchi già sospetti e aggiunge quelli che
    # soddisfano la nuova condizione. Le operazioni NumPy vengono eseguite elemento per elemento
    # sull'intera matrice, senza necessità di un ciclo for esplicito.
    expanded = grid | ((~grid) & (neighbor_count >= threshold))
    return expanded.reshape(BLOCK_COUNT)
#-------------------------------------------------------------------------------------------------  


#----------- Questa funzione cerca di ricostruirli utilizzando i blocchi vicini che sono ancora validi.--------------------------------------------------------------------
def _spatial_fallback(blocks: np.ndarray, provenance: np.ndarray,
                      max_iterations: int = 16,
                      min_valid_neighbors: int = 4) -> None:

    # Calcola il numero di righe e colonne della griglia dei blocchi.
    # Per un'immagine 512x512 divisa in blocchi 2x2, la griglia è 256x256.
    rows = IMAGE_HEIGHT // 2
    cols = IMAGE_WIDTH // 2

    # Ripete il procedimento fino al numero massimo di iterazioni consentite.
    for _ in range(max_iterations):

        # Crea una lista vuota in cui salvare temporaneamente
        # i blocchi che verranno ricostruiti durante questa iterazione.
        updates = []

        # Seleziona gli indici dei blocchi che hanno ancora lo stato UNRESOLVED.
        for index in np.flatnonzero(provenance == PROVENANCE_UNRESOLVED):

            # Converte l'indice del blocco nelle sue coordinate:
            # r indica la riga, c indica la colonna della griglia.
            r, c = divmod(int(index), cols)

            # Crea una lista vuota in cui inserire i blocchi vicini validi.
            neighbors = []

            # Controlla le righe vicine al blocco: sopra, stessa riga e sotto.
            for dr in (-1, 0, 1):

                # Controlla le colonne vicine: sinistra, stessa colonna e destra.
                for dc in (-1, 0, 1):

                    # Salta la posizione centrale, perché rappresenta
                    # il blocco da ricostruire e non un suo vicino.
                    if dr == 0 and dc == 0:
                        continue

                    # Calcola le coordinate del blocco vicino.
                    nr, nc = r + dr, c + dc

                    # Verifica che il vicino si trovi all'interno della griglia,
                    # evitando di considerare posizioni fuori dai bordi.
                    if 0 <= nr < rows and 0 <= nc < cols:

                        # Converte le coordinate del vicino nel suo indice.
                        ni = nr * cols + nc

                        # Considera valido il vicino solo se è originale,
                        # recuperato con il metodo principale o già ricostruito
                        # con il metodo Fallback.
                        if provenance[ni] in (
                            PROVENANCE_UNTOUCHED, PROVENANCE_PRIMARY,
                            PROVENANCE_FALLBACK
                        ):

                            # Aggiunge alla lista il blocco vicino,
                            # convertendo i suoi pixel in numeri decimali.
                            neighbors.append(blocks[ni].astype(np.float64))

            # Se sono stati trovati almeno 4 vicini validi,
            # è possibile tentare la ricostruzione del blocco.
            if len(neighbors) >= min_valid_neighbors:

                # Calcola la media dei pixel dei blocchi vicini,
                # considerando separatamente ogni posizione del blocco 2x2.
                mean_block = np.mean(np.stack(neighbors), axis=0)

                # Salva temporaneamente l'indice del blocco e quello ricostruito.
                # Arrotonda i valori, li limita tra 0 e 255
                # e li converte in interi a 8 bit.
                updates.append((int(index), np.clip(
                    np.floor(mean_block + 0.5), 0, 255
                ).astype(np.uint8)))

        # Se non è stato possibile ricostruire nessun blocco,
        # interrompe il procedimento.
        if not updates:
            break

        # Applica tutti gli aggiornamenti salvati durante questa iterazione.
        for index, block in updates:

            # Sostituisce il blocco irrisolto con quello ricostruito.
            blocks[index] = block

            # Aggiorna lo stato del blocco indicando che è stato
            # ricostruito attraverso il metodo Fallback.
            provenance[index] = PROVENANCE_FALLBACK
#-------------------------------------------------------------------------------------------------


#---------------------------- Funzione principale per il recupero dell'immagine con watermark ---------------------------------------------
def recover_watermarked_image(
    received_image: np.ndarray,
    k_m: bytes,
    k_a: bytes,
    nonce: bytes,
    max_fallback_iterations: int = 16,
    min_valid_neighbors: int = 4,
    neighborhood_threshold: int = 5,
) -> dict:

    # Controlla che l'immagine ricevuta rispetti le caratteristiche richieste dal progetto.
    _validate_received_image(received_image)

    # Verifica che il nonce fornito sia valido.
    validate_nonce(nonce)

    # Deriva due sottochiavi dalla chiave principale k_a:
    # k_enc serve per decifrare le informazioni di recovery,
    # k_mac serve per verificare l'autenticità dei blocchi tramite HMAC.
    k_enc, k_mac = derive_subkeys(k_a)

    # Divide l'immagine ricevuta in blocchi da 2x2 pixel.
    received_blocks = split_into_blocks(received_image)

    # Estrae dai blocchi le informazioni di recovery cifrate e i tag HMAC.
    encrypted, tags = extract_payload(received_blocks)

    # Verifica l'autenticità di ogni blocco confrontando i tag HMAC.
    # Restituisce un array booleano: True se la verifica è superata, False altrimenti.
    direct_match = verify_tags(
        received_blocks, encrypted, tags, k_mac, nonce
    )

    # Crea la maschera dei blocchi sospetti, includendo anche quelli
    # che hanno un numero di vicini sospetti pari o superiore alla soglia.
    tamper_mask = _tamper_mask_with_neighborhood(
        direct_match, threshold=neighborhood_threshold
    )

    # Ricostruisce la permutazione utilizzata per distribuire
    # le informazioni di recovery tra i blocchi dell'immagine.
    permutation = permute_block_indices(BLOCK_COUNT, k_m, nonce)

    # Decifra le informazioni di recovery estratte dai blocchi ospiti.
    decrypted_by_host = decrypt_recovery(encrypted, k_enc, nonce)

    # Crea una copia dei blocchi ricevuti, sulla quale verranno effettuate
    # le operazioni di recupero senza modificare direttamente l'immagine originale.
    output_blocks = received_blocks.copy()

    # Crea un array che tiene traccia dello stato di ogni blocco.
    # Inizialmente tutti i blocchi vengono considerati intatti (UNTOUCHED).
    provenance = np.full(BLOCK_COUNT, PROVENANCE_UNTOUCHED, dtype=np.uint8)

    # Imposta come irrisolti (UNRESOLVED) tutti i blocchi segnalati
    # come sospetti dalla maschera delle manomissioni.
    provenance[tamper_mask] = PROVENANCE_UNRESOLVED

    # Il recovery della sorgente i è conservato nell'ospite h = pi[i].
    # Scorre tutti gli indici dei blocchi segnalati come sospetti.
    for source_index in np.flatnonzero(tamper_mask):

        # Utilizza la permutazione per individuare il blocco ospite
        # che contiene le informazioni di recovery del blocco sorgente.
        host_index = int(permutation[source_index])

        # Controlla che il blocco ospite abbia superato la verifica HMAC.
        # Solo in questo caso le sue informazioni di recovery vengono utilizzate.
        if direct_match[host_index]:

            # Recupera le informazioni decifrate dal blocco ospite,
            # ricostruisce il blocco sorgente e lo inserisce nell'immagine di output.
            output_blocks[source_index] = _reconstruct_block(
                int(decrypted_by_host[host_index])
            )

            # Aggiorna lo stato del blocco indicando che è stato recuperato
            # attraverso il metodo principale (PRIMARY).
            provenance[source_index] = PROVENANCE_PRIMARY

    # Avvia il recupero spaziale (Fallback) per provare a ricostruire
    # i blocchi che sono ancora nello stato UNRESOLVED.
    _spatial_fallback(
        output_blocks,
        provenance,
        max_iterations=max_fallback_iterations,
        min_valid_neighbors=min_valid_neighbors,
    )

    # Restituisce un dizionario contenente tutti i risultati del recupero.
    return {

        # Maschera booleana che indica quali blocchi sono stati segnalati come sospetti.
        "tamper_mask": tamper_mask,

        # Risultato della verifica HMAC effettuata inizialmente su ogni blocco.
        "direct_match": direct_match,

        # Riunisce tutti i blocchi recuperati per ottenere nuovamente
        # l'immagine completa, in formato 512x512.
        "recovered_image": join_blocks(output_blocks),

        # Array che indica lo stato finale di ogni blocco:
        # UNTOUCHED, PRIMARY, FALLBACK oppure UNRESOLVED.
        "provenance": provenance,

        # Calcola il numero di blocchi appartenenti a ciascuna categoria.
        "counts": {

            # Conta i blocchi rimasti intatti.
            "untouched": int(np.count_nonzero(provenance == PROVENANCE_UNTOUCHED)),

            # Conta i blocchi recuperati con il metodo principale.
            "primary_recovery": int(np.count_nonzero(provenance == PROVENANCE_PRIMARY)),

            # Conta i blocchi ricostruiti utilizzando il metodo Fallback.
            "fallback": int(np.count_nonzero(provenance == PROVENANCE_FALLBACK)),

            # Conta i blocchi che non è stato possibile recuperare.
            "unresolved": int(np.count_nonzero(provenance == PROVENANCE_UNRESOLVED)),

            # Conta i blocchi che hanno fallito direttamente la verifica HMAC.
            "detected_directly": int(np.count_nonzero(~direct_match)),

            # Conta tutti i blocchi segnalati dalla maschera,
            # compresi quelli aggiunti attraverso il controllo dei vicini.
            "flagged_after_neighborhood": int(np.count_nonzero(tamper_mask)),
        },
    }

#-------------------------------------------------------------------------------------------------
#-------------------------------------------------------------------------------------------------
