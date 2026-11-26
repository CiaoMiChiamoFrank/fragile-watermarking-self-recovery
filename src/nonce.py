
import secrets
import json

from pathlib import Path

from .constants import NONCE_SIZE_BYTES

#------------------------------- Funzione per generare un nonce -------------------------------------------------
# Genera un nonce casuale sicuro di 128 bit (16 byte)
def generate_nonce() -> bytes:
    return secrets.token_bytes(NONCE_SIZE_BYTES)
#-----------------------------------------------------------------------------------------------------------------------


#------------------------------ Funzione per validare un nonce -------------------------------------------------
# Verifica che il nonce sia esattamente di 128 bit (16 byte)
def validate_nonce(nonce: bytes) -> None:
    if not isinstance(nonce, bytes) or len(nonce) != NONCE_SIZE_BYTES:
        raise ValueError(
            "Il nonce N deve essere esattamente di 128 bit (16 byte)."
        )
#----------------------------------------------------------------------------------------------------------------------

#------------------------------ Funzioni per salvare ------------------------------------------------------------------
def save_nonce(nonce: bytes, image_path: str | Path) -> Path:
    """
    Salva il nonce in formato esadecimale in un file JSON
    associato all'immagine marcata.

    Il file JSON viene creato nella stessa directory
    dell'immagine e utilizza il suo nome.
    """
    # Verifica la validità del nonce prima di salvarlo
    validate_nonce(nonce)

    # Convertiamo il percorso ricevuto in un oggetto Path
    image_path = Path(image_path)

    # crea il percorso del file JSON sostituendo l'estensione dell'immagine con .json
    # esempio: se l'immagine è "immagine.png", il file JSON sarà "immagine.json"
    metadata_path = image_path.with_suffix(".json")

    #dizionario di python: è utile perchè in futuro potremmo voler associare all'immagine altre informazioni utili.
    #esempio: metadata = {
    #    "nonce": nonce.hex(),
    #    "image_name": image_path.name,
    #    "author": "Nome Autore",
    #    "timestamp": "2024-06-01T12:00:00Z"
    #}
    metadata = {
        "nonce": nonce.hex()
    }

    #salva il dizionario in formato JSON nel file specificato
    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    return metadata_path
#-----------------------------------------------------------------------------------------------------------------------

# ------------------------------ Funzione per caricare il nonce --------------------------------------------------------
def load_nonce(image_path: str | Path) -> bytes:

    # crea oggetto Path dal percorso dell'immagine
    image_path = Path(image_path)

    # crea il percorso del file JSON sostituendo l'estensione dell'immagine con .json
    metadata_path = image_path.with_suffix(".json")

    # Verifica che il file dei metadati esista
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"File dei metadati non trovato: {metadata_path}"
        )

    # Legge il file JSON e carica il nonce
    with open(metadata_path, "r", encoding="utf-8") as file:
        metadata = json.load(file)
    # Estrae il nonce dai metadati e lo converte da esadecimale a bytes
    try:
        nonce = bytes.fromhex(metadata["nonce"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            "Nonce mancante o non valido nei metadati."
        ) from error

    # Verifica la validità del nonce caricato
    validate_nonce(nonce)

    return nonce
#-----------------------------------------------------------------------------------------------------------------------
