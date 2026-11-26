import hashlib
import hmac
import secrets

from .constants import KEY_MIN_BYTES, KEY_RECOMMENDED_BYTES



#------------------------------- Funzione interna -----------------------------------------------------------------------
#Funzione per generare una chiave segreta casuale sicura
"""Genera una chiave casuale crittograficamente sicura."""
def generate_secret_key(length: int = KEY_RECOMMENDED_BYTES) -> bytes:

    # Controlla che la lunghezza della chiave sia almeno di 16 byte (128 bit)
    if length < KEY_MIN_BYTES:
        raise ValueError("Le chiavi devono essere di almeno 16 byte (128 bit).")

    # Genera una chiave casuale sicura di lunghezza specificata
    return secrets.token_bytes(length)
#-----------------------------------------------------------------------------------------------------------------------



#-------------------------------- Funzioni di derivazione delle chiavi -------------------------------------------------
# Generazione di K_enc e K_mac da K_A mediante HMAC-SHA-256
"""Deriva K_enc e K_mac da K_A mediante HMAC-SHA-256."""
def derive_subkeys(k_a: bytes) -> tuple[bytes, bytes]:

    # Controlla che K_A sia di almeno 128 bit
    if len(k_a) < KEY_MIN_BYTES:
        raise ValueError("K_A deve essere di almeno 128 bit.")
    
    k_enc = hmac.new(k_a, b"ENC", hashlib.sha256).digest()
    k_mac = hmac.new(k_a, b"MAC", hashlib.sha256).digest()

    return k_enc, k_mac
#-----------------------------------------------------------------------------------------------------------------------


#-------------------------------- Funzione principale K_M e K_A ---------------------------------------------------------
# Generazione coppia di chiavi principali K_M e K_A, entrambe da 256 bit per default
def generate_key_pair() -> tuple[bytes, bytes]:
    return generate_secret_key(), generate_secret_key()
#------------------------------------------------------------------------------------------------------------------------
