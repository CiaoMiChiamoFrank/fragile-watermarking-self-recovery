import warnings
from pathlib import Path

import numpy as np
from PIL import Image

from .authentication import generate_tags
from .blocks import join_blocks, split_into_blocks
from .constants import (
    BLOCK_COUNT,
    IMAGE_EXTENSIONS,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    LOSSY_IMAGE_EXTENSIONS
)
from .embedding import embed_payload
from .encryption import encrypt_recovery
from .keys import derive_subkeys
from .mapping import permute_block_indices
from .nonce import save_nonce, validate_nonce
from .preprocessing import clear_three_lsb
from .recovery import generate_recovery_for_blocks



#------------------------------- Funzioni interne di validazione ---------------------------------------------------------
# Controlla che l'immagine sia un array numpy 512x512 uint8
def _validate_image(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray):
        raise TypeError("L'immagine deve essere un numpy.ndarray.")
    if image.dtype != np.uint8:
        raise TypeError("L'immagine deve avere dtype uint8.")
    if image.shape != (IMAGE_HEIGHT, IMAGE_WIDTH):
        raise ValueError(
            f"Dimensioni non valide: {image.shape}. "
            f"Attese {(IMAGE_HEIGHT, IMAGE_WIDTH)}."
        )

# Controlla il percorso di uscita: tipo, estensione accettata e cartella esistente
def _validate_output_path(path: str | Path) -> Path:
    if not isinstance(path, (str, Path)):
        raise TypeError("Il percorso di uscita deve essere una stringa o un Path.")

    path = Path(path)

    if path.suffix.lower() not in IMAGE_EXTENSIONS:
        raise ValueError(
            f"Estensione non supportata: '{path.suffix}'. "
            f"Estensioni accettate: {', '.join(IMAGE_EXTENSIONS)}."
        )
    if not path.parent.is_dir():
        raise FileNotFoundError(f"Cartella di uscita non trovata: {path.parent}")

    return path
#-----------------------------------------------------------------------------------------------------------------------



#-------------------------------- Pipeline di embedding (sezione 3.9) --------------------------------------------------
"""
Esegue la pipeline di embedding completa e restituisce l'immagine marcata W.

INPUT: H (512x512 uint8), K_M, K_A, N (128 bit casuale, pubblico).
Il nonce va generato dal chiamante con generate_nonce() e non va mai riutilizzato
con le stesse chiavi; insieme a W si distribuisce N (save_watermarked_image).

Fasi: 
1. Z = H & ~7; 
2. blocchi 2x2; 
3. recovery; 
4. permutazione di Sattolo da K_M e N;
5. cifratura del recovery con K_enc; 
6. tag con K_mac; 
7. embedding di C_b || T_b nei 3 LSB;
8. ricomposizione in W. Non si applica alcuna IDCT all'immagine.
"""
def embed_watermark(
    image: np.ndarray,
    k_m: bytes,
    k_a: bytes,
    nonce: bytes,
) -> np.ndarray:

    _validate_image(image)
    validate_nonce(nonce)

    # K_enc e K_mac derivate da K_A
    k_enc, k_mac = derive_subkeys(k_a)

    # Fasi 1 e 2: preparazione e suddivisione in blocchi 2x2 (ordine raster)
    blocks = split_into_blocks(clear_three_lsb(image))

    # Fase 3: recovery di 8 bit per ogni blocco sorgente
    recovery = generate_recovery_for_blocks(blocks)

    # Fase 4: mappatura, il recovery della sorgente i viene ospitato nel blocco pi[i]
    permutation = permute_block_indices(BLOCK_COUNT, k_m, nonce)

    # Fase 5: C_b = rec[pi_inv[b]] XOR ks_b
    encrypted = encrypt_recovery(recovery, permutation, k_enc, nonce)

    # Fase 6: T_b = trunc4(HMAC(K_mac, "T" || N || b || MSB5(b) || C_b))
    tags = generate_tags(blocks, encrypted, k_mac, nonce)

    # Fase 7: P_b = C_b || T_b nei 3 LSB dei 4 pixel del blocco
    marked_blocks = embed_payload(blocks, encrypted, tags)

    # Fase 8: ricomposizione dei blocchi nell'immagine marcata W
    return join_blocks(marked_blocks)
#-----------------------------------------------------------------------------------------------------------------------



#-------------------------------- Salvataggio dell'immagine marcata (Fase 8) -------------------------------------------
"""
Salva l'immagine marcata W e, accanto, il nonce N in chiaro.

Il formato si sceglie dall'estensione del percorso (.png, .jpg, .jpeg, .webp, .bmp).
PNG e BMP sono senza perdita; il WebP viene salvato in modalità lossless.
Il JPEG viene accettato ma è con perdita: altera i 3 LSB e distrugge il watermark,
quindi viene emesso un avviso. Per un'immagine verificabile usare il PNG.

N viene salvato con save_nonce nel file JSON affiancato (stesso nome, estensione .json,
nonce in esadecimale). Tutti gli input si validano prima di scrivere qualsiasi file.
Restituisce il percorso dell'immagine salvata.
"""
def save_watermarked_image(
    image: np.ndarray,
    nonce: bytes,
    path: str | Path,
) -> Path:

    _validate_image(image)
    validate_nonce(nonce)
    path = _validate_output_path(path)

    suffix = path.suffix.lower()

    if suffix in LOSSY_IMAGE_EXTENSIONS:
        warnings.warn(
            "Il JPEG è un formato con perdita: i 3 LSB vengono alterati e il watermark "
            "non sarà più verificabile. Usare un formato senza perdita come il PNG.",
            stacklevel=2,
        )

    # Il WebP di Pillow è con perdita per default: si forza la modalità lossless
    options = {"lossless": True} if suffix == ".webp" else {}

    Image.fromarray(image).save(path, **options)
    save_nonce(nonce, path)

    return path
#-----------------------------------------------------------------------------------------------------------------------
