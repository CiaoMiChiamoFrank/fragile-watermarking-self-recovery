
import sys
import hmac
import hashlib

from pathlib import Path

import numpy as np

# Aggiunge la directory principale del progetto al percorso di ricerca
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.constants import BLOCK_COUNT
from src.keys import generate_key_pair, derive_subkeys
from src.nonce import generate_nonce
from src.preprocessing import load_grayscale_image, clear_three_lsb
from src.blocks import split_into_blocks, join_blocks, permute_block_indices
from src.recovery import generate_recovery_for_blocks
from src.encryption import (
    generate_keystream_byte,
    generate_keystream,
    encrypt_recovery,
    decrypt_recovery
)


#------------------------------ Dati di test -------------------------------------------------------

# Immagine reale utilizzata per i test
SOURCE_IMAGE = ROOT_DIR / "data" / "original" / "lenaGray512.jpeg"

# Seme usato solo per rendere riproducibile la permutazione di test
PERMUTATION_SEED = 12345


# Prepara recovery, permutazione e chiavi per i test sull'immagine reale
def prepare_test_data():

    image = clear_three_lsb(load_grayscale_image(SOURCE_IMAGE))
    blocks = split_into_blocks(image)
    recovery = generate_recovery_for_blocks(blocks)

    permutation = permute_block_indices(
        BLOCK_COUNT, np.random.default_rng(PERMUTATION_SEED)
    )

    _, k_a = generate_key_pair()
    k_enc, _ = derive_subkeys(k_a)
    nonce = generate_nonce()

    return blocks, recovery, permutation, k_enc, nonce


#------------------------------ Funzioni di embedding/estrazione per i test ---------------------------------
# Queste due funzioni servono solo
# a chiudere il round-trip: il payload è C_b || T_b (12 bit, C_b prima, MSB per primo);
# il bit di posizione p va nel bit di peso 2^(p mod 3) del pixel p div 3.
# Il tag di autenticazione (Fase 6) non esiste ancora: T_b è fissato a 0000.
# Da sostituire con le funzioni reali quando le Fasi 6 e 7 saranno implementate.

def embed_payload_for_test(blocks: np.ndarray, encrypted: np.ndarray) -> np.ndarray:

    payload = encrypted.astype(np.uint16) << 4          # C_b || 0000
    embedded = blocks.reshape(-1, 4).copy()

    for p in range(12):
        bit = (payload >> (11 - p)) & 1
        embedded[:, p // 3] |= (bit << (p % 3)).astype(np.uint8)

    return embedded.reshape(-1, 2, 2)

def extract_payload_for_test(blocks: np.ndarray) -> np.ndarray:

    pixels = blocks.reshape(-1, 4)
    payload = np.zeros(len(pixels), dtype=np.uint16)

    for p in range(12):
        bit = (pixels[:, p // 3] >> (p % 3)) & 1
        payload |= bit.astype(np.uint16) << (11 - p)

    # C'_b = primi 8 bit del payload
    return (payload >> 4).astype(np.uint8)


#------------------------------ Test keystream -------------------------------------------------------

def test_keystream():

    # Verifica che il keystream sia calcolato correttamente, sia deterministico,
    # non costante e dipenda da chiave, nonce e indice del blocco.

    print("\n[TEST] Keystream")

    _, k_a = generate_key_pair()
    k_enc, _ = derive_subkeys(k_a)
    nonce = generate_nonce()

    # Confronto con il calcolo diretto della formula trunc8(HMAC(K_enc, E || N || b))
    for index in [0, 1, 255, 256, 65535]:
        expected = hmac.new(
            k_enc, b"E" + nonce + index.to_bytes(2, "big"), hashlib.sha256  
        ).digest()[0]
        # "big" = big-endian: il byte più significativo viene per primo.
        # L'ordine deve essere lo stesso in cifratura e decifratura, altrimenti l'HMAC cambia.
        assert generate_keystream_byte(k_enc, nonce, index) == expected

    print("  Corrispondenza con trunc8(HMAC(K_enc, E || N || b)): OK")

    keystream = generate_keystream(k_enc, nonce)

    assert keystream.shape == (BLOCK_COUNT,)
    assert keystream.dtype == np.uint8

    # La versione vettoriale coincide con quella del singolo blocco
    for index in [0, 1, 2, 100, 1000, 65535]:
        assert int(keystream[index]) == generate_keystream_byte(k_enc, nonce, index)

    print("  Coerenza singolo blocco/tutti i blocchi: OK")

    # Determinismo
    assert np.array_equal(keystream, generate_keystream(k_enc, nonce))
    print("  Determinismo con stessi K_enc e N: OK")

    # Il keystream non è costante: cambia da blocco a blocco
    assert len(np.unique(keystream)) > 200
    print(f"  Valori distinti nel keystream: {len(np.unique(keystream))}/256")

    # Cambia al variare del nonce e della chiave
    assert not np.array_equal(keystream, generate_keystream(k_enc, generate_nonce()))
    other_k_enc, _ = derive_subkeys(generate_key_pair()[1])
    assert not np.array_equal(keystream, generate_keystream(other_k_enc, nonce))
    print("  Keystream diverso con nonce e chiave diversi: OK")

    # Separazione delle chiavi: K_enc e K_mac derivano dalla stessa K_A ma danno keystream diversi
    _, k_mac = derive_subkeys(k_a)
    assert not np.array_equal(keystream, generate_keystream(k_mac, nonce))
    print("  Keystream diverso con K_mac derivata dalla stessa K_A: OK")


#------------------------------ Test round-trip -------------------------------------------------------

def test_round_trip():

    print("\n[TEST] Round-trip cifra -> incorpora -> estrai -> decifra")

    blocks, recovery, permutation, k_enc, nonce = prepare_test_data()

    encrypted = encrypt_recovery(recovery, permutation, k_enc, nonce)

    # Il recovery cifrato è diverso dal recovery in chiaro (verifica che la cifratura abbia cambiato i dati)
    assert not np.array_equal(encrypted, recovery)

    # Incorporazione nei 3 LSB e ricomposizione dell'immagine marcata
    watermarked = join_blocks(embed_payload_for_test(blocks, encrypted))

    # I 5 MSB non devono essere modificati dall'embedding
    original = join_blocks(blocks)
    assert np.array_equal(watermarked >> 3, original >> 3)
    print("  5 MSB invariati dopo l'embedding: OK")

    # Estrazione dall'immagine marcata e decifratura
    extracted = extract_payload_for_test(split_into_blocks(watermarked))
    assert np.array_equal(extracted, encrypted)
    print("  Recovery cifrato estratto identico a quello incorporato: OK")

    decrypted = decrypt_recovery(extracted, k_enc, nonce)

    # decrypted è indicizzato per ospite: il recovery della sorgente i sta in pi[i]
    assert np.array_equal(decrypted[permutation], recovery)
    print("  Recovery decifrato per ogni sorgente i letto in pi[i]: OK")

    # Decifratura diretta senza passare dall'immagine
    assert np.array_equal(decrypt_recovery(encrypted, k_enc, nonce)[permutation], recovery)
    print("  Round-trip cifra/decifra: OK")


#------------------------------ Test chiave o nonce errati --------------------------------------------

def test_wrong_key_and_nonce():

    print("\n[TEST] Decifratura con chiave o nonce errati")

    _, recovery, permutation, k_enc, nonce = prepare_test_data()

    encrypted = encrypt_recovery(recovery, permutation, k_enc, nonce)

    # Chiave errata
    wrong_k_enc, _ = derive_subkeys(generate_key_pair()[1])
    wrong = decrypt_recovery(encrypted, wrong_k_enc, nonce)[permutation]

    assert not np.array_equal(wrong, recovery)
    wrong_fraction = np.mean(wrong != recovery)
    assert wrong_fraction > 0.99
    print(f"  Chiave errata: {wrong_fraction:.2%} dei byte di recovery sbagliati")

    # Nonce errato
    wrong = decrypt_recovery(encrypted, k_enc, generate_nonce())[permutation]

    assert not np.array_equal(wrong, recovery)
    wrong_fraction = np.mean(wrong != recovery)
    assert wrong_fraction > 0.99
    print(f"  Nonce errato: {wrong_fraction:.2%} dei byte di recovery sbagliati")

    # La decifratura non autentica: non solleva errori (il controllo spetta al tag, Fase 6)
    print("  Nessun errore sollevato: il rilevamento spetta al tag di autenticazione")


#------------------------------ Test dimensione e capacità ---------------------------------------------

def test_size_and_capacity():

    print("\n[TEST] Dimensione del recovery cifrato e capacità del watermark")

    _, recovery, permutation, k_enc, nonce = prepare_test_data()

    encrypted = encrypt_recovery(recovery, permutation, k_enc, nonce)

    # Cifrario a flusso: nessuna espansione né padding
    assert encrypted.shape == recovery.shape
    assert encrypted.dtype == recovery.dtype
    assert encrypted.nbytes == recovery.nbytes == BLOCK_COUNT

    recovery_bits = encrypted.itemsize * 8
    tag_bits = 4
    capacity_bits = 4 * 3        # 4 pixel x 3 LSB

    # 8 bit di recovery cifrato + 4 bit di tag = 12 bit = capacità del blocco
    assert recovery_bits + tag_bits == capacity_bits

    print(f"  Recovery in chiaro: {recovery.nbytes} byte; cifrato: {encrypted.nbytes} byte")
    print(f"  Bit per blocco: {recovery_bits} (recovery) + {tag_bits} (tag) = {capacity_bits} (capacità)")

    # Il keystream è bilanciato: i bit cifrati sono circa metà a 1 (indistinguibili da bit casuali)
    ones = np.unpackbits(encrypted).mean()
    assert 0.45 < ones < 0.55
    print(f"  Frazione di bit a 1 nel recovery cifrato: {ones:.3f}")


#------------------------------ Test input non validi ---------------------------------------------------

def test_invalid_inputs():

    print("\n[TEST] Input non validi")

    _, recovery, permutation, k_enc, nonce = prepare_test_data()

    def assert_raises(error_type, function, *args):
        try:
            function(*args)
        except error_type:
            return
        raise AssertionError(f"{function.__name__} non ha sollevato {error_type.__name__}.")

    # Chiave troppo corta o di tipo errato
    assert_raises(ValueError, generate_keystream_byte, b"1234", nonce, 0) #è una chiave di 4 byte (32 bit)
    assert_raises(ValueError, generate_keystream_byte, "chiave", nonce, 0)
    print("  Rifiuto K_enc non valida: OK")

    # Nonce non valido
    assert_raises(ValueError, generate_keystream_byte, k_enc, b"corto", 0)
    assert_raises(ValueError, encrypt_recovery, recovery, permutation, k_enc, b"corto")
    print("  Rifiuto nonce non valido: OK")

    # Indice del blocco fuori intervallo
    assert_raises(ValueError, generate_keystream_byte, k_enc, nonce, -1)
    assert_raises(ValueError, generate_keystream_byte, k_enc, nonce, BLOCK_COUNT) #Manca b
    print("  Rifiuto indice del blocco fuori intervallo: OK")

    # Recovery con forma o tipo errati
    assert_raises(ValueError, encrypt_recovery, recovery[:10], permutation, k_enc, nonce)
    assert_raises(TypeError, encrypt_recovery, recovery.astype(np.int16), permutation, k_enc, nonce)
    assert_raises(ValueError, decrypt_recovery, recovery[:10], k_enc, nonce)
    print("  Rifiuto recovery con forma o tipo errati: OK")

    # Permutazione non valida
    assert_raises(ValueError, encrypt_recovery, recovery, permutation[:10], k_enc, nonce)
    assert_raises(ValueError, encrypt_recovery, recovery, np.zeros(BLOCK_COUNT, dtype=np.intp), k_enc, nonce)
    print("  Rifiuto permutazione non valida: OK")


#--------------------------------------- MAIN -------------------------------------------------------

def main():

    print("=" * 65)
    print("             TEST MODULO ENCRYPTION.PY")
    print("=" * 65)

    tests = [
        ("Keystream", test_keystream),
        ("Round-trip cifra/incorpora/estrai/decifra", test_round_trip),
        ("Chiave o nonce errati", test_wrong_key_and_nonce),
        ("Dimensione e capacità", test_size_and_capacity),
        ("Input non validi", test_invalid_inputs)
    ]

    passed = 0
    failed = 0

    for test_name, test_function in tests:

        try:
            test_function()
            passed += 1

        except Exception as error:
            failed += 1
            print(f"\n[ERRORE] {test_name}")
            print(f"  Dettaglio: {error}")

    print("\n" + "=" * 65)
    print("                 RIEPILOGO FINALE")
    print("=" * 65)

    print(f"Test superati: {passed}/{len(tests)}")
    print(f"Test falliti:  {failed}/{len(tests)}")

    if failed == 0:
        print("\nTUTTI I TEST SONO STATI SUPERATI!")
    else:
        print("\nALCUNI TEST NON SONO STATI SUPERATI.")

    print("=" * 65)


if __name__ == "__main__":
    main()
