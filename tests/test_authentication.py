
import sys
import hmac
import hashlib

from pathlib import Path

import numpy as np

# Aggiunge la directory principale del progetto al percorso di ricerca
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.constants import BLOCK_COUNT, TAG_BITS
from src.keys import generate_key_pair, derive_subkeys
from src.nonce import generate_nonce
from src.preprocessing import load_grayscale_image, clear_three_lsb
from src.blocks import split_into_blocks, join_blocks, permute_block_indices
from src.recovery import generate_recovery_for_blocks
from src.encryption import encrypt_recovery
from src.authentication import (
    encode_msb5,
    generate_tag,
    generate_tags,
    verify_tags
)


#------------------------------ Dati di test -------------------------------------------------------

# Immagine reale utilizzata per i test
SOURCE_IMAGE = ROOT_DIR / "data" / "original" / "lenaGray512.jpeg"

# Seme usato solo per rendere riproducibili la permutazione e le modifiche casuali di test
PERMUTATION_SEED = 12345
MODIFICATION_SEED = 2024

# Frazione attesa di tag diversi dopo una modifica (15/16) e di coincidenze casuali (1/16).
# Su 65.536 blocchi la deviazione standard è circa 0,001: gli intervalli sono molto larghi.
CHANGED_RANGE = (0.925, 0.95)
COLLISION_RANGE = (0.05, 0.075)


# Prepara blocchi, recovery cifrato e chiavi per i test sull'immagine reale
def prepare_test_data():

    image = clear_three_lsb(load_grayscale_image(SOURCE_IMAGE))
    blocks = split_into_blocks(image)
    recovery = generate_recovery_for_blocks(blocks)

    permutation = permute_block_indices(
        BLOCK_COUNT, np.random.default_rng(PERMUTATION_SEED)
    )

    _, k_a = generate_key_pair() # Assegnare gli elementi di una tupla a più variabili in una volta sola: _ è un normale nome di variabile. Per convenzione significa "questo valore non mi serve"
    k_enc, k_mac = derive_subkeys(k_a)
    nonce = generate_nonce()

    encrypted = encrypt_recovery(recovery, permutation, k_enc, nonce)

    return blocks, encrypted, k_enc, k_mac, nonce


#------------------------------ Funzioni di embedding/estrazione per i test ---------------------------------
# Queste due funzioni servono solo a chiudere il round-trip con il vero tag:
# il payload è C_b || T_b (12 bit, C_b prima, MSB per primo);
# il bit di posizione p va nel bit di peso 2^(p mod 3) del pixel p div 3.
# Da sostituire in seguito con le funzioni reali implementate.

# Costruisce C_b || T_b: sposta C_b (8 bit) a sinistra di 4 posizioni e mette T_b (4 bit) nei bit liberi.
# uint16 perché 12 bit non entrano in un uint8.
def build_payload_for_test(encrypted: np.ndarray, tags: np.ndarray) -> np.ndarray:
    return (encrypted.astype(np.uint16) << TAG_BITS) | tags.astype(np.uint16)

def embed_payload_for_test(blocks: np.ndarray, payload: np.ndarray) -> np.ndarray:

    embedded = (blocks.reshape(-1, 4) & np.uint8(0b11111000)).copy()

    for p in range(12):
        bit = (payload >> (11 - p)) & 1
        embedded[:, p // 3] |= (bit << (p % 3)).astype(np.uint8)

    return embedded.reshape(-1, 2, 2)

def extract_payload_for_test(blocks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:

    pixels = blocks.reshape(-1, 4)
    payload = np.zeros(len(pixels), dtype=np.uint16)

    for p in range(12):
        bit = (pixels[:, p // 3] >> (p % 3)) & 1
        payload |= bit.astype(np.uint16) << (11 - p)

    # C'_b = primi 8 bit del payload, T'_b = ultimi 4 bit
    encrypted = (payload >> TAG_BITS).astype(np.uint8)
    tags = (payload & ((1 << TAG_BITS) - 1)).astype(np.uint8)
    return encrypted, tags


# Frazione di blocchi in cui due array di tag differiscono
def changed_fraction(tags_a: np.ndarray, tags_b: np.ndarray) -> float:
    return float(np.mean(tags_a != tags_b))


#------------------------------ Test formula e determinismo -------------------------------------------

def test_formula_and_determinism():

    # Verifica che il tag segua la formula del documento, sia deterministico e sempre di 4 bit.

    print("\n[TEST] Formula, determinismo e intervallo del tag")

    # Vettore noto per MSB5: 173 -> 10101, 255 -> 11111, 0 -> 00000, 8 -> 00001, poi 0000
    block = np.array([[173, 255], [0, 8]], dtype=np.uint8)
    assert encode_msb5(block) == bytes([0xAF, 0xC0, 0x10])
    print("  MSB5 di [173, 255; 0, 8] = AF C0 10: OK")

    blocks, encrypted, _, k_mac, nonce = prepare_test_data()

    # Confronto con il calcolo diretto della formula trunc4(HMAC(K_mac, T || N || b || MSB5(b) || C_b))
    for index in [0, 1, 255, 256, 65535]:  # blocchi campione: primo, secondo, bordi tra byte dell'indice, ultimo
        # 5 MSB di ciascuno dei 4 pixel del blocco (ordine raster): pixel >> 3 scarta i 3 LSB
        msb = [int(pixel) >> 3 for pixel in blocks[index].reshape(-1)]
        # MSB5 costruito a mano: ogni valore occupa 5 bit (posizioni 19, 14, 9, 4),
        # i 4 bit finali restano a zero -> 24 bit = 3 byte big-endian
        msb5 = ((msb[0] << 19) | (msb[1] << 14) | (msb[2] << 9) | (msb[3] << 4)).to_bytes(3, "big")
        # Tag atteso calcolato direttamente dalla formula:
        # HMAC-SHA256(K_mac, "T" || N || b (2 byte) || MSB5(b) || C_b (1 byte))
        expected = hmac.new(
            k_mac,
            b"T" + nonce + index.to_bytes(2, "big") + msb5 + bytes([int(encrypted[index])]),
            hashlib.sha256
        ).digest()[0] >> 4  # trunc4: i 4 bit più significativi del primo byte del digest
        # generate_tag deve dare esattamente lo stesso valore della formula
        assert generate_tag(k_mac, nonce, index, blocks[index], encrypted[index]) == expected

    print("  Corrispondenza con trunc4(HMAC(K_mac, T || N || b || MSB5(b) || C_b)): OK")

    tags = generate_tags(blocks, encrypted, k_mac, nonce)

    assert tags.shape == (BLOCK_COUNT,)
    assert tags.dtype == np.uint8

    # Controlla che le due funzioni che calcolano il tag diano lo stesso risultato:
    for index in [0, 1, 2, 100, 1000, 65535]:
        assert int(tags[index]) == generate_tag(k_mac, nonce, index, blocks[index], encrypted[index])
    print("  Coerenza singolo blocco/tutti i blocchi: OK")

    # Determinismo
    assert np.array_equal(tags, generate_tags(blocks, encrypted, k_mac, nonce))
    print("  Determinismo con stessi input: OK")

    # Il tag è sempre un valore a 4 bit e assume tutti i 16 valori
    assert int(tags.max()) <= 15
    assert len(np.unique(tags)) == 16
    print(f"  Tag in 0...15, valori distinti: {len(np.unique(tags))}/16")


#------------------------------ Test sensibilità di ogni campo ----------------------------------------

def test_field_sensitivity():

    # Cambiare N, b, un bit MSB o un bit di C_b cambia il tag in circa 15/16 dei blocchi.

    print("\n[TEST] Sensibilità del tag a ogni campo autenticato")

    blocks, encrypted, _, k_mac, nonce = prepare_test_data()
    rng = np.random.default_rng(MODIFICATION_SEED)

    tags = generate_tags(blocks, encrypted, k_mac, nonce)
    low, high = CHANGED_RANGE

    # Nonce diverso
    fraction = changed_fraction(tags, generate_tags(blocks, encrypted, k_mac, generate_nonce()))
    assert low < fraction < high
    print(f"  N diverso: {fraction:.2%} dei tag cambiati (atteso 93,75%)")

    # Indice del blocco diverso: stesso contenuto, tag calcolato per la posizione b+1
    shifted = np.array([
        generate_tag(k_mac, nonce, (index + 1) % BLOCK_COUNT, blocks[index], encrypted[index])
        for index in range(BLOCK_COUNT)
    ], dtype=np.uint8)
    fraction = changed_fraction(tags, shifted)
    assert low < fraction < high
    print(f"  b diverso: {fraction:.2%} dei tag cambiati")

    # Un singolo bit MSB (peso 2^3...2^7) di un pixel casuale in ogni blocco
    pixel = rng.integers(0, 4, size=BLOCK_COUNT)
    bit = rng.integers(3, 8, size=BLOCK_COUNT)
    modified = blocks.reshape(-1, 4).copy()
    modified[np.arange(BLOCK_COUNT), pixel] ^= (1 << bit).astype(np.uint8)
    modified = modified.reshape(-1, 2, 2)

    fraction = changed_fraction(tags, generate_tags(modified, encrypted, k_mac, nonce))
    assert low < fraction < high
    print(f"  Un bit MSB modificato: {fraction:.2%} dei tag cambiati")

    # Un singolo bit di C_b in ogni blocco
    flipped = encrypted ^ (1 << rng.integers(0, 8, size=BLOCK_COUNT)).astype(np.uint8)
    fraction = changed_fraction(tags, generate_tags(blocks, flipped, k_mac, nonce))
    assert low < fraction < high
    print(f"  Un bit di C_b modificato: {fraction:.2%} dei tag cambiati")


#------------------------------ Test indipendenza dai 3 LSB -------------------------------------------

def test_lsb_independence():

    # Modificare solo i 3 LSB non cambia MSB5(b) né il tag: nessuna dipendenza circolare.

    print("\n[TEST] Indipendenza dai 3 LSB")

    blocks, encrypted, _, k_mac, nonce = prepare_test_data()
    rng = np.random.default_rng(MODIFICATION_SEED)

    random_lsb = rng.integers(0, 8, size=blocks.shape, dtype=np.uint8)
    modified = (blocks & np.uint8(0b11111000)) | random_lsb

    assert not np.array_equal(modified, blocks)
    assert np.array_equal(modified >> 3, blocks >> 3)

    for index in [0, 1, 1000, 65535]:
        assert encode_msb5(modified[index]) == encode_msb5(blocks[index])
    print("  MSB5 invariato con 3 LSB casuali: OK")

    assert np.array_equal(
        generate_tags(modified, encrypted, k_mac, nonce),
        generate_tags(blocks, encrypted, k_mac, nonce)
    )
    print("  Tag identici su tutti i 65.536 blocchi: OK")


#------------------------------ Test separazione delle chiavi ----------------------------------------

def test_key_separation():

    print("\n[TEST] Separazione delle chiavi")

    blocks, encrypted, k_enc, k_mac, nonce = prepare_test_data()

    assert k_mac != k_enc
    print("  K_mac diversa da K_enc: OK")

    tags = generate_tags(blocks, encrypted, k_mac, nonce)
    low, high = COLLISION_RANGE

    # K_mac errata (derivata da un'altra K_A)
    _, wrong_k_mac = derive_subkeys(generate_key_pair()[1])
    collisions = 1 - changed_fraction(tags, generate_tags(blocks, encrypted, wrong_k_mac, nonce))
    assert low < collisions < high
    print(f"  K_mac errata: tag coincidenti {collisions:.2%} (atteso 6,25%)")

    # K_enc al posto di K_mac (stessa K_A, sottochiave sbagliata)
    collisions = 1 - changed_fraction(tags, generate_tags(blocks, encrypted, k_enc, nonce))
    assert low < collisions < high
    print(f"  K_enc al posto di K_mac: tag coincidenti {collisions:.2%}")


#------------------------------ Test nessun falso allarme ---------------------------------------------

def test_no_false_alarm():

    print("\n[TEST] Nessun falso allarme su immagine marcata non modificata")

    blocks, encrypted, _, k_mac, nonce = prepare_test_data()

    tags = generate_tags(blocks, encrypted, k_mac, nonce)

    # Embedding di C_b || T_b nei 3 LSB e ricomposizione dell'immagine marcata
    payload = build_payload_for_test(encrypted, tags)
    watermarked = join_blocks(embed_payload_for_test(blocks, payload))

    # Verifica sull'immagine ricevuta (intatta): MSB5'(b) dai pixel marcati, C' e T' dai 3 LSB
    received = split_into_blocks(watermarked)
    extracted_encrypted, extracted_tags = extract_payload_for_test(received)

    assert np.array_equal(extracted_encrypted, encrypted)
    assert np.array_equal(extracted_tags, tags)

    # Il tag ricalcolato sull'immagine marcata coincide con quello generato
    assert np.array_equal(generate_tags(received, extracted_encrypted, k_mac, nonce), tags)

    match = verify_tags(received, extracted_encrypted, extracted_tags, k_mac, nonce)
    assert match.dtype == bool
    assert match.all()
    print(f"  Blocchi verificati: {int(match.sum())}/{BLOCK_COUNT}")

    # Fail-safe: con un nonce errato quasi tutti i blocchi vengono segnalati
    match = verify_tags(received, extracted_encrypted, extracted_tags, k_mac, generate_nonce())
    low, high = COLLISION_RANGE
    assert low < match.mean() < high
    print(f"  Nonce errato: {1 - match.mean():.2%} dei blocchi segnalati")


#------------------------------ Test payload e capacità -----------------------------------------------

def test_payload_and_capacity():

    print("\n[TEST] Payload C_b || T_b e capacità del watermark")

    # encrypted[b] = C_b: recovery cifrato (8 bit) ospitato nel blocco b.
    #   È il recovery di un ALTRO blocco (la sorgente π⁻¹(b)), messo in XOR con il keystream di K_enc:
    #   serve a RIPRISTINARE quel blocco se viene danneggiato.
    blocks, encrypted, _, k_mac, nonce = prepare_test_data()

    # tags[b] = T_b: tag di autenticazione (4 bit) = trunc4(HMAC(K_mac, "T" || N || b || MSB5(b) || C_b)).
    #   Serve a RILEVARE se il blocco b (pixel, posizione o C_b) è stato alterato.
    tags = generate_tags(blocks, encrypted, k_mac, nonce)

    # Payload = C_b || T_b ("||" = concatenazione): C_b nei bit alti, T_b nei 4 bit bassi.
    #   Esempio: C_b = 0101 1010, T_b = 1011 -> payload = 0101 1010 1011
    payload = build_payload_for_test(encrypted, tags)

    # 8 bit di C_b (itemsize = 1 byte) + 4 bit di T_b = 12 bit da nascondere in ogni blocco
    payload_bits = encrypted.itemsize * 8 + TAG_BITS
    capacity_bits = 4 * 3        # 4 pixel x 3 LSB

    assert payload_bits == 12
    assert payload_bits <= capacity_bits
    assert int(payload.max()) < (1 << capacity_bits)

    # Il payload contiene esattamente C_b e T_b
    assert np.array_equal((payload >> TAG_BITS).astype(np.uint8), encrypted)  # >> 4 toglie T_b e lascia C_b
    assert np.array_equal((payload & 0b1111).astype(np.uint8), tags)          # & 1111 tiene solo i 4 bit di T_b

    print(f"  Bit per blocco: 8 (recovery cifrato) + {TAG_BITS} (tag) = {payload_bits} (capacità {capacity_bits})")


#------------------------------ Test input non validi ---------------------------------------------------

def test_invalid_inputs():

    print("\n[TEST] Input non validi")

    blocks, encrypted, _, k_mac, nonce = prepare_test_data()
    tags = generate_tags(blocks, encrypted, k_mac, nonce)

    def assert_raises(error_type, function, *args):
        try:
            function(*args)
        except error_type:
            return
        raise AssertionError(f"{function.__name__} non ha sollevato {error_type.__name__}.")

    # Chiave troppo corta o di tipo errato
    assert_raises(ValueError, generate_tag, b"1234", nonce, 0, blocks[0], 0)
    assert_raises(ValueError, generate_tag, "chiave", nonce, 0, blocks[0], 0)
    print("  Rifiuto K_mac non valida: OK")

    # Nonce non valido
    assert_raises(ValueError, generate_tag, k_mac, b"corto", 0, blocks[0], 0)
    print("  Rifiuto nonce non valido: OK")

    # Indice del blocco fuori intervallo
    assert_raises(ValueError, generate_tag, k_mac, nonce, -1, blocks[0], 0)
    assert_raises(ValueError, generate_tag, k_mac, nonce, BLOCK_COUNT, blocks[0], 0)
    print("  Rifiuto indice del blocco fuori intervallo: OK")

    # C_b fuori dal byte
    assert_raises(ValueError, generate_tag, k_mac, nonce, 0, blocks[0], 256)
    assert_raises(ValueError, generate_tag, k_mac, nonce, 0, blocks[0], -1)
    print("  Rifiuto C_b fuori dal byte: OK")

    # Blocchi con forma o tipo errati
    assert_raises(ValueError, encode_msb5, np.zeros((3, 3), dtype=np.uint8))
    assert_raises(TypeError, encode_msb5, blocks[0].astype(np.int16))
    assert_raises(ValueError, generate_tags, blocks[:10], encrypted, k_mac, nonce)
    assert_raises(TypeError, generate_tags, blocks.astype(np.int16), encrypted, k_mac, nonce)
    print("  Rifiuto blocchi con forma o tipo errati: OK")

    # Recovery cifrato con forma o tipo errati
    assert_raises(ValueError, generate_tags, blocks, encrypted[:10], k_mac, nonce)
    assert_raises(TypeError, generate_tags, blocks, encrypted.astype(np.int16), k_mac, nonce)
    print("  Rifiuto recovery cifrato con forma o tipo errati: OK")

    # Tag non validi in verifica
    assert_raises(ValueError, verify_tags, blocks, encrypted, tags[:10], k_mac, nonce)
    assert_raises(ValueError, verify_tags, blocks, encrypted, tags | np.uint8(0b10000), k_mac, nonce)
    print("  Rifiuto tag con forma errata o fuori 0...15: OK")


#--------------------------------------- MAIN -------------------------------------------------------

def main():

    print("=" * 65)
    print("             TEST MODULO AUTHENTICATION.PY")
    print("=" * 65)

    tests = [
        ("Formula e determinismo", test_formula_and_determinism),
        ("Sensibilità di ogni campo", test_field_sensitivity),
        ("Indipendenza dai 3 LSB", test_lsb_independence),
        ("Separazione delle chiavi", test_key_separation),
        ("Nessun falso allarme", test_no_false_alarm),
        ("Payload e capacità", test_payload_and_capacity),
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
