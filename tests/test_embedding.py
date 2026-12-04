
import sys

from pathlib import Path

import numpy as np

# Aggiunge la directory principale del progetto al percorso di ricerca
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.constants import BLOCK_COUNT, PAYLOAD_BITS, TAG_BITS
from src.keys import generate_key_pair, derive_subkeys
from src.nonce import generate_nonce
from src.preprocessing import load_grayscale_image, clear_three_lsb
from src.blocks import split_into_blocks, join_blocks
from src.mapping import permute_block_indices
from src.recovery import generate_recovery_for_blocks
from src.encryption import encrypt_recovery
from src.authentication import encode_msb5, generate_tags
from src.embedding import (
    embed_payload_in_block,
    embed_payload,
    extract_payload_from_block,
    extract_payload
)


#------------------------------ Dati di test -------------------------------------------------------

# Immagine reale utilizzata per i test
SOURCE_IMAGE = ROOT_DIR / "data" / "original" / "lenaGray512.jpeg"

# Seme usato solo per rendere riproducibili i valori casuali di test
RANDOM_SEED = 2024


# Prepara H, i blocchi di H e di Z, il recovery cifrato C e i tag T per i test sull'immagine reale
def prepare_test_data():

    original = load_grayscale_image(SOURCE_IMAGE)                 # H
    blocks = split_into_blocks(clear_three_lsb(original))         # blocchi di Z = H & ~7
    original_blocks = split_into_blocks(original)                 # blocchi di H (3 LSB originali)

    recovery = generate_recovery_for_blocks(blocks)

    k_m, k_a = generate_key_pair()
    k_enc, k_mac = derive_subkeys(k_a)
    nonce = generate_nonce()

    permutation = permute_block_indices(BLOCK_COUNT, k_m, nonce)
    encrypted = encrypt_recovery(recovery, permutation, k_enc, nonce)
    tags = generate_tags(blocks, encrypted, k_mac, nonce)

    return original, original_blocks, blocks, encrypted, tags, k_mac, nonce


# Restituisce (C_b, T_b) in cui è attivo solo il bit di posizione p del payload (p0 = MSB di C_b)
def single_bit_payload(p: int) -> tuple[int, int]:
    payload = 1 << (PAYLOAD_BITS - 1 - p)
    return payload >> TAG_BITS, payload & ((1 << TAG_BITS) - 1)


#------------------------------ Test vettori noti -------------------------------------------------

def test_known_vectors():

    print("\n[TEST] Vettori noti")

    # Esempio: pixel 10101000 con bit di payload 101 -> 10101101 (168 -> 173).
    # p0 = 1, p1 = 0, p2 = 1 sono i primi 3 bit di C_b: C_b = 101 00000, T_b = 0000
    block = np.array([[168, 0], [0, 0]], dtype=np.uint8)
    marked = embed_payload_in_block(block, 0b10100000, 0b0000)
    assert int(marked[0, 0]) == 173
    assert np.array_equal(marked.reshape(-1)[1:], [0, 0, 0])
    print(f"  Esempio: 168 (10101000) + 101 -> {int(marked[0, 0])} ({int(marked[0, 0]):08b}): OK")

    # Stesso pixel con 3 LSB già occupati in H (175 = 10101111): il risultato non cambia
    block = np.array([[175, 0], [0, 0]], dtype=np.uint8)
    assert int(embed_payload_in_block(block, 0b10100000, 0b0000)[0, 0]) == 173
    print("  Stesso esempio partendo da 175 (LSB 111): 173: OK")

    # Esempio non palindromo calcolato a mano:
    #   C_b: recovery cifrato (8 bit).
    #   T_b: tag di autenticazione (4 bit). 
    #   P_b: payload (12 bit) = C_b || T_b.
    #   C_b = 11000110, T_b = 0011 -> P_b = 110 001 100 011 (p0...p11)
    #   ogni gruppo p(3k) p(3k+1) p(3k+2) va nei pesi 1, 2, 4 del pixel k, quindi i 3 LSB lo contengono al contrario:
    #   pixel a: 110 -> LSB 011 | 168 (10101000) -> 171 (10101011)
    #   pixel b: 001 -> LSB 100 |  77 (01001101) ->  76 (01001100)   Z = 72
    #   pixel c: 100 -> LSB 001 | 200 (11001000) -> 201 (11001001)
    #   pixel e: 011 -> LSB 110 |  31 (00011111) ->  30 (00011110)   Z = 24
    block = np.array([[168, 77], [200, 31]], dtype=np.uint8)
    expected = np.array([[171, 76], [201, 30]], dtype=np.uint8)

    marked = embed_payload_in_block(block, 0b11000110, 0b0011)
    assert np.array_equal(marked, expected)
    assert extract_payload_from_block(marked) == (0b11000110, 0b0011)
    print(f"  C_b = 11000110, T_b = 0011 su [168 77; 200 31] -> {marked.reshape(-1).tolist()}: OK")

    # Stesso esempio con la versione vettorizzata (blocco 0 di un'immagine di zeri)
    blocks = np.zeros((BLOCK_COUNT, 2, 2), dtype=np.uint8)
    blocks[0] = block
    encrypted = np.zeros(BLOCK_COUNT, dtype=np.uint8)
    tags = np.zeros(BLOCK_COUNT, dtype=np.uint8)
    encrypted[0], tags[0] = 0b11000110, 0b0011

    marked = embed_payload(blocks, encrypted, tags)
    assert np.array_equal(marked[0], expected)
    assert not marked[1:].any()
    print("  Stesso risultato con la versione per tutti i blocchi: OK")


#------------------------------ Test corrispondenza dei bit ---------------------------------------

def test_bit_mapping():

    # Per ogni p = 0...11: attivando solo il bit p del payload cambia solo il bit di peso 2^(p mod 3) del pixel p div 3.

    print("\n[TEST] Corrispondenza bit del payload -> pixel e piano LSB")

    rng = np.random.default_rng(RANDOM_SEED)

    # Blocchi con 5 MSB casuali e 3 LSB nulli (come Z)
    blocks = (rng.integers(0, 256, size=(BLOCK_COUNT, 2, 2), dtype=np.uint8) & np.uint8(0b11111000))

    for p in range(PAYLOAD_BITS):

        encrypted_byte, tag = single_bit_payload(p)

        expected = np.zeros(4, dtype=np.uint8)
        expected[p // 3] = 1 << (p % 3)

        # Singolo blocco: XOR tra blocco marcato e blocco di partenza
        diff = embed_payload_in_block(blocks[0], encrypted_byte, tag) ^ blocks[0]
        assert np.array_equal(diff.reshape(-1), expected), f"p{p}: {diff.reshape(-1).tolist()}"

        # Tutti i blocchi
        encrypted = np.full(BLOCK_COUNT, encrypted_byte, dtype=np.uint8)
        tags = np.full(BLOCK_COUNT, tag, dtype=np.uint8)
        diff = embed_payload(blocks, encrypted, tags) ^ blocks
        assert np.array_equal(diff.reshape(BLOCK_COUNT, 4), np.tile(expected, (BLOCK_COUNT, 1)))

        print(f"  p{p:<2} -> pixel {p // 3}, peso {1 << (p % 3)}: OK")


#------------------------------ Test coerenza singolo blocco/tutti i blocchi ----------------------

def test_single_vs_all():

    print("\n[TEST] Coerenza singolo blocco/tutti i blocchi")

    _, original_blocks, _, encrypted, tags, _, _ = prepare_test_data()

    marked = embed_payload(original_blocks, encrypted, tags)
    extracted_encrypted, extracted_tags = extract_payload(marked)

    for index in [0, 1, 2, 255, 256, 1000, 65535]:
        assert np.array_equal(
            embed_payload_in_block(original_blocks[index], encrypted[index], tags[index]),
            marked[index]
        )
        assert extract_payload_from_block(marked[index]) == (
            int(extracted_encrypted[index]), int(extracted_tags[index])
        ) #Con int le due tuple da confrontare hanno lo stesso tipo da entrambe le parti,

    print("  Embedding: OK")
    print("  Estrazione: OK")


#------------------------------ Test MSB invariati ------------------------------------------------

def test_msb_unchanged():

    print("\n[TEST] 5 MSB invariati, MSB5 e tag invariati")

    original, original_blocks, blocks, encrypted, tags, k_mac, nonce = prepare_test_data()

    watermarked = join_blocks(embed_payload(original_blocks, encrypted, tags))

    assert watermarked.shape == original.shape
    assert watermarked.dtype == np.uint8

    # W >> 3 == H >> 3 su tutti i pixel: cambiano solo i 3 LSB
    assert np.array_equal(watermarked >> 3, original >> 3)
    assert int((watermarked ^ original).max()) <= 0b111
    print("  W >> 3 == H >> 3 su tutti i 262.144 pixel: OK")

    # MSB5 e tag ricalcolati su W coincidono con quelli calcolati su Z
    received = split_into_blocks(watermarked)
    for index in [0, 1, 255, 256, 1000, 65535]:
        assert encode_msb5(received[index]) == encode_msb5(blocks[index])
    print("  MSB5(b) di W uguale a MSB5(b) di Z: OK")

    assert np.array_equal(generate_tags(received, encrypted, k_mac, nonce), tags)
    print("  Tag ricalcolati su W identici su tutti i 65.536 blocchi: OK")


#------------------------------ Test indipendenza dai 3 LSB precedenti ----------------------------

def test_previous_lsb_independence():

    # Ogni pixel è scritto come (pixel & ~7) | bit: il risultato non dipende dai 3 LSB di partenza.

    print("\n[TEST] Indipendenza dai 3 LSB di partenza")

    _, original_blocks, blocks, encrypted, tags, _, _ = prepare_test_data()
    rng = np.random.default_rng(RANDOM_SEED)

    """Si controlla che l'embedding dia lo stesso risultato sia partendo 
    dall'immagine originale H sia partendo da Z, cioè H con i 3 LSB azzerati."""
    from_z = embed_payload(blocks, encrypted, tags)
    from_h = embed_payload(original_blocks, encrypted, tags)
    assert np.array_equal(from_h, from_z)
    print("  Stesso W partendo da H o da Z: OK")

    random_lsb = rng.integers(0, 8, size=blocks.shape, dtype=np.uint8)
    assert np.array_equal(embed_payload(blocks | random_lsb, encrypted, tags), from_z)
    print("  Stesso W con 3 LSB casuali di partenza: OK")

    # Re-embedding sull'immagine già marcata: il risultato non cambia
    assert np.array_equal(embed_payload(from_z, encrypted, tags), from_z)
    print("  Embedding ripetuto su W: OK")


#------------------------------ Test andata e ritorno ---------------------------------------------

def test_round_trip():

    print("\n[TEST] Andata e ritorno embedding -> estrazione")

    """Controlla che ciò che si nasconde nell'immagine si 
    possa rileggere identico: si fa un'andata e un ritorno."""
    _, original_blocks, _, encrypted, tags, _, _ = prepare_test_data()
    # Nasconde C e T nei 3 LSB dei blocchi
    watermarked = join_blocks(embed_payload(original_blocks, encrypted, tags))
    # Rilegge dai 3 LSB i valori nascosti, C′ e T′.
    extracted_encrypted, extracted_tags = extract_payload(split_into_blocks(watermarked))

    # Controlla se i valori estratti sono uguali a quelli originali
    assert extracted_encrypted.dtype == np.uint8 and extracted_tags.dtype == np.uint8
    assert np.array_equal(extracted_encrypted, encrypted)
    assert np.array_equal(extracted_tags, tags)
    print(f"  C' == C e T' == T su {BLOCK_COUNT}/{BLOCK_COUNT} blocchi: OK")

    # Andata e ritorno anche su payload casuali che coprono tutti i 4.096 valori di 12 bit
    rng = np.random.default_rng(RANDOM_SEED)
    payload = np.arange(BLOCK_COUNT, dtype=np.uint16) % (1 << PAYLOAD_BITS)
    rng.shuffle(payload)
    random_encrypted = (payload >> TAG_BITS).astype(np.uint8)
    random_tags = (payload & 0b1111).astype(np.uint8)

    
    marked = embed_payload(original_blocks, random_encrypted, random_tags)
    extracted_encrypted, extracted_tags = extract_payload(marked)
    assert np.array_equal(extracted_encrypted, random_encrypted)
    assert np.array_equal(extracted_tags, random_tags)
    print("  Tutti i 4.096 payload di 12 bit: OK")


#------------------------------ Test input non validi ---------------------------------------------------

def test_invalid_inputs():

    print("\n[TEST] Input non validi")

    _, _, blocks, encrypted, tags, _, _ = prepare_test_data()

    def assert_raises(error_type, function, *args):
        try:
            function(*args)
        except error_type:
            return
        raise AssertionError(f"{function.__name__} non ha sollevato {error_type.__name__}.")

    # Blocco singolo con forma o tipo errati
    assert_raises(ValueError, embed_payload_in_block, np.zeros((3, 3), dtype=np.uint8), 0, 0)
    assert_raises(TypeError, embed_payload_in_block, blocks[0].astype(np.int16), 0, 0)
    assert_raises(TypeError, embed_payload_in_block, [[0, 0], [0, 0]], 0, 0)
    assert_raises(ValueError, extract_payload_from_block, np.zeros((2, 3), dtype=np.uint8))
    assert_raises(TypeError, extract_payload_from_block, blocks[0].astype(np.float64))
    print("  Rifiuto blocco singolo con forma o tipo errati: OK")

    # Blocchi con forma o tipo errati
    assert_raises(ValueError, embed_payload, blocks[:10], encrypted, tags)
    assert_raises(TypeError, embed_payload, blocks.astype(np.int16), encrypted, tags)
    assert_raises(ValueError, extract_payload, blocks.reshape(-1, 4))
    assert_raises(TypeError, extract_payload, blocks.astype(np.uint16))
    print("  Rifiuto blocchi con forma o tipo errati: OK")

    # C_b fuori dal byte
    assert_raises(ValueError, embed_payload_in_block, blocks[0], 256, 0)
    assert_raises(ValueError, embed_payload_in_block, blocks[0], -1, 0)
    assert_raises(TypeError, embed_payload, blocks, encrypted.astype(np.int16) + 256, tags)
    assert_raises(ValueError, embed_payload, blocks, encrypted[:10], tags)
    print("  Rifiuto C fuori dal byte o con forma errata: OK")

    # T_b fuori da 0...15
    assert_raises(ValueError, embed_payload_in_block, blocks[0], 0, 16)
    assert_raises(ValueError, embed_payload_in_block, blocks[0], 0, -1)
    assert_raises(ValueError, embed_payload, blocks, encrypted, tags | np.uint8(0b10000))
    assert_raises(TypeError, embed_payload, blocks, encrypted, tags.astype(np.int16))
    assert_raises(ValueError, embed_payload, blocks, encrypted, tags[:10])
    print("  Rifiuto T fuori da 0...15 o con forma errata: OK")


#--------------------------------------- MAIN -------------------------------------------------------

def main():

    print("=" * 65)
    print("             TEST MODULO EMBEDDING.PY")
    print("=" * 65)

    tests = [
        ("Vettori noti", test_known_vectors),
        ("Corrispondenza dei bit", test_bit_mapping),
        ("Coerenza singolo blocco/tutti i blocchi", test_single_vs_all),
        ("MSB invariati", test_msb_unchanged),
        ("Indipendenza dai 3 LSB di partenza", test_previous_lsb_independence),
        ("Andata e ritorno", test_round_trip),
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
