
import sys
from pathlib import Path

# Aggiunge la directory principale del progetto al percorso di ricerca
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.keys import (
    generate_secret_key,
    derive_subkeys,
    generate_key_pair
)


#------------------------------ Test generazione chiave singola -----------------------------------

def test_generate_secret_key():

    print("\n[TEST] Generazione chiave segreta")

    # Generazione con lunghezza predefinita
    key = generate_secret_key()

    assert isinstance(key, bytes), "La chiave non è di tipo bytes."
    assert len(key) == 32, "La chiave predefinita non è di 32 byte."

    print("  Chiave generata correttamente.")
    print(f"  Lunghezza: {len(key)} byte ({len(key) * 8} bit)")

    # Generazione con lunghezza personalizzata
    key_custom = generate_secret_key(16)

    assert isinstance(key_custom, bytes)
    assert len(key_custom) == 16, "La chiave personalizzata non è di 16 byte."

    print("  Generazione con lunghezza personalizzata: OK")

    # Verifica rifiuto di una chiave troppo corta
    try:
        generate_secret_key(8)
        raise AssertionError("È stata accettata una chiave inferiore a 16 byte.")

    except ValueError:
        print("  Rifiuto chiave inferiore a 16 byte: OK")


#------------------------------ Test derivazione sottochiavi ---------------------------------------

def test_derive_subkeys():

    print("\n[TEST] Derivazione K_enc e K_mac")

    # Generazione di una K_A
    k_a = generate_secret_key()

    # Derivazione delle due sottochiavi
    k_enc, k_mac = derive_subkeys(k_a)

    assert isinstance(k_enc, bytes)
    assert isinstance(k_mac, bytes)

    assert len(k_enc) == 32, "K_enc non è di 32 byte."
    assert len(k_mac) == 32, "K_mac non è di 32 byte."

    assert k_enc != k_mac, "K_enc e K_mac non sono differenti."

    print("  K_enc generata correttamente.")
    print(f"  Lunghezza K_enc: {len(k_enc)} byte ({len(k_enc) * 8} bit)")

    print("  K_mac generata correttamente.")
    print(f"  Lunghezza K_mac: {len(k_mac)} byte ({len(k_mac) * 8} bit)")

    # Verifica determinismo della derivazione
    k_enc_2, k_mac_2 = derive_subkeys(k_a)

    assert k_enc == k_enc_2, "K_enc non è deterministica."
    assert k_mac == k_mac_2, "K_mac non è deterministica."

    print("  Derivazione ripetuta con la stessa K_A: OK")

    # Verifica rifiuto di una K_A troppo corta
    try:
        derive_subkeys(b"12345678")
        raise AssertionError("È stata accettata una K_A inferiore a 16 byte.")

    except ValueError:
        print("  Rifiuto K_A inferiore a 16 byte: OK")


#------------------------------ Test generazione coppia principale --------------------------------

def test_generate_key_pair():

    print("\n[TEST] Generazione coppia K_M e K_A")

    k_m, k_a = generate_key_pair()

    assert isinstance(k_m, bytes)
    assert isinstance(k_a, bytes)

    assert len(k_m) == 32, "K_M non è di 32 byte."
    assert len(k_a) == 32, "K_A non è di 32 byte."

    assert k_m != k_a, "K_M e K_A non sono differenti."

    print("  K_M generata correttamente.")
    print(f"  Lunghezza K_M: {len(k_m)} byte ({len(k_m) * 8} bit)")

    print("  K_A generata correttamente.")
    print(f"  Lunghezza K_A: {len(k_a)} byte ({len(k_a) * 8} bit)")


#--------------------------------------- MAIN -------------------------------------------------------

def main():

    print("=" * 65)
    print("             TEST MODULO KEYS.PY")
    print("=" * 65)

    tests = [
        ("Generazione chiave singola", test_generate_secret_key),
        ("Derivazione sottochiavi", test_derive_subkeys),
        ("Generazione coppia principale", test_generate_key_pair)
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
