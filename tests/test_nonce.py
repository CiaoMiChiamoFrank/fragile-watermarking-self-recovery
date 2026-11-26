
import sys
import json
import shutil

from pathlib import Path

# Aggiunge la directory principale del progetto al percorso di ricerca
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.nonce import (
    generate_nonce,
    validate_nonce,
    save_nonce,
    load_nonce
)


#------------------------------ Directory di test -------------------------------------------------

# Directory contenente le immagini originali
ORIGINAL_DIR = ROOT_DIR / "data" / "original"

# Directory permanente per i file generati dai test
OUTPUT_DIR = ROOT_DIR / "data" / "output" / "test_nonce"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Immagine reale utilizzata per i test
SOURCE_IMAGE = ORIGINAL_DIR / "lenaGray512.jpeg"


#------------------------------ Funzione di supporto -----------------------------------------------

def prepare_test_image() -> Path:
    """
    Copia l'immagine originale nella directory di output
    mantenendo il nome originale.
    """

    if not SOURCE_IMAGE.exists():
        raise FileNotFoundError(
            f"Immagine originale non trovata: {SOURCE_IMAGE}"
        )

    destination = OUTPUT_DIR / SOURCE_IMAGE.name

    shutil.copy2(SOURCE_IMAGE, destination)

    return destination


#------------------------------ Test generazione nonce ---------------------------------------------

def test_generate_nonce():

    print("\n[TEST] Generazione nonce")

    # Generazione del nonce
    nonce = generate_nonce()

    # Verifica tipo e lunghezza
    assert isinstance(nonce, bytes), "Il nonce non è di tipo bytes."
    assert len(nonce) == 16, "Il nonce non è di 16 byte."

    print("  Nonce generato correttamente.")
    print(f"  Lunghezza: {len(nonce)} byte ({len(nonce) * 8} bit)")

    # Verifica che due generazioni producano nonce differenti
    nonce_2 = generate_nonce()

    assert nonce != nonce_2, "Due nonce generati sono identici."

    print("  Generazione di nonce differenti: OK")


#------------------------------ Test validazione nonce ---------------------------------------------

def test_validate_nonce():

    print("\n[TEST] Validazione nonce")

    # Generazione di un nonce valido
    nonce = generate_nonce()

    # Verifica accettazione nonce valido
    validate_nonce(nonce)

    print("  Accettazione nonce valido: OK")

    # Verifica rifiuto nonce troppo corto
    try:
        validate_nonce(b"12345678")
        raise AssertionError("È stato accettato un nonce troppo corto.")

    except ValueError:
        print("  Rifiuto nonce inferiore a 16 byte: OK")

    # Verifica rifiuto nonce troppo lungo
    try:
        validate_nonce(b"12345678901234567")
        raise AssertionError("È stato accettato un nonce troppo lungo.")

    except ValueError:
        print("  Rifiuto nonce superiore a 16 byte: OK")

    # Verifica rifiuto tipo di dato errato
    try:
        validate_nonce("1234567890123456")
        raise AssertionError("È stato accettato un nonce di tipo string.")

    except ValueError:
        print("  Rifiuto nonce di tipo errato: OK")


#------------------------------ Test salvataggio nonce ---------------------------------------------

def test_save_nonce():

    print("\n[TEST] Salvataggio nonce")

    # Copia un'immagine reale mantenendo il nome originale
    image_path = prepare_test_image()

    print(f"  Immagine utilizzata: {image_path.name}")

    # Generazione del nonce
    nonce = generate_nonce()

    # Salvataggio del nonce nel JSON associato all'immagine
    metadata_path = save_nonce(nonce, image_path)

    # Verifica esistenza del file JSON
    assert metadata_path.exists(), "Il file JSON non è stato creato."

    # Verifica nome e percorso del file
    assert metadata_path.name == "lenaGray512.json"
    assert metadata_path.parent == image_path.parent

    print("  File JSON creato correttamente.")
    print(f"  Percorso: {metadata_path}")

    # Verifica contenuto del JSON
    with open(metadata_path, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    assert "nonce" in metadata, "Il nonce non è presente nel JSON."
    assert metadata["nonce"] == nonce.hex(), "Il nonce salvato non corrisponde."

    print("  Contenuto JSON verificato: OK")


#------------------------------ Test caricamento nonce ---------------------------------------------

def test_load_nonce():

    print("\n[TEST] Caricamento nonce")

    # Utilizza la stessa immagine reale
    image_path = prepare_test_image()

    print(f"  Immagine utilizzata: {image_path.name}")

    # Generazione del nonce
    original_nonce = generate_nonce()

    # Salvataggio del nonce
    save_nonce(original_nonce, image_path)

    # Caricamento del nonce dal file JSON
    loaded_nonce = load_nonce(image_path)

    # Verifica tipo e lunghezza
    assert isinstance(loaded_nonce, bytes)
    assert len(loaded_nonce) == 16

    # Verifica corrispondenza tra nonce originale e caricato
    assert loaded_nonce == original_nonce, (
        "Il nonce caricato non corrisponde a quello originale."
    )

    print("  Caricamento nonce: OK")
    print("  Corrispondenza nonce originale/caricato: OK")


#------------------------------ Test gestione errori caricamento ----------------------------------

def test_load_nonce_errors():

    print("\n[TEST] Gestione errori caricamento nonce")

    # Copia un'immagine reale per il test degli errori
    image_path = OUTPUT_DIR / "error_test.jpeg"

    shutil.copy2(SOURCE_IMAGE, image_path)

    metadata_path = image_path.with_suffix(".json")

    print(f"  Immagine utilizzata: {image_path.name}")

    # Caso 1: file JSON inesistente
    metadata_path.unlink(missing_ok=True)

    try:
        load_nonce(image_path)
        raise AssertionError("È stato accettato un file JSON inesistente.")

    except FileNotFoundError:
        print("  Rifiuto file JSON inesistente: OK")

    # Caso 2: nonce mancante nel JSON
    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump({}, file)

    try:
        load_nonce(image_path)
        raise AssertionError("È stato accettato un JSON senza nonce.")

    except ValueError:
        print("  Rifiuto JSON senza nonce: OK")

    # Caso 3: nonce con formato esadecimale non valido
    metadata = {
        "nonce": "ZZZZ"
    }

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file)

    try:
        load_nonce(image_path)
        raise AssertionError("È stato accettato un nonce non valido.")

    except ValueError:
        print("  Rifiuto nonce esadecimale non valido: OK")

    # Caso 4: nonce esadecimale valido ma di lunghezza errata
    metadata = {
        "nonce": "12345678"
    }

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file)

    try:
        load_nonce(image_path)
        raise AssertionError("È stato accettato un nonce di lunghezza errata.")

    except ValueError:
        print("  Rifiuto nonce di lunghezza errata: OK")


#--------------------------------------- MAIN -------------------------------------------------------

def main():

    print("=" * 65)
    print("             TEST MODULO NONCE.PY")
    print("=" * 65)

    tests = [
        ("Generazione nonce", test_generate_nonce),
        ("Validazione nonce", test_validate_nonce),
        ("Salvataggio nonce", test_save_nonce),
        ("Caricamento nonce", test_load_nonce),
        ("Gestione errori caricamento", test_load_nonce_errors)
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

    # Riepilogo finale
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
