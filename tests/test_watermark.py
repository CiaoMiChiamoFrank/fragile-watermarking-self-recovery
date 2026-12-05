
import sys
import json
import math
import warnings

from pathlib import Path

import numpy as np
from PIL import Image

# Aggiunge la directory principale del progetto al percorso di ricerca
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.constants import BLOCK_COUNT, IMAGE_EXTENSIONS
from src.keys import generate_key_pair, derive_subkeys
from src.nonce import generate_nonce, load_nonce
from src.preprocessing import load_grayscale_image, clear_three_lsb
from src.blocks import split_into_blocks, join_blocks
from src.mapping import permute_block_indices
from src.recovery import generate_recovery_for_blocks
from src.encryption import encrypt_recovery, decrypt_recovery
from src.authentication import generate_tags, verify_tags
from src.embedding import embed_payload, extract_payload
from src.watermark import embed_watermark, save_watermarked_image


#------------------------------ Dati di test -------------------------------------------------------

# Directory contenente le immagini originali
ORIGINAL_DIR = ROOT_DIR / "data" / "original"

# Directory per i file generati dai test
OUTPUT_DIR = ROOT_DIR / "data" / "output" / "test_watermark"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Immagine reale utilizzata per i test
SOURCE_IMAGE = ORIGINAL_DIR / "lenaGray512.jpeg"

# Frazione attesa di blocchi segnalati con un nonce errato (15/16)
FLAGGED_RANGE = (0.925, 0.95)

# MSE (Mean Squared Error, errore quadratico medio): media su tutti i pixel di (H - W)^2.
#   Misura quanto l'immagine marcata W si discosta dall'originale H: 0 = identiche, più è alto più sono diverse.
#   Il quadrato rende positive tutte le differenze e pesa di più gli errori grandi.
# PSNR (Peak Signal-to-Noise Ratio, rapporto segnale/rumore di picco): PSNR = 10 * log10(255^2 / MSE), in dB.
#   Confronta l'errore con il valore massimo di un pixel a 8 bit (255): più è alto, meno si vede la differenza.
#   Indicativamente: oltre 35-40 dB la differenza è impercettibile a occhio; infinito se le immagini sono identiche.
#
# Valori teorici per questo schema (sezione 3.7): i 3 LSB di H e quelli del payload sono valori casuali in 0...7,
# quindi la differenza per pixel ha MSE = 2 * (8^2 - 1) / 12 = 10,5 e PSNR = 10 * log10(255^2 / 10,5) = 37,9 dB.
THEORETICAL_MSE = 10.5
THEORETICAL_PSNR = 10 * math.log10(255 ** 2 / THEORETICAL_MSE)   # circa 37,9 dB
PSNR_TOLERANCE_DB = 1.0


# Prepara H, chiavi, nonce e l'immagine marcata W
def prepare_test_data():

    original = load_grayscale_image(SOURCE_IMAGE)

    k_m, k_a = generate_key_pair()
    nonce = generate_nonce()

    watermarked = embed_watermark(original, k_m, k_a, nonce)

    return original, watermarked, k_m, k_a, nonce


# Errore quadratico medio e PSNR (dB) tra due immagini a 8 bit
def mse_and_psnr(original: np.ndarray, marked: np.ndarray) -> tuple[float, float]:
    mse = float(np.mean((original.astype(np.float64) - marked.astype(np.float64)) ** 2))
    return mse, 10 * math.log10(255 ** 2 / mse)


#------------------------------ Test pipeline di embedding ----------------------------------------

def test_pipeline():

    # embed_watermark coincide con la sequenza delle fasi 1...8 eseguite una per una.

    print("\n[TEST] Pipeline di embedding ")

    original, watermarked, k_m, k_a, nonce = prepare_test_data()

    assert watermarked.shape == (512, 512)
    assert watermarked.dtype == np.uint8
    print(f"  W: forma {watermarked.shape}, dtype {watermarked.dtype}")

    # Fasi eseguite una per una
    k_enc, k_mac = derive_subkeys(k_a)
    blocks = split_into_blocks(clear_three_lsb(original))
    recovery = generate_recovery_for_blocks(blocks)
    permutation = permute_block_indices(BLOCK_COUNT, k_m, nonce)
    encrypted = encrypt_recovery(recovery, permutation, k_enc, nonce)
    tags = generate_tags(blocks, encrypted, k_mac, nonce)
    expected = join_blocks(embed_payload(blocks, encrypted, tags))

    assert np.array_equal(watermarked, expected)
    print("  Identica alla sequenza delle fasi 1...8: OK")

    # Partendo da Z si ottiene lo stesso W
    assert np.array_equal(embed_watermark(clear_three_lsb(original), k_m, k_a, nonce), watermarked)
    print("  Stesso W partendo da H o da Z: OK")

    # Solo i 3 LSB sono cambiati
    assert np.array_equal(watermarked >> 3, original >> 3)
    print("  W >> 3 == H >> 3: OK")

    # Con un altro nonce W cambia
    other = embed_watermark(original, k_m, k_a, generate_nonce())
    assert not np.array_equal(other, watermarked)
    print(f"  Nonce diverso: {np.mean(other != watermarked):.2%} dei pixel diversi")


#------------------------------ Test nessun falso allarme -----------------------------------------

def test_no_false_alarm():

    print("\n[TEST] Nessun falso allarme su W intatta")

    original, watermarked, k_m, k_a, nonce = prepare_test_data()
    k_enc, k_mac = derive_subkeys(k_a)

    # Estrazione di C' e T' dai 3 LSB (stessa regola della Fase 7) e verifica dei tag (Fase 6)
    received = split_into_blocks(watermarked)
    extracted_encrypted, extracted_tags = extract_payload(received)

    match = verify_tags(received, extracted_encrypted, extracted_tags, k_mac, nonce)
    assert match.all()
    print(f"  Blocchi verificati: {int(match.sum())}/{BLOCK_COUNT}")

    # Il recovery estratto e decifrato è quello di ogni sorgente i, letto nell'ospite pi[i]
    permutation = permute_block_indices(BLOCK_COUNT, k_m, nonce)
    recovery = generate_recovery_for_blocks(split_into_blocks(clear_three_lsb(original)))
    decrypted = decrypt_recovery(extracted_encrypted, k_enc, nonce)
    assert np.array_equal(decrypted[permutation], recovery)
    print("  Recovery decifrato da W identico a quello calcolato su Z: OK")

    # Fail-safe: con un nonce errato quasi tutti i blocchi vengono segnalati
    match = verify_tags(received, extracted_encrypted, extracted_tags, k_mac, generate_nonce())
    flagged = 1 - match.mean()
    low, high = FLAGGED_RANGE
    assert low < flagged < high
    print(f"  Nonce errato: {flagged:.2%} dei blocchi segnalati (atteso 93,75%)")


#------------------------------ Test ricomposizione -----------------------------------------------

def test_recomposition():

    print("\n[TEST] Ricomposizione dei blocchi")

    _, watermarked, _, _, _ = prepare_test_data()

    blocks = split_into_blocks(watermarked)

    assert np.array_equal(join_blocks(blocks), watermarked)
    print("  Suddivisione seguita da ricomposizione: immagine identica: OK")

    # Il blocco b = r * 256 + c occupa la regione [2r : 2r+2, 2c : 2c+2]
    for index in range(BLOCK_COUNT):
        r, c = divmod(index, 256)
        assert np.array_equal(watermarked[2 * r:2 * r + 2, 2 * c:2 * c + 2], blocks[index])

    print(f"  Blocco b nella regione [2r : 2r+2, 2c : 2c+2] per tutti i {BLOCK_COUNT} blocchi: OK")

    # Esempi: b = 257 -> (r, c) = (1, 1) -> pixel (2, 2), (2, 3), (3, 2), (3, 3)
    assert np.array_equal(
        blocks[257].reshape(-1),
        [watermarked[2, 2], watermarked[2, 3], watermarked[3, 2], watermarked[3, 3]]
    )
    print("  b = 257 -> pixel (2,2), (2,3), (3,2), (3,3) in ordine raster: OK")


#------------------------------ Test salvataggio --------------------------------------------------

def test_save_and_reload():

    print("\n[TEST] Salvataggio e rilettura di W e N")

    _, watermarked, _, k_a, nonce = prepare_test_data()
    _, k_mac = derive_subkeys(k_a)

    # Formati senza perdita: W riletto identica bit per bit
    for extension, image_format in [(".png", "PNG"), (".bmp", "BMP"), (".webp", "WEBP")]:

        image_path = OUTPUT_DIR / f"{SOURCE_IMAGE.stem}_watermarked{extension}"

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            saved_path = save_watermarked_image(watermarked, nonce, image_path)

        assert saved_path == image_path
        assert not caught, "Avviso inatteso per un formato senza perdita."

        with Image.open(image_path) as image:
            assert image.format == image_format

        reloaded = load_grayscale_image(image_path)
        assert reloaded.dtype == np.uint8
        assert np.array_equal(reloaded, watermarked)
        assert load_nonce(image_path) == nonce

        print(f"  {extension}: formato {image_format}, W riletta identica bit per bit, N riletto identico: OK")

    # PNG: scala di grigi a 8 bit
    with Image.open(OUTPUT_DIR / f"{SOURCE_IMAGE.stem}_watermarked.png") as image:
        assert image.mode == "L"
    print("  PNG in modalità L (scala di grigi, 8 bit): OK")

    # N nel file JSON affiancato, in esadecimale
    metadata_path = OUTPUT_DIR / f"{SOURCE_IMAGE.stem}_watermarked.json"
    with open(metadata_path, "r", encoding="utf-8") as file:
        metadata = json.load(file)
    assert metadata == {"nonce": nonce.hex()}
    print(f"  {metadata_path.name}: {{\"nonce\": \"{nonce.hex()}\"}}: OK")

    # JPEG: accettato, ma con un avviso, e il watermark non sopravvive
    image_path = OUTPUT_DIR / f"{SOURCE_IMAGE.stem}_watermarked.jpg"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        save_watermarked_image(watermarked, nonce, image_path)

    assert len(caught) == 1
    assert load_nonce(image_path) == nonce

    reloaded = load_grayscale_image(image_path)
    assert not np.array_equal(reloaded, watermarked)

    received = split_into_blocks(reloaded)
    extracted_encrypted, extracted_tags = extract_payload(received)
    flagged = 1 - verify_tags(received, extracted_encrypted, extracted_tags, k_mac, nonce).mean()

    print(f"  .jpg: salvato con avviso; pixel diversi da W: {np.mean(reloaded != watermarked):.2%}, "
          f"blocchi segnalati in verifica: {flagged:.2%}")


#------------------------------ Test distorsione --------------------------------------------------

def test_psnr():

    print("\n[TEST] Distorsione PSNR(H, W) sulle immagini di test")
    print(f"  Valore teorico: MSE = {THEORETICAL_MSE}, PSNR = {THEORETICAL_PSNR:.2f} dB")

    image_paths = sorted(
        path for path in ORIGINAL_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    assert image_paths, "Nessuna immagine trovata in data/original/"

    deviations = []

    for image_path in image_paths:

        original = load_grayscale_image(image_path)
        k_m, k_a = generate_key_pair()
        nonce = generate_nonce()

        watermarked = embed_watermark(original, k_m, k_a, nonce)

        # Salvataggio dell'immagine marcata e del nonce
        save_watermarked_image(watermarked, nonce, OUTPUT_DIR / f"{image_path.stem}_watermarked.png")

        mse, psnr = mse_and_psnr(original, watermarked)
        deviation = psnr - THEORETICAL_PSNR

        outside = abs(deviation) > PSNR_TOLERANCE_DB
        if outside:
            deviations.append(image_path.name)

        print(f"  {image_path.name:<20} MSE = {mse:6.3f}   PSNR = {psnr:6.3f} dB   "
              f"scostamento = {deviation:+.3f} dB{'   <-- OLTRE 1 dB' if outside else ''}")

    assert not deviations, f"Scostamento dal valore teorico oltre {PSNR_TOLERANCE_DB} dB: {', '.join(deviations)}"
    print(f"  Tutti gli scostamenti entro {PSNR_TOLERANCE_DB} dB: OK")


#------------------------------ Test input non validi ---------------------------------------------------

def test_invalid_inputs():

    print("\n[TEST] Input non validi")

    original, watermarked, k_m, k_a, nonce = prepare_test_data()

    def assert_raises(error_type, function, *args):
        try:
            function(*args)
        except error_type:
            return
        raise AssertionError(f"{function.__name__} non ha sollevato {error_type.__name__}.")

    # Immagine con forma o tipo errati
    assert_raises(ValueError, embed_watermark, original[:256], k_m, k_a, nonce)
    assert_raises(TypeError, embed_watermark, original.astype(np.int16), k_m, k_a, nonce)
    assert_raises(TypeError, embed_watermark, original.tolist(), k_m, k_a, nonce)
    assert_raises(ValueError, save_watermarked_image, watermarked[:, :256], nonce, OUTPUT_DIR / "x.png")
    assert_raises(TypeError, save_watermarked_image, watermarked.astype(np.float64), nonce, OUTPUT_DIR / "x.png")
    print("  Rifiuto immagine con forma o tipo errati: OK")

    # Nonce non valido
    assert_raises(ValueError, embed_watermark, original, k_m, k_a, b"corto")
    assert_raises(ValueError, embed_watermark, original, k_m, k_a, nonce.hex())
    assert_raises(ValueError, save_watermarked_image, watermarked, b"corto", OUTPUT_DIR / "x.png")
    print("  Rifiuto nonce non valido: OK")

    # Chiavi troppo corte
    assert_raises(ValueError, embed_watermark, original, b"1234", k_a, nonce)
    assert_raises(ValueError, embed_watermark, original, k_m, b"1234", nonce)
    print("  Rifiuto K_M e K_A troppo corte: OK")

    # Percorso di uscita non valido
    assert_raises(ValueError, save_watermarked_image, watermarked, nonce, OUTPUT_DIR / "x.gif")
    assert_raises(ValueError, save_watermarked_image, watermarked, nonce, OUTPUT_DIR / "x")
    assert_raises(TypeError, save_watermarked_image, watermarked, nonce, 123)
    assert_raises(FileNotFoundError, save_watermarked_image, watermarked, nonce, OUTPUT_DIR / "inesistente" / "x.png")
    print("  Rifiuto percorso con estensione non supportata, tipo errato o cartella inesistente: OK")

    # Con input non validi non viene scritto alcun file
    assert not (OUTPUT_DIR / "x.png").exists()
    assert not (OUTPUT_DIR / "x.json").exists()
    print("  Nessun file scritto con input non validi: OK")


#--------------------------------------- MAIN -------------------------------------------------------

def main():

    print("=" * 65)
    print("             TEST MODULO WATERMARK.PY")
    print("=" * 65)

    tests = [
        ("Pipeline di embedding", test_pipeline),
        ("Nessun falso allarme", test_no_false_alarm),
        ("Ricomposizione", test_recomposition),
        ("Salvataggio e rilettura", test_save_and_reload),
        ("Distorsione PSNR", test_psnr),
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
