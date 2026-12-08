import sys
from pathlib import Path
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.keys import generate_key_pair
from src.nonce import generate_nonce
from src.self_recovery import recover_watermarked_image
from src.watermark import embed_watermark


def test_intact_image_has_no_tampering():
    print("\n[TEST 1] Verifica immagine integra")

    image = np.random.default_rng(7).integers(
        0, 256, size=(512, 512), dtype=np.uint8
    )

    k_m, k_a = generate_key_pair()
    nonce = generate_nonce()

    marked = embed_watermark(image, k_m, k_a, nonce)

    result = recover_watermarked_image(marked, k_m, k_a, nonce)

    assert result["counts"]["detected_directly"] == 0
    assert result["counts"]["flagged_after_neighborhood"] == 0
    assert result["counts"]["primary_recovery"] == 0
    assert result["counts"]["fallback"] == 0
    assert result["counts"]["unresolved"] == 0
    assert np.array_equal(result["recovered_image"], marked)

    print("[OK] Nessuna alterazione rilevata.")
    print("[OK] L'immagine recuperata coincide con quella marcata.")


def test_tampered_region_is_detected_and_recovered():
    print("\n[TEST 2] Verifica rilevamento e recupero alterazioni")

    image = np.random.default_rng(9).integers(
        0, 256, size=(512, 512), dtype=np.uint8
    )

    k_m, k_a = generate_key_pair()
    nonce = generate_nonce()

    marked = embed_watermark(image, k_m, k_a, nonce)

    attacked = marked.copy()
    attacked[100:104, 100:104] ^= np.uint8(0b00001000)

    result = recover_watermarked_image(attacked, k_m, k_a, nonce)

    assert result["counts"]["detected_directly"] > 0
    assert result["counts"]["primary_recovery"] > 0
    assert result["recovered_image"].shape == (512, 512)

    print("[OK] Alterazioni rilevate.")
    print("[OK] Recupero primario eseguito.")
    print("[OK] Dimensioni dell'immagine verificate.")


def main():
    print("========================================")
    print(" TEST SELF-RECOVERY")
    print("========================================")

    try:
        test_intact_image_has_no_tampering()
        test_tampered_region_is_detected_and_recovered()

        print("\n========================================")
        print(" TUTTI I TEST SUPERATI")
        print("========================================")

    except AssertionError as error:
        print("\n[ERRORE] Un test non è stato superato.")
        raise error


if __name__ == "__main__":
    main()
