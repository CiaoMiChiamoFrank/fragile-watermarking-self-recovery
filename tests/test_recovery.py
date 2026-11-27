
from pathlib import Path
from PIL import Image
import sys
import numpy as np


# Aggiunta della directory principale al percorso Python
PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

# Importazione dei moduli del progetto
from src.preprocessing import load_grayscale_image, clear_three_lsb
from src.blocks import split_into_blocks, join_blocks
from src.quantization import quantize_blocks
from src.dct import dct_blocks
from src.recovery import (
    encode_recovery,
    decode_recovery,
    generate_recovery_for_block,
    generate_recovery_for_blocks
)


# Directory del progetto
INPUT_DIR = PROJECT_DIR / "data" / "original"
OUTPUT_DIR = PROJECT_DIR / "data" / "output"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# TEST 1 - PREPROCESSING
# ============================================================

def test_preprocessing(image_path):

    print("\n[1/7] PREPROCESSING")

    image = load_grayscale_image(image_path)

    prepared = clear_three_lsb(image)

    assert image.shape == (512, 512)
    assert image.dtype == np.uint8

    assert prepared.shape == (512, 512)
    assert prepared.dtype == np.uint8

    # Verifica che i 3 LSB siano stati azzerati
    assert np.all((prepared & 0b00000111) == 0)

    # Verifica che i 5 MSB siano stati preservati
    assert np.array_equal(
        prepared,
        image & np.uint8(0b11111000)
    )

    print(f"Immagine originale: {image.shape}")
    print(f"Immagine preparata: {prepared.shape}")
    print("Verifica dei 3 LSB: OK")
    print("Verifica dei 5 MSB: OK")

    return prepared


# ============================================================
# TEST 2 - BLOCK PARTITIONING
# ============================================================

def test_block_partitioning(image):

    print("\n[2/7] BLOCK PARTITIONING")

    blocks = split_into_blocks(image)

    expected_blocks = 65536

    assert blocks.shape == (expected_blocks, 2, 2)
    assert blocks.dtype == np.uint8

    print(f"Numero di blocchi: {len(blocks)}")
    print(f"Forma dei blocchi: {blocks.shape}")
    print(f"Primo blocco:\n{blocks[0]}")

    return blocks


# ============================================================
# TEST 3 - BLOCK RECONSTRUCTION
# ============================================================

def test_block_reconstruction(blocks, original_image):

    print("\n[3/7] BLOCK RECONSTRUCTION")

    reconstructed = join_blocks(blocks)

    assert reconstructed.shape == (512, 512)

    # La ricostruzione deve essere identica
    # all'immagine preprocessata
    assert np.array_equal(reconstructed, original_image)

    print(f"Immagine ricostruita: {reconstructed.shape}")
    print("Confronto con immagine preprocessata: OK")

    return reconstructed


# ============================================================
# TEST 4 - QUANTIZATION
# ============================================================

def test_quantization(blocks):

    print("\n[4/7] QUANTIZATION")

    quantized = quantize_blocks(blocks)

    assert quantized.shape == (65536, 2, 2)
    assert quantized.dtype == np.int16

    # Verifica dell'intervallo dei valori quantizzati
    assert np.all(quantized >= -8)
    assert np.all(quantized <= 7)

    print(f"Forma array quantizzato: {quantized.shape}")
    print(f"Tipo dati: {quantized.dtype}")
    print(f"Valore minimo: {quantized.min()}")
    print(f"Valore massimo: {quantized.max()}")
    print(f"Primo blocco quantizzato:\n{quantized[0]}")

    return quantized


# ============================================================
# TEST 5 - DCT
# ============================================================

def test_dct(quantized):

    print("\n[5/7] DCT 2x2")

    d11, d12 = dct_blocks(quantized)

    assert d11.shape == (65536,)
    assert d12.shape == (65536,)

    assert d11.dtype == np.float64
    assert d12.dtype == np.float64

    assert np.all(np.isfinite(d11))
    assert np.all(np.isfinite(d12))

    print(f"Numero coefficienti d11: {len(d11)}")
    print(f"Numero coefficienti d12: {len(d12)}")

    print(f"Primo d11: {d11[0]}")
    print(f"Primo d12: {d12[0]}")

    return d11, d12


# ============================================================
# TEST 6 - CODIFICA E DECODIFICA RECOVERY
# ============================================================

def test_recovery_encoding(d11, d12):

    print("\n[6/7] RECOVERY ENCODING / DECODING")

    # Codifica di un singolo blocco
    rec = encode_recovery(
        float(d11[0]),
        float(d12[0])
    )

    assert isinstance(rec, int)
    assert 0 <= rec <= 255

    # Decodifica del byte
    s1, s2 = decode_recovery(rec)

    assert -16 <= s1 <= 14
    assert -4 <= s2 <= 3

    print(f"d11 originale: {d11[0]}")
    print(f"d12 originale: {d12[0]}")
    print(f"Byte recovery: {rec}")
    print(f"Binario: {format(rec, '08b')}")
    print(f"Valore decodificato s1: {s1}")
    print(f"Valore decodificato s2: {s2}")

    return rec


# ============================================================
# TEST 7 - GENERAZIONE RECOVERY COMPLETA
# ============================================================

def test_complete_recovery(blocks):

    print("\n[7/7] COMPLETE RECOVERY GENERATION")

    recovery = generate_recovery_for_blocks(blocks)

    # Verifica numero e dimensione dei byte
    assert recovery.shape == (65536,)
    assert recovery.dtype == np.uint8

    # Verifica intervallo dei byte
    assert np.all(recovery >= 0)
    assert np.all(recovery <= 255)

    # Verifica di alcuni blocchi:
    # la funzione singola deve produrre lo stesso risultato
    # della funzione che elabora tutti i blocchi.

    test_indices = [0, 1, 2, 100, 1000, 65535]

    for index in test_indices:

        single_recovery = generate_recovery_for_block(
            blocks[index]
        )

        assert single_recovery == int(recovery[index])

    print(f"Byte di recovery generati: {len(recovery)}")
    print(f"Dimensione array: {recovery.shape}")
    print(f"Tipo dati: {recovery.dtype}")
    print(f"Primi 10 byte: {recovery[:10]}")
    print(f"Primi 10 byte binari:")

    for value in recovery[:10]:
        print(format(int(value), "08b"))

    print("Verifica coerenza singolo/blocco multiplo: OK")

    return recovery


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("TEST COMPLETO - FRAGILE WATERMARKING / SELF-RECOVERY")
    print("=" * 60)

    if not INPUT_DIR.exists():
        print(f"Directory non trovata: {INPUT_DIR}")
        return

    image_extensions = (
        ".png", ".jpg", ".jpeg", ".webp", ".bmp"
    )

    image_paths = [
        path for path in INPUT_DIR.iterdir()
        if path.suffix.lower() in image_extensions
    ]

    if not image_paths:
        print("Nessuna immagine trovata.")
        return

    total = len(image_paths)
    success = 0
    failed = 0

    for image_path in image_paths:

        print("\n" + "=" * 60)
        print(f"IMMAGINE: {image_path.name}")
        print("=" * 60)

        try:

            # 1. Preprocessing
            prepared = test_preprocessing(image_path)

            # 2. Suddivisione in blocchi
            blocks = test_block_partitioning(prepared)

            # 3. Ricostruzione
            test_block_reconstruction(blocks, prepared)

            # 4. Quantizzazione
            quantized = test_quantization(blocks)

            # 5. DCT
            d11, d12 = test_dct(quantized)

            # 6. Codifica e decodifica
            test_recovery_encoding(d11, d12)

            # 7. Generazione recovery completa
            recovery = test_complete_recovery(blocks)

            # Salvataggio immagine preprocessata
            prepared_path = (
                OUTPUT_DIR / f"{image_path.stem}_prepared.png"
            )

            
            Image.fromarray(prepared).save(prepared_path)

            # Salvataggio byte di recovery
            recovery_path = (
                OUTPUT_DIR / f"{image_path.stem}_recovery.npy"
            )

            np.save(recovery_path, recovery)

            print("\nRISULTATO IMMAGINE: SUPERATO")

            success += 1

        except Exception as error:

            print("\nERRORE DURANTE IL TEST:")
            print(f"{type(error).__name__}: {error}")

            failed += 1

    # ========================================================
    # RIEPILOGO FINALE
    # ========================================================

    print("\n")
    print("=" * 60)
    print("RIEPILOGO TEST COMPLETO")
    print("=" * 60)

    print(f"Immagini analizzate: {total}")
    print(f"Test superati:       {success}")
    print(f"Test falliti:        {failed}")

    print("-" * 60)

    if failed == 0:
        print("TUTTI I TEST SONO STATI SUPERATI!")
    else:
        print("ALCUNI TEST NON SONO STATI SUPERATI.")

    print("=" * 60)


if __name__ == "__main__":
    main()
