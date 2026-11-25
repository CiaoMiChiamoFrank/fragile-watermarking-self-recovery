
from pathlib import Path
import sys
import numpy as np
from PIL import Image


# Individuazione della cartella principale del progetto
#Senza questa parte, il test non riesce a trovare i moduli src.preprocessing e src.blocks
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Aggiunta della root al percorso di ricerca dei moduli Python
sys.path.insert(0, str(PROJECT_DIR))


# Import delle funzionalità da testare
from src.preprocessing import load_grayscale_image, clear_three_lsb
from src.blocks import split_into_blocks, join_blocks


# Cartelle del progetto
#percorso assoluto della cartella data/original e data/output
INPUT_DIR = PROJECT_DIR / "data" / "original"
OUTPUT_DIR = PROJECT_DIR / "data" / "output"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Funzioni di test: permette di caricare l'immagine
def test_load_image(image_path):
    """Test 1: caricamento e conversione in scala di grigi."""

    print("\n[TEST 1] Caricamento immagine")

    image = load_grayscale_image(image_path)

    print("Dimensioni:", image.shape)
    print("Tipo dati:", image.dtype)
    print("Pixel iniziale:", image[0, 0])

    assert image.shape == (512, 512)
    assert image.dtype == np.uint8

    print("ESITO: OK")

    return image

#Funzione di test: permette di azzerare i tre bit meno significativi
def test_clear_lsb(image, image_name):
    """Test 2: azzeramento dei tre bit meno significativi."""

    print("\n[TEST 2] Azzeramento dei 3 LSB")

    prepared = clear_three_lsb(image)

    print("Pixel originale:", image[0, 0])
    print("Pixel modificato:", prepared[0, 0])

    # Verifica che gli ultimi 3 bit siano tutti zero
    assert np.all((prepared & 0b00000111) == 0)

    # Verifica che i 5 MSB siano rimasti invariati
    assert np.array_equal(prepared, image & 0b11111000)

    # Salvataggio dell'immagine preparata
    output_path = OUTPUT_DIR / f"{image_name}_prepared.png"

    Image.fromarray(prepared).save(output_path)

    print("Immagine salvata:", output_path.relative_to(PROJECT_DIR))
    print("ESITO: OK")

    return prepared

#Funzione di test: permette di suddividere l'immagine in blocchi 2x2
def test_split_blocks(image):
    """Test 3: suddivisione dell'immagine in blocchi 2x2."""

    print("\n[TEST 3] Suddivisione in blocchi")

    blocks = split_into_blocks(image)

    print("Forma dell'array:", blocks.shape)
    print("Numero di blocchi:", len(blocks))
    print("Primo blocco:\n", blocks[0])

    assert blocks.shape == (65536, 2, 2)
    assert blocks.dtype == np.uint8

    print("ESITO: OK")

    return blocks

#Funzione di test: permette di ricomporre l'immagine dai blocchi 2x2
def test_join_blocks(blocks, original_image):
    """Test 4: ricomposizione dei blocchi."""

    print("\n[TEST 4] Ricomposizione immagine")

    reconstructed = join_blocks(blocks)

    print("Dimensioni ricostruite:", reconstructed.shape)

    # Verifica che l'immagine ricostruita sia identica
    assert np.array_equal(original_image, reconstructed)

    print("Le immagini sono identiche.")
    print("ESITO: OK")

    return reconstructed

# Funzione principale per eseguire i test: per ogni immagine nella cartella data/original, esegue i test di preprocessing e blocchi
def main():

    print("=" * 50)
    print("TEST PREPROCESSING E BLOCKS")
    print("=" * 50)

    # Verifica esistenza della cartella delle immagini
    if not INPUT_DIR.exists():
        print("ERRORE: cartella data/original/ non trovata.")
        return

    # Recupero delle immagini disponibili
    images = sorted(INPUT_DIR.glob("*"))

    # Formati supportati
    supported_extensions = (
        ".png", ".jpg", ".jpeg", ".webp", ".bmp"
    )

    images = [
        image for image in images
        if image.is_file()
        and image.suffix.lower() in supported_extensions
    ]

    if not images:
        print("ERRORE: nessuna immagine trovata in data/original/")
        return

    # Contatori dei risultati
    total_images = 0
    successful_images = 0
    failed_images = 0

    for image_path in images:

        total_images += 1

        print("\n" + "=" * 50)
        print("IMMAGINE:", image_path.name)
        print("=" * 50)

        try:
            # 1. Caricamento e conversione grayscale
            image = test_load_image(image_path)

            # 2. Azzeramento dei 3 LSB
            prepared = test_clear_lsb(image, image_path.stem)

            # 3. Suddivisione in blocchi 2x2
            blocks = test_split_blocks(prepared)

            # 4. Ricomposizione dell'immagine
            test_join_blocks(blocks, prepared)

            successful_images += 1

            print("\nRISULTATO:", image_path.name, "SUPERATO")

        except Exception as error:

            failed_images += 1

            print("\nTEST FALLITO:", image_path.name)
            print("Errore:", error)

    # Riepilogo finale
    print("\n" + "=" * 50)
    print("RIEPILOGO TEST")
    print("=" * 50)

    print("Immagini analizzate:", total_images)
    print("Immagini superate:", successful_images)
    print("Immagini fallite:", failed_images)

    print("\nTEST TERMINATI")
    print("=" * 50)


if __name__ == "__main__":
    main()
