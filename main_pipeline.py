
from pathlib import Path

import numpy as np
from PIL import Image

from src.preprocessing import load_grayscale_image
from src.keys import generate_key_pair
from src.nonce import generate_nonce
from src.watermark import embed_watermark, save_watermarked_image
from src.self_recovery import recover_watermarked_image
from src.metrics import mse, psnr


# ============================================================
# CONFIGURAZIONE
# ============================================================

# Cartella contenente tutte le immagini originali.
INPUT_DIR = Path("data/original")

# Cartella principale in cui salvare tutti i risultati.
OUTPUT_DIR = Path("data/output/pipeline")

# Percentuali di immagine da manomettere.
ATTACK_PERCENTAGES = [2, 5, 10]

# Bit da modificare: vengono invertiti i 5 bit più significativi,
# mentre i 3 bit meno significativi rimangono invariati.
ATTACK_MASK = np.uint8(0b11111000)

# Formati di immagine supportati.
SUPPORTED_EXTENSIONS = {".jpeg", ".jpg", ".png"}


# ============================================================
# FUNZIONI DI SUPPORTO
# ============================================================

def find_input_images():
    """
    Cerca tutte le immagini presenti direttamente nella cartella
    data/original e restituisce i relativi percorsi.
    """

    images = [
        path for path in INPUT_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    if not images:
        raise FileNotFoundError(
            f"Nessuna immagine trovata nella cartella {INPUT_DIR}."
        )

    return sorted(images)


def save_image(image, path):
    """
    Salva un'immagine utilizzando il formato PNG.
    """

    Image.fromarray(image).save(path)


def simulate_attack(marked_image, percentage):
    """
    Modifica una percentuale precisa dei pixel dell'immagine.

    La regione viene posizionata al centro e mantiene una forma
    approssimativamente rettangolare.

    Vengono invertiti i 5 bit più significativi di ogni pixel
    selezionato, lasciando invariati i 3 LSB.
    """

    attacked = marked_image.copy()

    height, width = attacked.shape

    # Calcola il numero esatto di pixel da manomettere.
    total_pixels = height * width
    target_pixels = round(total_pixels * percentage / 100)

    # Calcola la larghezza della regione da modificare.
    region_width = max(
        1,
        round(np.sqrt(target_pixels * width / height))
    )
    region_width = min(region_width, width)

    # Determina quante righe complete e quanti pixel aggiuntivi
    # devono essere modificati per raggiungere la percentuale richiesta.
    full_rows, remaining_pixels = divmod(
        target_pixels, region_width
    )

    # Crea una maschera booleana inizialmente tutta False.
    attack_mask = np.zeros((height, width), dtype=bool)

    # Posiziona la regione al centro dell'immagine.
    y_start = (height - full_rows - (1 if remaining_pixels else 0)) // 2
    x_start = (width - region_width) // 2

    # Seleziona le righe complete da manomettere.
    attack_mask[
        y_start:y_start + full_rows,
        x_start:x_start + region_width
    ] = True

    # Se necessario, seleziona i pixel rimanenti nell'ultima riga.
    if remaining_pixels:
        x_remaining = (width - remaining_pixels) // 2

        attack_mask[
            y_start + full_rows,
            x_remaining:x_remaining + remaining_pixels
        ] = True

    # Inverte i 5 bit più significativi dei pixel selezionati.
    attacked[attack_mask] ^= ATTACK_MASK

    return attacked


def print_metric(name, reference, candidate):
    """
    Calcola e stampa MSE e PSNR tra due immagini.
    """

    print(f"\n{name}")
    print(f"  MSE:  {mse(reference, candidate):.6f}")
    print(f"  PSNR: {psnr(reference, candidate):.4f} dB")


# ============================================================
# ELABORAZIONE DI UNA SINGOLA IMMAGINE
# ============================================================

def process_image(input_path):

    image_name = input_path.stem

    # Crea una cartella dedicata all'immagine corrente.
    image_output_dir = OUTPUT_DIR / image_name
    image_output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print(f" ELABORAZIONE IMMAGINE: {image_name}")
    print("=" * 60)

    # --------------------------------------------------------
    # 1. CARICAMENTO IMMAGINE ORIGINALE
    # --------------------------------------------------------

    original = load_grayscale_image(input_path)

    print("\n[1] IMMAGINE ORIGINALE")
    print(f"    File: {input_path}")
    print(f"    Dimensioni: {original.shape}")

    # --------------------------------------------------------
    # 2. GENERAZIONE CHIAVI E NONCE
    # --------------------------------------------------------

    k_m, k_a = generate_key_pair()
    nonce = generate_nonce()

    print("\n[2] GENERAZIONE PARAMETRI")
    print("    K_M generata.")
    print("    K_A generata.")
    print("    Nonce generato.")

    # --------------------------------------------------------
    # 3. SENDER
    # --------------------------------------------------------

    print("\n[3] SENDER")

    marked = embed_watermark(
        original,
        k_m,
        k_a,
        nonce
    )

    marked_path = image_output_dir / f"{image_name}_marked.png"

    save_watermarked_image(
        marked,
        nonce,
        marked_path
    )

    print(f"    Immagine marcata: {marked_path}")

    # --------------------------------------------------------
    # 4. VALUTAZIONE IMMAGINE MARCATA
    # --------------------------------------------------------

    print_metric(
        "ORIGINALE vs MARCATA",
        original,
        marked
    )

    # --------------------------------------------------------
    # 5. ATTACCHI E SELF-RECOVERY
    # --------------------------------------------------------

    reports = []

    for percentage in ATTACK_PERCENTAGES:

        print("\n" + "-" * 60)
        print(f" ATTACCO DEL {percentage}%")
        print("-" * 60)

        # Crea una versione manomessa dell'immagine marcata.
        attacked = simulate_attack(marked, percentage)

        attacked_path = (
            image_output_dir /
            f"{image_name}_attacked_{percentage}percent.png"
        )

        save_image(attacked, attacked_path)

        print(f"    Immagine alterata: {attacked_path}")

        # Esegue il recupero dell'immagine manomessa.
        recovery_result = recover_watermarked_image(
            attacked,
            k_m,
            k_a,
            nonce
        )

        recovered = recovery_result["recovered_image"]

        recovered_path = (
            image_output_dir /
            f"{image_name}_recovered_{percentage}percent.png"
        )

        save_image(recovered, recovered_path)

        print(f"    Immagine recuperata: {recovered_path}")

        # ----------------------------------------------------
        # 6. RISULTATI DEL RILEVAMENTO E DEL RECUPERO
        # ----------------------------------------------------

        counts = recovery_result["counts"]

        print("\n[6] RISULTATI RILEVAMENTO")

        print(f"    Blocchi rilevati direttamente: "
              f"{counts['detected_directly']}")

        print(f"    Blocchi segnalati dopo vicinato: "
              f"{counts['flagged_after_neighborhood']}")

        print(f"    Blocchi recuperati primariamente: "
              f"{counts['primary_recovery']}")

        print(f"    Blocchi recuperati con fallback: "
              f"{counts['fallback']}")

        print(f"    Blocchi irrisolti: "
              f"{counts['unresolved']}")

        # ----------------------------------------------------
        # 7. VALUTAZIONE QUALITÀ
        # ----------------------------------------------------

        print("\n[7] VALUTAZIONE QUALITÀ")

        print_metric(
            "ORIGINALE vs ATTACCATA",
            original,
            attacked
        )

        print_metric(
            "ORIGINALE vs RECUPERATA",
            original,
            recovered
        )

        # Salva i risultati per il report finale.
        reports.append({
            "percentage": percentage,
            "counts": counts,
            "mse_attacked": mse(original, attacked),
            "psnr_attacked": psnr(original, attacked),
            "mse_recovered": mse(original, recovered),
            "psnr_recovered": psnr(original, recovered),
        })

    # --------------------------------------------------------
    # 8. REPORT COMPLETO DELL'IMMAGINE
    # --------------------------------------------------------

    report_path = image_output_dir / "report.txt"

    with open(report_path, "w", encoding="utf-8") as report:

        report.write(
            f"PIPELINE FRAGILE WATERMARKING - {image_name}\n"
        )
        report.write("=" * 55 + "\n\n")

        report.write(f"Immagine originale: {input_path}\n")
        report.write(f"Dimensioni: {original.shape}\n\n")

        report.write("RISULTATI DEGLI ATTACCHI\n")

        for result in reports:

            percentage = result["percentage"]
            counts = result["counts"]

            report.write("\n" + "-" * 40 + "\n")
            report.write(f"ATTACCO DEL {percentage}%\n")
            report.write("-" * 40 + "\n")

            for name, value in counts.items():
                report.write(f"{name}: {value}\n")

            report.write("\nMETRICHE\n")

            report.write(
                f"MSE originale vs attaccata: "
                f"{result['mse_attacked']:.6f}\n"
            )

            report.write(
                f"PSNR originale vs attaccata: "
                f"{result['psnr_attacked']:.4f} dB\n"
            )

            report.write(
                f"MSE originale vs recuperata: "
                f"{result['mse_recovered']:.6f}\n"
            )

            report.write(
                f"PSNR originale vs recuperata: "
                f"{result['psnr_recovered']:.4f} dB\n"
            )

    print(f"\n[8] Report salvato: {report_path}")


# ============================================================
# PIPELINE COMPLETA
# ============================================================

def main():

    print("=" * 60)
    print(" PIPELINE FRAGILE WATERMARKING")
    print(" ELABORAZIONE DI TUTTE LE IMMAGINI")
    print("=" * 60)

    # Individua tutte le immagini presenti nella cartella originale.
    input_images = find_input_images()

    print(f"\nImmagini individuate: {len(input_images)}")

    # Elabora ogni immagine individualmente.
    for input_path in input_images:
        process_image(input_path)

    print("\n" + "=" * 60)
    print(" TUTTE LE ELABORAZIONI SONO COMPLETATE")
    print("=" * 60)


if __name__ == "__main__":
    main()
