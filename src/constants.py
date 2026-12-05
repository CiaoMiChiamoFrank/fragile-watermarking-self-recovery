IMAGE_HEIGHT = 512
IMAGE_WIDTH = 512
BLOCK_SIZE = 2
BLOCK_COUNT = (IMAGE_HEIGHT // BLOCK_SIZE) * (IMAGE_WIDTH // BLOCK_SIZE)    # si usa // divisione intera
NONCE_SIZE_BYTES = 16
KEY_MIN_BYTES = 16
KEY_RECOMMENDED_BYTES = 32
BLOCK_INDEX_BYTES = 2 # è il numero di byte con cui si codifica l'indice del blocco b dentro l'HMAC
TAG_BITS = 4 # numero di bit del tag di autenticazione T_b (trunc4 dell'HMAC)
RECOVERY_BITS = 8 # numero di bit del recovery cifrato C_b
PAYLOAD_BITS = RECOVERY_BITS + TAG_BITS # bit del payload P_b = C_b || T_b incorporato in ogni blocco (12)
LSB_BITS = 3 # numero di bit meno significativi di ogni pixel che ospitano il payload
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp") # estensioni accettate per l'immagine marcata
LOSSY_IMAGE_EXTENSIONS = (".jpg", ".jpeg") # formati con perdita: alterano i 3 LSB e distruggono il watermark
