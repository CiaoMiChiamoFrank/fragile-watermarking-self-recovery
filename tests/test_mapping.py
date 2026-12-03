import hmac
import struct
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

# Aggiunge la cartella src/ al percorso di importazione
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import mapping


# ======================================================================
# Runner personalizzato per output leggibile e dettagliato
# ======================================================================

class HumanReadableTestResult(unittest.TestResult):
    def __init__(self, total_tests: int):
        super().__init__()
        self.total_tests = total_tests
        self.current_index = 0
        self._test_start = 0.0
        self._subtest_failed = False

    def startTest(self, test):
        super().startTest(test)
        self.current_index += 1
        self._subtest_failed = False
        self._test_start = time.perf_counter()
        desc = test.shortDescription() or test._testMethodName
        print(f"\n[{self.current_index}/{self.total_tests}] {desc}")

    def _elapsed_ms(self) -> float:
        return (time.perf_counter() - self._test_start) * 1000.0

    def addSuccess(self, test):
        super().addSuccess(test)
        print(f"    [OK] Superato in {self._elapsed_ms():.2f} ms")

    def addFailure(self, test, err):
        super().addFailure(test, err)
        print(f"    [FAIL] Fallito in {self._elapsed_ms():.2f} ms -> {err[1]}")

    def addError(self, test, err):
        super().addError(test, err)
        print(f"    [ERRORE] Eccezione in {self._elapsed_ms():.2f} ms -> {err[1]}")

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        print(f"    [SKIP] Saltato: {reason}")

    def addSubTest(self, test, subtest, err):
        super().addSubTest(test, subtest, err)
        if err is not None:
            self._subtest_failed = True
            print(f"    [FAIL sottotest] {subtest._subDescription()} -> {err[1]}")


class HumanReadableTestRunner:
    def run(self, suite: unittest.TestSuite):
        total = suite.countTestCases()
        print("=" * 72)
        print("  TEST SUITE: mapping.py (Permutazione di Sattolo + HMAC-SHA-256)")
        print("=" * 72)

        result = HumanReadableTestResult(total_tests=total)
        start_all = time.perf_counter()
        suite.run(result)
        total_ms = (time.perf_counter() - start_all) * 1000.0

        # Stampa i dettagli completi solo in caso di fallimenti o errori
        if result.failures or result.errors:
            print("\n" + "=" * 72)
            print("  DETTAGLIO ERRORI E FALLIMENTI")
            print("=" * 72)
            for label, items in (("FAIL", result.failures), ("ERRORE", result.errors)):
                for test, traceback_str in items:
                    print(f"\n--- {label}: {test} ---")
                    print(traceback_str.rstrip())

        passed = result.testsRun - len(result.failures) - len(result.errors) - len(result.skipped)
        status = "TUTTI I TEST SUPERATI" if result.wasSuccessful() else "ALCUNI TEST SONO FALLITI"

        print("\n" + "=" * 72)
        print(f"  RIEPILOGO: {status}")
        print(f"  Eseguiti: {result.testsRun} | Superati: {max(passed, 0)} | "
              f"Falliti: {len(result.failures)} | Errori: {len(result.errors)} | "
              f"Tempo totale: {total_ms:.2f} ms")
        print("=" * 72)
        return result


# ======================================================================
# Suite di test
# ======================================================================

class TestMappingModule(unittest.TestCase):
    def setUp(self):
        self.key_128 = bytes(range(16))
        self.key_256 = bytes(range(32))
        self.nonce = bytes(range(100, 116))

    @staticmethod
    def log(message: str):
        print(f"    -> {message}")

    # ------------------------------------------------------------------
    # 1. Test dello stream CSPRNG (_uint32_mapping_csprng_stream)
    # ------------------------------------------------------------------

    def test_csprng_matches_reference_hmac(self):
        """Stream CSPRNG: corrispondenza byte-per-byte con HMAC-SHA-256 di riferimento"""
        stream = mapping._uint32_mapping_csprng_stream(self.key_256, self.nonce)
        actual = [next(stream) for _ in range(16)]  # 2 blocchi HMAC (counter 0 e 1)

        expected = []
        for counter in (0, 1):
            digest = hmac.digest(
                self.key_256,
                b"M" + self.nonce + counter.to_bytes(4, "big"),
                "sha256",
            )
            expected.extend(struct.unpack(">8I", digest))

        self.assertEqual(actual, expected)
        self.log("Verificati 16 interi uint32 (counter 0 e 1, prefisso b'M', big-endian).")
        self.log(f"Primi 3 valori estratti: {actual[:3]}")

    def test_csprng_determinism_and_avalanche(self):
        """Stream CSPRNG: determinismo ed effetto valanga su chiave e nonce"""
        s1 = mapping._uint32_mapping_csprng_stream(self.key_256, self.nonce)
        s2 = mapping._uint32_mapping_csprng_stream(self.key_256, self.nonce)
        vals1 = [next(s1) for _ in range(20)]
        vals2 = [next(s2) for _ in range(20)]
        self.assertEqual(vals1, vals2)
        self.log("Stessi (k_M, nonce) producono una sequenza identica.")

        # Modifica 1 bit nel nonce
        flipped_nonce = bytearray(self.nonce)
        flipped_nonce[0] ^= 0x01
        s_diff_nonce = mapping._uint32_mapping_csprng_stream(
            self.key_256, bytes(flipped_nonce)
        )
        vals_diff_nonce = [next(s_diff_nonce) for _ in range(20)]
        self.assertNotEqual(vals1, vals_diff_nonce)
        self.log("Modifica di 1 bit sul nonce: flusso completamente diverso.")

        # Modifica 1 bit nella chiave
        flipped_key = bytearray(self.key_256)
        flipped_key[0] ^= 0x01
        s_diff_key = mapping._uint32_mapping_csprng_stream(
            bytes(flipped_key), self.nonce
        )
        vals_diff_key = [next(s_diff_key) for _ in range(20)]
        self.assertNotEqual(vals1, vals_diff_key)
        self.log("Modifica di 1 bit sulla chiave k_M: flusso completamente diverso.")

    def test_csprng_accepts_bytearray_and_128bit_key(self):
        """Stream CSPRNG: supporto per bytearray e chiave minima da 128 bit"""
        stream = mapping._uint32_mapping_csprng_stream(
            bytearray(self.key_128), bytearray(self.nonce)
        )
        val = next(stream)
        self.assertIsInstance(val, int)
        self.assertGreaterEqual(val, 0)
        self.assertLess(val, 1 << 32)
        self.log(f"Chiave 16 byte + bytearray accettati; primo uint32 estratto: {val}")

    def test_csprng_invalid_inputs(self):
        """Stream CSPRNG: rifiuto di chiavi e nonce con tipo o lunghezza errati"""
        cases = [
            ("k_M stringa", TypeError, "chiave_di_sedici", self.nonce),
            ("nonce stringa", TypeError, self.key_128, "nonce_di_sedici!"),
            ("k_M troppo corta (15 B)", ValueError, b"\x00" * 15, self.nonce),
            ("nonce troppo corto (15 B)", ValueError, self.key_128, b"\x00" * 15),
            ("nonce troppo lungo (17 B)", ValueError, self.key_128, b"\x00" * 17),
        ]
        for label, exc_type, key, nonce in cases:
            with self.subTest(caso=label):
                with self.assertRaises(exc_type):
                    next(mapping._uint32_mapping_csprng_stream(key, nonce))
        self.log(f"Tutti i {len(cases)} input non validi hanno sollevato l'eccezione attesa.")

    # ------------------------------------------------------------------
    # 2. Proprietà matematiche della permutazione di Sattolo
    # ------------------------------------------------------------------

    def _assert_valid_sattolo_cycle(self, perm: np.ndarray, expected_len: int):
        """Controlla biiezione, assenza di punti fissi e ciclo unico di lunghezza T."""
        self.assertEqual(perm.ndim, 1)
        self.assertEqual(len(perm), expected_len)
        self.assertTrue(np.array_equal(np.sort(perm), np.arange(expected_len)))

        if expected_len <= 1:
            return

        # Nessun punto fisso (perm[i] != i)
        self.assertTrue(np.all(perm != np.arange(expected_len)))

        # Ciclo unico: partendo da 0 devo visitare tutti i T nodi prima di tornare a 0
        visited = np.zeros(expected_len, dtype=bool)
        curr = 0
        steps = 0
        while not visited[curr]:
            visited[curr] = True
            curr = int(perm[curr])
            steps += 1

        self.assertEqual(curr, 0)
        self.assertEqual(steps, expected_len)
        self.assertTrue(np.all(visited))

    def test_sattolo_properties_various_sizes(self):
        """Permutazione di Sattolo: biiezione, 0 punti fissi e ciclo unico (fino a 65.536 blocchi)"""
        for size in (2, 3, 10, 257, 65536):
            with self.subTest(block_count=size):
                t0 = time.perf_counter()
                perm = mapping.permute_block_indices(size, self.key_256, self.nonce)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                self._assert_valid_sattolo_cycle(perm, size)
                self.log(
                    f"T = {size:>5} blocchi -> ciclo unico valido, 0 punti fissi "
                    f"(generazione: {dt_ms:.2f} ms)"
                )

    def test_permutation_invertibility(self):
        """Permutazione inversa: np.argsort ricostruisce esattamente i blocchi originali"""
        size = 1024
        blocks = np.arange(size * 4, dtype=np.uint8).reshape(size, 2, 2)
        perm = mapping.permute_block_indices(size, self.key_256, self.nonce)

        permuted = blocks[perm]
        inv_p = np.argsort(perm)
        restored = permuted[inv_p]

        self.assertTrue(np.array_equal(blocks, restored))
        self.log(f"Verificata andata e ritorno su {size} blocchi 2x2 senza perdite.")

    def test_permutation_determinism_and_key_nonce_sensitivity(self):
        """Permutazione: riproducibilità e sensibilità al cambio di chiave o nonce"""
        size = 512
        p1 = mapping.permute_block_indices(size, self.key_256, self.nonce)
        p2 = mapping.permute_block_indices(size, self.key_256, self.nonce)
        self.assertTrue(np.array_equal(p1, p2))

        other_nonce = bytes(range(200, 216))
        p_diff_nonce = mapping.permute_block_indices(size, self.key_256, other_nonce)
        self.assertFalse(np.array_equal(p1, p_diff_nonce))

        other_key = bytes(range(32, 64))
        p_diff_key = mapping.permute_block_indices(size, other_key, self.nonce)
        self.assertFalse(np.array_equal(p1, p_diff_key))

        diff_nonce_count = int(np.sum(p1 != p_diff_nonce))
        diff_key_count = int(np.sum(p1 != p_diff_key))
        self.log(f"Stessi parametri: 0 posizioni diverse su {size}.")
        self.log(f"Nonce diverso: {diff_nonce_count}/{size} posizioni cambiate.")
        self.log(f"Chiave diversa: {diff_key_count}/{size} posizioni cambiate.")

    # ------------------------------------------------------------------
    # 3. Verifica diretta del campionamento per rifiuto
    # ------------------------------------------------------------------

    def test_rejection_sampling_discards_biased_values(self):
        """Campionamento per rifiuto: scarto esatto dei valori >= soglia (0xFFFFFFFF)"""
        fake_values = iter([0xFFFFFFFF, 1, 0, 0])

        with patch.object(
            mapping, "_uint32_mapping_csprng_stream", return_value=fake_values
        ):
            perm = mapping.permute_block_indices(4, self.key_256, self.nonce)

        expected = np.array([3, 2, 0, 1])
        self.assertTrue(np.array_equal(perm, expected))
        with self.assertRaises(StopIteration):
            next(fake_values)

        self.log("Iniettato 0xFFFFFFFF con i=3 (soglia = 4294967295): scartato correttamente.")
        self.log(f"Permutazione risultante: {perm.tolist()} (attesa: {expected.tolist()})")

    # ------------------------------------------------------------------
    # 4. Casi limite e validazione di block_count
    # ------------------------------------------------------------------

    def test_edge_cases_and_numpy_integer(self):
        """Casi limite: block_count = 0, 1 e tipo np.int64"""
        p0 = mapping.permute_block_indices(0, self.key_256, self.nonce)
        self.assertEqual(len(p0), 0)

        p1 = mapping.permute_block_indices(1, self.key_256, self.nonce)
        self.assertTrue(np.array_equal(p1, np.array([0])))

        p_np = mapping.permute_block_indices(np.int64(16), self.key_256, self.nonce)
        self._assert_valid_sattolo_cycle(p_np, 16)
        self.log("T=0 -> [], T=1 -> [0], T=np.int64(16) -> ciclo valido.")

    def test_invalid_block_count(self):
        """Validazione block_count: rifiuto di booleani, float, stringhe, None e negativi"""
        bad_types = (True, False, 10.5, "10", None)
        for bad_type in bad_types:
            with self.subTest(block_count=bad_type):
                with self.assertRaises(TypeError):
                    mapping.permute_block_indices(bad_type, self.key_256, self.nonce)

        with self.assertRaises(ValueError):
            mapping.permute_block_indices(-1, self.key_256, self.nonce)

        self.log(f"Rifiutati correttamente {len(bad_types)} tipi errati e block_count=-1.")


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestMappingModule)
    runner = HumanReadableTestRunner()
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)