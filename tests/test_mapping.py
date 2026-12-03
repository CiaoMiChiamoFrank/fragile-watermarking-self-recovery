import hmac
from pathlib import Path
import struct
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import mapping


class TestMappingModule(unittest.TestCase):
    def setUp(self):
        self.key_128 = bytes(range(16))
        self.key_256 = bytes(range(32))
        self.nonce = bytes(range(100, 116))

    # ------------------------------------------------------------------
    # 1. Test dello stream CSPRNG (_uint32_mapping_csprng_stream)
    # ------------------------------------------------------------------

    def test_csprng_matches_reference_hmac(self):
        """Verifica prefisso b'M', codifica big-endian e incremento del contatore."""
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

    def test_csprng_determinism_and_avalanche(self):
        """Stessi input -> stesso stream; variazione di 1 bit -> stream diversi."""
        s1 = mapping._uint32_mapping_csprng_stream(self.key_256, self.nonce)
        s2 = mapping._uint32_mapping_csprng_stream(self.key_256, self.nonce)
        vals1 = [next(s1) for _ in range(20)]
        vals2 = [next(s2) for _ in range(20)]
        self.assertEqual(vals1, vals2)

        # Modifica 1 bit nel nonce
        flipped_nonce = bytearray(self.nonce)
        flipped_nonce[0] ^= 0x01
        s_diff_nonce = mapping._uint32_mapping_csprng_stream(
            self.key_256, bytes(flipped_nonce)
        )
        self.assertNotEqual(vals1, [next(s_diff_nonce) for _ in range(20)])

        # Modifica 1 bit nella chiave
        flipped_key = bytearray(self.key_256)
        flipped_key[0] ^= 0x01
        s_diff_key = mapping._uint32_mapping_csprng_stream(
            bytes(flipped_key), self.nonce
        )
        self.assertNotEqual(vals1, [next(s_diff_key) for _ in range(20)])

    def test_csprng_accepts_bytearray_and_128bit_key(self):
        """Accetta sia bytes sia bytearray e chiavi da 16 byte."""
        stream = mapping._uint32_mapping_csprng_stream(
            bytearray(self.key_128), bytearray(self.nonce)
        )
        val = next(stream)
        self.assertIsInstance(val, int)
        self.assertGreaterEqual(val, 0)
        self.assertLess(val, 1 << 32)

    def test_csprng_invalid_inputs(self):
        """Verifica TypeError e ValueError su chiave e nonce non validi."""
        with self.assertRaises(TypeError):
            next(mapping._uint32_mapping_csprng_stream("chiave_di_sedici", self.nonce))
        with self.assertRaises(TypeError):
            next(mapping._uint32_mapping_csprng_stream(self.key_128, "nonce_di_sedici!"))
        with self.assertRaises(ValueError):
            next(mapping._uint32_mapping_csprng_stream(b"\x00" * 15, self.nonce))
        with self.assertRaises(ValueError):
            next(mapping._uint32_mapping_csprng_stream(self.key_128, b"\x00" * 15))
        with self.assertRaises(ValueError):
            next(mapping._uint32_mapping_csprng_stream(self.key_128, b"\x00" * 17))

    # ------------------------------------------------------------------
    # 2. Proprietà matematiche della permutazione di Sattolo
    # ------------------------------------------------------------------

    def _assert_valid_sattolo_cycle(self, perm: np.ndarray, expected_len: int):
        """Controlla biiezione, assenza di punti fissi e ciclo unico di lunghezza T."""
        self.assertEqual(perm.ndim, 1)
        self.assertEqual(len(perm), expected_len)

        # Biiezione su [0, T-1]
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
        """Verifica le proprietà di Sattolo su diverse dimensioni, inclusi 65.536 blocchi."""
        for size in (2, 3, 10, 257, 65536):
            with self.subTest(block_count=size):
                perm = mapping.permute_block_indices(size, self.key_256, self.nonce)
                self._assert_valid_sattolo_cycle(perm, size)

    def test_permutation_invertibility(self):
        """Verifica che inv_p = np.argsort(perm) ricostruisca i blocchi originali."""
        size = 1024
        blocks = np.arange(size * 4, dtype=np.uint8).reshape(size, 2, 2)
        perm = mapping.permute_block_indices(size, self.key_256, self.nonce)

        permuted = blocks[perm]
        inv_p = np.argsort(perm)
        restored = permuted[inv_p]

        self.assertTrue(np.array_equal(blocks, restored))

    def test_permutation_determinism_and_key_nonce_sensitivity(self):
        """Permutazione identica a parità di (k_M, nonce) e diversa se uno dei due cambia."""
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

    # ------------------------------------------------------------------
    # 3. Verifica diretta del campionamento per rifiuto
    # ------------------------------------------------------------------

    def test_rejection_sampling_discards_biased_values(self):
        """
        Con block_count = 4, al primo passo (i = 3) la soglia è:
        (2**32 // 3) * 3 = 4294967295 (0xFFFFFFFF).
        Iniettando 0xFFFFFFFF come primo valore, l'algoritmo deve scartarlo
        e usare il valore successivo (1).
        """
        fake_values = iter([0xFFFFFFFF, 1, 0, 0])

        with patch.object(
            mapping, "_uint32_mapping_csprng_stream", return_value=fake_values
        ):
            perm = mapping.permute_block_indices(4, self.key_256, self.nonce)

        # Traccia attesa scartando 0xFFFFFFFF:
        # start: [0, 1, 2, 3]
        # i=3: scarta 0xFFFFFFFF, prende x=1 -> j=1 -> swap(3,1) -> [0, 3, 2, 1]
        # i=2: prende x=0 -> j=0 -> swap(2,0) -> [2, 3, 0, 1]
        # i=1: prende x=0 -> j=0 -> swap(1,0) -> [3, 2, 0, 1]
        self.assertTrue(np.array_equal(perm, np.array([3, 2, 0, 1])))
        # Verifica che tutti e 4 i valori dello stream finto siano stati consumati
        with self.assertRaises(StopIteration):
            next(fake_values)

    # ------------------------------------------------------------------
    # 4. Casi limite e validazione di block_count
    # ------------------------------------------------------------------

    def test_edge_cases_and_numpy_integer(self):
        """Gestisce block_count = 0, 1 e interi numpy."""
        p0 = mapping.permute_block_indices(0, self.key_256, self.nonce)
        self.assertEqual(len(p0), 0)

        p1 = mapping.permute_block_indices(1, self.key_256, self.nonce)
        self.assertTrue(np.array_equal(p1, np.array([0])))

        p_np = mapping.permute_block_indices(np.int64(16), self.key_256, self.nonce)
        self._assert_valid_sattolo_cycle(p_np, 16)

    def test_invalid_block_count(self):
        """Rifiuta valori negativi, booleani, float e stringhe."""
        for bad_type in (True, False, 10.5, "10", None):
            with self.subTest(block_count=bad_type):
                with self.assertRaises(TypeError):
                    mapping.permute_block_indices(bad_type, self.key_256, self.nonce)

        with self.assertRaises(ValueError):
            mapping.permute_block_indices(-1, self.key_256, self.nonce)


if __name__ == "__main__":
    unittest.main(verbosity=2)