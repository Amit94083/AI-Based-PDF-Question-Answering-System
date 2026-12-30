"""
Offline regression test suite for Stage 6.3C: Atomic Vector Index Generation and Publication.

Uses temporary directories, synthetic float32 embeddings, and lightweight stub encoders.
Zero network calls, zero LLM API calls, and zero real SentenceTransformer model loads.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import faiss
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import document_manager  # noqa: E402
import vector_database  # noqa: E402


class _FakeEmbeddingModel:
    """Deterministic lightweight encoder matching SentenceTransformer.encode()."""

    def __init__(self, dim: int = 4) -> None:
        self.dim = dim

    def encode(self, texts, convert_to_numpy: bool = True, **kwargs):
        del kwargs
        rows = []
        for txt in texts:
            low = str(txt).lower()
            vec = [
                1.0 if ("riemann" in low or "series" in low) else 0.0,
                1.0 if ("topology" in low or "compact" in low) else 0.0,
                1.0 if ("monotone" in low or "sequence" in low) else 0.0,
                0.0,
            ]
            if not any(vec[:3]):
                vec[3] = 1.0
            rows.append(vec[: self.dim])
        arr = np.asarray(rows, dtype=np.float32)
        return arr if convert_to_numpy else arr.tolist()


class Stage6Step3CAtomicVectorIndexTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_root = Path(tempfile.mkdtemp(prefix="vdb_stage6_3c_"))
        self.vec_dir = self.tmp_root / "vector_store"
        vector_database.invalidate_vector_database_cache()

    def tearDown(self) -> None:
        vector_database.invalidate_vector_database_cache()
        shutil.rmtree(self.tmp_root, ignore_errors=True)

    @staticmethod
    def _sample_v1():
        chunks = [
            {"page": 1, "text": "Riemann rearrangement theorem for infinite series."},
            {"page": 2, "text": "Sequential compactness and topology of the real line."},
        ]
        embs = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        return chunks, embs

    @staticmethod
    def _sample_v2():
        chunks = [
            {"page": 1, "text": "Updated monotone sequences chapter."},
            {"page": 2, "text": "Updated topology and compactness chapter."},
            {"page": 3, "text": "Updated Banach fixed point theorem."},
        ]
        embs = np.array(
            [
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        return chunks, embs

    # 1: Successful generation publication and loading
    def test_01_generation_publication_and_loading(self) -> None:
        chunks, embs = self._sample_v1()
        vector_database.save_vector_database(chunks, embs, storage_dir=self.vec_dir)

        manifest_path = self.vec_dir / vector_database.INDEX_MANIFEST_FILENAME
        self.assertTrue(manifest_path.is_file())
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        self.assertEqual(manifest["schema_version"], vector_database.INDEX_MANIFEST_VERSION)
        gen_id = manifest["generation_id"]
        self.assertEqual(manifest["faiss_file"], f"index.{gen_id}.faiss")
        self.assertEqual(manifest["chunks_file"], f"chunks.{gen_id}.json")
        self.assertEqual(manifest["vector_count"], 2)
        self.assertEqual(manifest["vector_dim"], 4)
        self.assertEqual(manifest["chunk_count"], 2)
        self.assertTrue(isinstance(manifest["created_at"], str) and manifest["created_at"].strip())

        self.assertTrue((self.vec_dir / manifest["faiss_file"]).is_file())
        self.assertTrue((self.vec_dir / manifest["chunks_file"]).is_file())
        # Legacy pair is not created for fresh generation publication
        self.assertFalse((self.vec_dir / "index.faiss").exists())
        self.assertFalse((self.vec_dir / "chunks.json").exists())

        loaded_index, loaded_chunks = vector_database.load_vector_database(self.vec_dir)
        self.assertEqual(loaded_index.ntotal, 2)
        self.assertEqual(loaded_index.d, 4)
        self.assertEqual(loaded_chunks, chunks)

    # 2: Save and post-write validation (counts, dims, finite values, chunk schema)
    def test_02_input_and_post_write_validation(self) -> None:
        valid_chunks, valid_embs = self._sample_v1()

        invalid_inputs = [
            ([], valid_embs),
            ([{"page": 1}], np.ones((1, 4), dtype=np.float32)),  # missing text
            ([{"text": "no page"}], np.ones((1, 4), dtype=np.float32)),  # missing page
            ([{"page": "1", "text": "bad page"}], np.ones((1, 4), dtype=np.float32)),
            ([{"page": True, "text": "bool page"}], np.ones((1, 4), dtype=np.float32)),
            ([{"page": 1, "text": ""}], np.ones((1, 4), dtype=np.float32)),
            (valid_chunks, np.ones((3, 4), dtype=np.float32)),  # count mismatch
            (valid_chunks, np.ones((8,), dtype=np.float32)),  # 1D array
            (valid_chunks, np.ones((2, 2, 2), dtype=np.float32)),  # 3D array
            (valid_chunks, np.empty((2, 0), dtype=np.float32)),  # 0 dimension
            (valid_chunks, np.array([[np.nan, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32)),
            (valid_chunks, np.array([[np.inf, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32)),
            (valid_chunks, [["bad", "type", "x", "y"], ["a", "b", "c", "d"]]),
        ]
        for bad_chunks, bad_embs in invalid_inputs:
            with self.assertRaises(ValueError):
                vector_database.save_vector_database(
                    bad_chunks,
                    bad_embs,
                    storage_dir=self.vec_dir / "bad_sub",
                )

        # Simulated post-write verification failure prevents manifest publication
        target_dir = self.vec_dir / "verify_fail"
        with (
            patch(
                "vector_database._reopen_and_validate_generation",
                side_effect=ValueError("reopen verification failed"),
            ),
            self.assertRaises(ValueError),
        ):
            vector_database.save_vector_database(valid_chunks, valid_embs, storage_dir=target_dir)

        self.assertFalse((target_dir / vector_database.INDEX_MANIFEST_FILENAME).exists())
        self.assertEqual(list(target_dir.glob("index.*.faiss")), [])
        self.assertEqual(list(target_dir.glob("chunks.*.json")), [])

    # 3: Existing search functions and build_vector_database preserve contracts
    def test_03_search_and_build_interfaces_preserved(self) -> None:
        fake_model = _FakeEmbeddingModel(dim=4)
        sample_text = (
            "==================== PAGE 1 ====================\n"
            "Riemann rearrangement theorem for infinite series.\n\n"
            "==================== PAGE 2 ====================\n"
            "Topology and compact sets on the real line.\n\n"
            "==================== PAGE 3 ====================\n"
            "Monotone sequence convergence theorem."
        )

        def _fake_embed(chunks):
            return fake_model.encode([c["text"] for c in chunks], convert_to_numpy=True)

        with (
            patch("vector_database.generate_embeddings", side_effect=_fake_embed),
            patch("vector_database.get_embedding_model", return_value=fake_model),
        ):
            build_res = vector_database.build_vector_database(
                sample_text,
                storage_dir=str(self.vec_dir),
            )
            self.assertEqual(build_res["total_chunks"], 3)
            self.assertEqual(build_res["vector_dimensions"], 4)
            self.assertEqual(build_res["storage_dir"], str(self.vec_dir))

            sim = vector_database.search_similar_chunks(
                "Explain Riemann series",
                top_k=2,
                storage_dir=str(self.vec_dir),
            )
            self.assertEqual(len(sim), 2)
            self.assertEqual(sim[0]["page"], 1)
            self.assertAlmostEqual(sim[0]["score"], 1.0, places=4)
            self.assertEqual(set(sim[0].keys()), {"page", "text", "score"})

            div = vector_database.search_diverse_focused_chunks(
                "Explain Riemann and topology",
                concepts=["Riemann", "topology"],
                top_k=2,
                storage_dir=str(self.vec_dir),
            )
            self.assertEqual({item["page"] for item in div}, {1, 2})

            wide = vector_database.search_document_wide_chunks(
                ["Riemann", "topology", "monotone"],
                storage_dir=str(self.vec_dir),
                max_chunks=3,
                min_score=0.0,
            )
            self.assertEqual({item["page"] for item in wide}, {1, 2, 3})

    # 4, 5, 6: Failures during FAISS write, chunks write, or manifest publication preserve old generation
    def test_04_05_06_failures_preserve_previous_generation(self) -> None:
        v1_chunks, v1_embs = self._sample_v1()
        vector_database.save_vector_database(v1_chunks, v1_embs, storage_dir=self.vec_dir)
        manifest_path = self.vec_dir / vector_database.INDEX_MANIFEST_FILENAME
        v1_manifest_raw = manifest_path.read_text(encoding="utf-8")
        v1_gen = json.loads(v1_manifest_raw)["generation_id"]

        v2_chunks, v2_embs = self._sample_v2()

        # 4. Failure writing FAISS generation file
        with (
            patch("vector_database.faiss.write_index", side_effect=OSError("disk full faiss")),
            self.assertRaises(OSError),
        ):
            vector_database.save_vector_database(v2_chunks, v2_embs, storage_dir=self.vec_dir)

        self.assertEqual(manifest_path.read_text(encoding="utf-8"), v1_manifest_raw)
        self.assertEqual(len(list(self.vec_dir.glob("*.tmp"))), 0)
        idx, chk = vector_database.load_vector_database(self.vec_dir)
        self.assertEqual(idx.ntotal, 2)
        self.assertEqual(chk, v1_chunks)

        # 5. Failure writing chunk generation file
        orig_atomic_text = document_manager.atomic_write_text

        def _fail_on_chunks(dest_path, text, **kwargs):
            if str(kwargs.get("require_prefix", "")).startswith("chunks."):
                raise OSError("disk full chunks")
            return orig_atomic_text(dest_path, text, **kwargs)

        with (
            patch("document_manager.atomic_write_text", side_effect=_fail_on_chunks),
            self.assertRaises(OSError),
        ):
            vector_database.save_vector_database(v2_chunks, v2_embs, storage_dir=self.vec_dir)

        self.assertEqual(manifest_path.read_text(encoding="utf-8"), v1_manifest_raw)
        self.assertEqual(
            [p.name for p in self.vec_dir.glob("index.*.faiss")],
            [f"index.{v1_gen}.faiss"],
        )
        idx, chk = vector_database.load_vector_database(self.vec_dir)
        self.assertEqual(idx.ntotal, 2)
        self.assertEqual(chk, v1_chunks)

        # 6. Failure publishing index_manifest.json
        def _fail_on_manifest(dest_path, text, **kwargs):
            if kwargs.get("require_prefix") == vector_database.INDEX_MANIFEST_FILENAME:
                raise PermissionError("manifest replace denied")
            return orig_atomic_text(dest_path, text, **kwargs)

        with (
            patch("document_manager.atomic_write_text", side_effect=_fail_on_manifest),
            self.assertRaises(PermissionError),
        ):
            vector_database.save_vector_database(v2_chunks, v2_embs, storage_dir=self.vec_dir)

        self.assertEqual(manifest_path.read_text(encoding="utf-8"), v1_manifest_raw)
        vector_database.invalidate_vector_database_cache(self.vec_dir)
        idx, chk = vector_database.load_vector_database(self.vec_dir)
        self.assertEqual(idx.ntotal, 2)
        self.assertEqual(chk, v1_chunks)

    # 7, 8, 9, 10: Corrupt manifest, missing files, count mismatch, dimension mismatch rejected
    def test_07_08_09_10_corrupt_missing_and_mismatched_artifacts_rejected(self) -> None:
        v1_chunks, v1_embs = self._sample_v1()
        vector_database.save_vector_database(v1_chunks, v1_embs, storage_dir=self.vec_dir)
        manifest_path = self.vec_dir / vector_database.INDEX_MANIFEST_FILENAME
        valid_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        gen_id = valid_manifest["generation_id"]

        # Warm cache first to confirm load failures invalidate stale cached data
        vector_database.load_vector_database(self.vec_dir)

        # 7a. Corrupt JSON manifest
        manifest_path.write_text("{broken-manifest", encoding="utf-8")
        with self.assertRaises(ValueError):
            vector_database.load_vector_database(self.vec_dir)

        # 7b. Wrong schema_version / non-dict / mismatched chunk_count
        bad_manifests = [
            ["not", "a", "dict"],
            {**valid_manifest, "schema_version": 99},
            {**valid_manifest, "schema_version": True},
            {**valid_manifest, "chunk_count": 999},
            {**valid_manifest, "vector_dim": 0},
            {**valid_manifest, "created_at": ""},
        ]
        for bad_m in bad_manifests:
            manifest_path.write_text(json.dumps(bad_m), encoding="utf-8")
            with self.assertRaises(ValueError):
                vector_database.load_vector_database(self.vec_dir)

        # 9. Count mismatch between FAISS ntotal and manifest/chunks
        manifest_path.write_text(
            json.dumps({**valid_manifest, "vector_count": 5, "chunk_count": 5}),
            encoding="utf-8",
        )
        with self.assertRaises(ValueError):
            vector_database.load_vector_database(self.vec_dir)

        # 10. Dimension mismatch between FAISS index and manifest vector_dim
        manifest_path.write_text(
            json.dumps({**valid_manifest, "vector_dim": 8}),
            encoding="utf-8",
        )
        with self.assertRaises(ValueError):
            vector_database.load_vector_database(self.vec_dir)

        # Restore valid manifest, then delete chunks file -> 8. Missing generation file
        manifest_path.write_text(json.dumps(valid_manifest), encoding="utf-8")
        chunks_file = self.vec_dir / f"chunks.{gen_id}.json"
        chunks_backup = chunks_file.read_text(encoding="utf-8")
        chunks_file.unlink()
        with self.assertRaises(FileNotFoundError):
            vector_database.load_vector_database(self.vec_dir)

        # Restore chunks, delete FAISS file -> 8. Missing FAISS generation file
        chunks_file.write_text(chunks_backup, encoding="utf-8")
        faiss_file = self.vec_dir / f"index.{gen_id}.faiss"
        faiss_file.unlink()
        with self.assertRaises(FileNotFoundError):
            vector_database.load_vector_database(self.vec_dir)

    # 11: Path traversal, unsafe generation filenames, and symlinks rejected
    def test_11_path_traversal_and_unsafe_filenames_rejected(self) -> None:
        v1_chunks, v1_embs = self._sample_v1()
        vector_database.save_vector_database(v1_chunks, v1_embs, storage_dir=self.vec_dir)
        manifest_path = self.vec_dir / vector_database.INDEX_MANIFEST_FILENAME
        valid_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        unsafe_cases = [
            {**valid_manifest, "generation_id": "../escape"},
            {**valid_manifest, "generation_id": "bad/gen"},
            {**valid_manifest, "generation_id": "bad..gen"},
            {**valid_manifest, "faiss_file": "../outside.faiss"},
            {**valid_manifest, "chunks_file": r"..\outside.json"},
            {**valid_manifest, "faiss_file": "sub/index.gen.faiss"},
            {**valid_manifest, "chunks_file": "chunks.othergen.json"},
            {**valid_manifest, "faiss_file": f"index.{valid_manifest['generation_id']}.faiss\x00.bak"},
        ]
        for bad_m in unsafe_cases:
            manifest_path.write_text(json.dumps(bad_m), encoding="utf-8")
            with self.assertRaises(ValueError):
                vector_database.load_vector_database(self.vec_dir)

        # Simulated symlink/junction detection on storage_dir and manifest
        manifest_path.write_text(json.dumps(valid_manifest), encoding="utf-8")
        with (
            patch("document_manager._is_link_or_junction", return_value=True),
            self.assertRaises(document_manager.PDFValidationError),
        ):
            vector_database.load_vector_database(self.vec_dir)

        # Real file symlink test when platform privileges allow creating symlinks
        outside_manifest = self.tmp_root / "outside_manifest.json"
        outside_manifest.write_text(json.dumps(valid_manifest), encoding="utf-8")
        sym_dir = self.tmp_root / "sym_store"
        sym_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.symlink(outside_manifest, sym_dir / vector_database.INDEX_MANIFEST_FILENAME)
        except (OSError, NotImplementedError):
            pass
        else:
            with self.assertRaises(document_manager.PDFValidationError):
                vector_database.load_vector_database(sym_dir)

    # 12: Legacy index.faiss + chunks.json loading without auto-migration or deletion
    def test_12_legacy_pair_supported_without_migration_or_deletion(self) -> None:
        legacy_dir = self.tmp_root / "legacy_store"
        legacy_dir.mkdir(parents=True, exist_ok=True)
        chunks, embs = self._sample_v1()
        norm = embs.copy()
        faiss.normalize_L2(norm)
        idx = faiss.IndexFlatIP(4)
        idx.add(norm)
        faiss.write_index(idx, str(legacy_dir / "index.faiss"))
        (legacy_dir / "chunks.json").write_text(
            json.dumps(chunks, ensure_ascii=False),
            encoding="utf-8",
        )

        loaded_idx, loaded_chunks = vector_database.load_vector_database(legacy_dir)
        self.assertEqual(loaded_idx.ntotal, 2)
        self.assertEqual(loaded_chunks, chunks)

        # Legacy files remain intact and no manifest is auto-created on read
        self.assertTrue((legacy_dir / "index.faiss").is_file())
        self.assertTrue((legacy_dir / "chunks.json").is_file())
        self.assertFalse((legacy_dir / vector_database.INDEX_MANIFEST_FILENAME).exists())

    # 13: Cache invalidation and manifest generation switch never serve stale data
    def test_13_cache_invalidation_and_generation_switch(self) -> None:
        v1_chunks, v1_embs = self._sample_v1()
        vector_database.save_vector_database(v1_chunks, v1_embs, storage_dir=self.vec_dir)
        manifest_path = self.vec_dir / vector_database.INDEX_MANIFEST_FILENAME
        m1_raw = manifest_path.read_text(encoding="utf-8")
        m1 = json.loads(m1_raw)

        # First load caches gen1; second load hits cache without re-reading FAISS
        with patch("vector_database.faiss.read_index", wraps=faiss.read_index) as read_spy:
            idx1, chk1 = vector_database.load_vector_database(self.vec_dir)
            idx1_cached, chk1_cached = vector_database.load_vector_database(self.vec_dir)
            self.assertEqual(read_spy.call_count, 1)
            self.assertIs(idx1, idx1_cached)
            self.assertEqual(chk1, chk1_cached)

        # Publish gen2 -> save_vector_database invalidates cache and preserves gen1 artifacts
        v2_chunks, v2_embs = self._sample_v2()
        vector_database.save_vector_database(v2_chunks, v2_embs, storage_dir=self.vec_dir)
        m2_raw = manifest_path.read_text(encoding="utf-8")
        m2 = json.loads(m2_raw)
        self.assertNotEqual(m1["generation_id"], m2["generation_id"])
        self.assertTrue((self.vec_dir / m1["faiss_file"]).is_file())
        self.assertTrue((self.vec_dir / m1["chunks_file"]).is_file())

        idx2, chk2 = vector_database.load_vector_database(self.vec_dir)
        self.assertEqual(idx2.ntotal, 3)
        self.assertEqual(chk2, v2_chunks)

        # Switching manifest directly on disk WITHOUT calling invalidate must still see gen1
        manifest_path.write_text(m1_raw, encoding="utf-8")
        idx_back, chk_back = vector_database.load_vector_database(self.vec_dir)
        self.assertEqual(idx_back.ntotal, 2)
        self.assertEqual(chk_back, v1_chunks)

        # Explicit invalidation forces fresh disk read
        vector_database.invalidate_vector_database_cache(self.vec_dir)
        with patch("vector_database.faiss.read_index", wraps=faiss.read_index) as read_spy2:
            vector_database.load_vector_database(self.vec_dir)
            self.assertEqual(read_spy2.call_count, 1)

    # 14: Unreferenced incomplete generation artifacts do not affect active manifest generation
    def test_14_unreferenced_incomplete_generation_ignored(self) -> None:
        v1_chunks, v1_embs = self._sample_v1()
        vector_database.save_vector_database(v1_chunks, v1_embs, storage_dir=self.vec_dir)

        # Drop corrupt / partial unreferenced files mimicking a hard mid-build crash
        (self.vec_dir / "index.orphan_crash_999.faiss").write_bytes(b"CORRUPT_PARTIAL_FAISS")
        (self.vec_dir / "chunks.orphan_crash_999.json").write_text("{truncated-json", encoding="utf-8")
        (self.vec_dir / ".index_manifest.abc123.tmp").write_text("{half-written", encoding="utf-8")

        loaded_idx, loaded_chunks = vector_database.load_vector_database(self.vec_dir)
        self.assertEqual(loaded_idx.ntotal, 2)
        self.assertEqual(loaded_chunks, v1_chunks)


if __name__ == "__main__":
    unittest.main(verbosity=2)
