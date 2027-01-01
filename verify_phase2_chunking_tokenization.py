import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import text_processor
import vector_database


class _DeterministicFakeEmb:
    """Fast deterministic unit-norm embedding mock for offline Phase 2 tests."""

    def __init__(self, dim: int = 32, seed: int = 42):
        self.dim = dim
        self.seed = seed

    def encode(self, texts, convert_to_numpy=True, **kwargs):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_idx, txt in enumerate(texts):
            rng = np.random.default_rng(self.seed + (abs(hash(txt)) % 100000))
            out[row_idx] = rng.normal(size=self.dim).astype(np.float32)
        return out


class Phase2ChunkingTokenizationTests(unittest.TestCase):
    def setUp(self):
        vector_database.invalidate_vector_database_cache()

    def tearDown(self):
        vector_database.invalidate_vector_database_cache()

    def test_01_large_table_split_repeats_headers_and_preserves_rows(self):
        rows = [
            f"| svc-{i:02d} | HTTP/2 | timeout_{i}=150ms | active |"
            for i in range(1, 35)
        ]
        doc = (
            "========== PAGE 1 ==========\n"
            "## Service Inventory\n\n"
            "| Service | Protocol | Timeout | Status |\n"
            "| --- | --- | --- | --- |\n"
            + "\n".join(rows)
        )
        chunks = text_processor.create_chunks(doc, chunk_size=75, overlap=20)
        table_chunks = [c for c in chunks if c["content_type"] == "table"]

        self.assertGreaterEqual(len(table_chunks), 3)
        seen_rows = []
        for tc in table_chunks:
            self.assertEqual(tc["page"], 1)
            self.assertEqual(tc["section_heading"], "Service Inventory")
            self.assertIn("| Service | Protocol | Timeout | Status |", tc["text"])
            self.assertIn("| --- | --- | --- | --- |", tc["text"])
            for ln in tc["text"].splitlines():
                if ln.startswith("| svc-"):
                    # Verify every data row stayed intact with all 4 columns
                    self.assertTrue(ln.endswith("| active |"))
                    seen_rows.append(ln)

        self.assertEqual(len(seen_rows), 34)

    def test_02_paragraph_boundaries_and_sentences_preserved(self):
        text = (
            "========== PAGE 2 ==========\n"
            "First paragraph introduces client configuration using v1.2.3 (e.g. TLS 1.3 and HTTP/2).\n"
            "It finishes cleanly before the break.\n\n"
            "Second paragraph covers backup scheduling.\n"
            "Each snapshot completes asynchronously without blocking writes.\n\n"
            "1. Initialize control plane node.\n"
            "2. Register worker endpoints.\n"
            "3. Verify replica heartbeats."
        )
        chunks = text_processor.create_chunks(text, chunk_size=120, overlap=20)
        self.assertGreaterEqual(len(chunks), 1)
        joined = "\n\n".join(c["text"] for c in chunks)
        self.assertIn("using v1.2.3 (e.g. TLS 1.3 and HTTP/2).", joined)
        self.assertIn("Second paragraph covers backup scheduling.", joined)
        self.assertIn("1. Initialize control plane node.", joined)
        self.assertIn("2. Register worker endpoints.", joined)
        self.assertIn("3. Verify replica heartbeats.", joined)
        # Numbered list items must not be misclassified as headings
        list_chunks = [c for c in chunks if "1. Initialize control plane node." in c["text"]]
        self.assertNotEqual(list_chunks[0]["section_heading"], "1. Initialize control plane node")

    def test_03_headings_stay_attached_and_populate_section_heading_metadata(self):
        p1_words = " ".join(f"alpha{i}." for i in range(65))
        p2_words = " ".join(f"beta{i}." for i in range(55))
        p3_words = " ".join(f"gamma{i}." for i in range(50))
        doc = (
            "========== PAGE 1 ==========\n"
            "# Overview\n\n"
            f"{p1_words}\n\n"
            "## 2.1 Tokenization Strategy\n\n"
            f"{p2_words}\n\n"
            "========== PAGE 2 ==========\n"
            f"{p3_words}\n"
        )
        chunks = text_processor.create_chunks(doc, chunk_size=80, overlap=15)
        self.assertGreaterEqual(len(chunks), 3)

        # Heading must never sit orphaned as a heading-only chunk before its content
        for c in chunks[:-1]:
            self.assertNotEqual(c["content_type"], "heading")
            self.assertFalse(c["text"].strip().endswith("## 2.1 Tokenization Strategy"))

        tok_chunks = [c for c in chunks if "beta0." in c["text"]]
        self.assertEqual(len(tok_chunks), 1)
        self.assertEqual(tok_chunks[0]["section_heading"], "2.1 Tokenization Strategy")
        self.assertTrue(tok_chunks[0]["text"].startswith("## 2.1 Tokenization Strategy"))

        # Continuation on Page 2 retains active section heading
        page2_chunks = [c for c in chunks if c["page"] == 2]
        self.assertGreaterEqual(len(page2_chunks), 1)
        self.assertEqual(page2_chunks[0]["section_heading"], "2.1 Tokenization Strategy")

    def test_04_code_blocks_and_technical_identifiers_tokenization_and_retrieval(self):
        doc = (
            "========== PAGE 1 ==========\n"
            "### CLI Reference\n\n"
            "```bash\n"
            "sync-agent --lease-seconds 45 -k SHA-256 --proto HTTP/2\n"
            "```\n\n"
            "See Section 4.1 for getUserAuthToken and custom_shard_rebalancer_v2 in release v1.2.3.\n"
            "Don't forget it's required on user's workstation."
        )
        chunks = text_processor.create_chunks(doc, chunk_size=180, overlap=40)
        code_chunks = [c for c in chunks if "sync-agent --lease-seconds" in c["text"]]
        self.assertEqual(len(code_chunks), 1)
        self.assertEqual(code_chunks[0]["content_type"], "mixed")

        tokens = set(vector_database._tokenize_lexical(code_chunks[0]["text"]))
        for expected in (
            "--lease-seconds",
            "-k",
            "k",
            "sha-256",
            "http/2",
            "4.1",
            "getuserauthtoken",
            "get",
            "user",
            "auth",
            "token",
            "custom_shard_rebalancer_v2",
            "v1.2.3",
            "1.2.3",
        ):
            self.assertIn(expected, tokens, f"Missing expected token: {expected}")

        # English contractions must not create dangling 's / 't single-letter tokens
        self.assertNotIn("t", tokens)
        self.assertNotIn("s", tokens)

        _, idents, _ = vector_database._extract_query_terms(
            "Check --lease-seconds SHA-256 v1.2.3 HTTP/2 4.1 getUserAuthToken custom_shard_rebalancer_v2"
        )
        for ident in (
            "--lease-seconds",
            "sha-256",
            "v1.2.3",
            "http/2",
            "4.1",
            "getuserauthtoken",
            "custom_shard_rebalancer_v2",
        ):
            self.assertIn(ident, idents, f"Missing expected identifier: {ident}")

    def test_05_math_expressions_symbols_and_single_char_tokens(self):
        doc = (
            "========== PAGE 3 ==========\n"
            "## Complexity Bounds\n\n"
            "$$\n"
            "L(θ) = ∑_{i=1}^{n} (y_i - f(x_i))^2 + λ ≤ ε\n"
            "$$\n\n"
            "Running time stays O(n) for sparsity parameter k across dimensions x and y."
        )
        chunks = text_processor.create_chunks(doc, chunk_size=180, overlap=40)
        self.assertEqual(len(chunks), 1)
        self.assertIn("∑_{i=1}^{n}", chunks[0]["text"])
        tokens = set(vector_database._tokenize_lexical(chunks[0]["text"]))
        for tok in ("∑", "≤", "θ", "λ", "ε", "k", "n", "x", "y", "o"):
            self.assertIn(tok, tokens, f"Missing math/single-char token: {tok}")
        self.assertNotIn("a", tokens)

        # Standalone pure-math block gets content_type == "math"
        math_only = (
            "========== PAGE 1 ==========\n"
            "\\begin{equation}\n"
            "E = mc^2 + ∑ x_i\n"
            "\\end{equation}"
        )
        math_chunks = text_processor.create_chunks(math_only, chunk_size=180, overlap=40)
        self.assertEqual(math_chunks[0]["content_type"], "math")

    def test_06_ocr_boilerplate_cleaning_and_printed_page_detection(self):
        raw = (
            "========== PAGE 4 ==========\n"
            "PAGE NUMBER: 4\n\n"
            "[PRINTED TEXT]\n"
            "- iv -\n\n"
            "Executive Summary\n\n"
            "Annual audit findings show 99.95% uptime.\n\n"
            "[HANDWRITTEN CONTENT]\n"
            "None\n\n"
            "[MATHEMATICAL EXPRESSIONS]\n"
            "None\n"
            "========== PAGE 5 ==========\n"
            "PAGE NUMBER: 5\n\n"
            "[PRINTED TEXT]\n"
            "Revenue Forecast\n\n"
            "Projected growth reaches 14%.\n"
            "Copyright 2026\n\n"
            "[MATHEMATICAL EXPRESSIONS]\n"
            "R = P * (1 + r)^t\n"
            "Page 1\n"
        )
        pages = text_processor.extract_pages(raw)
        self.assertEqual(len(pages), 2)
        self.assertNotIn("PAGE NUMBER:", pages[0]["text"])
        self.assertNotIn("[PRINTED TEXT]", pages[0]["text"])
        self.assertNotIn("[HANDWRITTEN CONTENT]", pages[0]["text"])
        self.assertNotIn("[MATHEMATICAL EXPRESSIONS]", pages[0]["text"])
        self.assertIn("Annual audit findings show 99.95% uptime.", pages[0]["text"])
        # Real math under [MATHEMATICAL EXPRESSIONS] must be preserved!
        self.assertIn("R = P * (1 + r)^t", pages[1]["text"])

        chunks = text_processor.create_chunks(raw)
        p4 = [c for c in chunks if c["page"] == 4][0]
        p5 = [c for c in chunks if c["page"] == 5][0]
        self.assertEqual(p4.get("printed_page"), "iv")
        self.assertEqual(p5.get("printed_page"), "1")

        # Copyright year 2026 alone on a footer must not become printed_page="2026"
        year_doc = (
            "========== PAGE 6 ==========\n"
            "Overview\n\n"
            "Details of annual operations.\n\n"
            "2026\n"
        )
        year_chunks = text_processor.create_chunks(year_doc)
        self.assertIsNone(year_chunks[0].get("printed_page"))

    def test_07_chunk_metadata_survives_save_load_and_cache_invalidation(self):
        raw = (
            "========== PAGE 7 ==========\n"
            "## Network Policy\n\n"
            "| Rule | Port | Action |\n"
            "| --- | --- | --- |\n"
            "| allow_tls | 443 | ACCEPT |\n\n"
            "Page 3\n"
        )
        chunks = text_processor.create_chunks(raw)
        self.assertEqual(chunks[0]["page"], 7)
        self.assertEqual(chunks[0]["chunk_index"], 0)
        self.assertEqual(chunks[0]["section_heading"], "Network Policy")
        self.assertIn("printed_page", chunks[0])
        self.assertEqual(chunks[0]["printed_page"], "3")

        tmp = Path(tempfile.mkdtemp(prefix="phase2_meta_"))
        try:
            embs = _DeterministicFakeEmb(dim=16).encode([c["text"] for c in chunks])
            vector_database.save_vector_database(chunks, embs, storage_dir=str(tmp))

            # Warm cached load
            _, warm_chunks = vector_database.load_vector_database(str(tmp))
            self.assertEqual(warm_chunks, chunks)

            # Cold disk load after cache invalidation
            vector_database.invalidate_vector_database_cache(str(tmp))
            _, cold_chunks = vector_database.load_vector_database(str(tmp))
            self.assertEqual(cold_chunks, chunks)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_08_hybrid_scoring_preserves_semantic_paraphrases_over_weak_decoys(self):
        # Pure semantic paraphrase (dense=0.80, lex=0.0) must beat weak keyword decoy (dense=0.22, lex=0.40)
        paraphrase_score = vector_database._blend_hybrid_score(0.80, 0.0, use_lexical=True)
        weak_decoy_score = vector_database._blend_hybrid_score(0.22, 0.40, use_lexical=True)
        self.assertGreater(paraphrase_score, 0.65)
        self.assertGreater(paraphrase_score, weak_decoy_score + 0.25)

        # Strong lexical + moderate dense beats slightly higher dense generic chunk
        exact_tech_score = vector_database._blend_hybrid_score(0.45, 0.85, use_lexical=True)
        generic_score = vector_database._blend_hybrid_score(0.52, 0.08, use_lexical=True)
        self.assertGreater(exact_tech_score, generic_score)

        # Rare exact identifier rescue beats medium-low noise
        rare_rescue = vector_database._blend_hybrid_score(0.10, 0.95, use_lexical=True)
        noise_score = vector_database._blend_hybrid_score(0.35, 0.0, use_lexical=True)
        self.assertGreater(rare_rescue, noise_score)

        # Exact dense match (>= 0.995) remains capped <= 1.0
        self.assertAlmostEqual(
            vector_database._blend_hybrid_score(0.998, 0.0, use_lexical=True),
            0.998,
            places=3,
        )

    def test_09_rare_identifier_found_in_large_corpus_beyond_top_200(self):
        chunks = [
            {
                "page": (i // 3) + 1,
                "chunk_index": i,
                "section_heading": "Cluster Architecture",
                "content_type": "prose",
                "text": (
                    f"Cluster node {i} periodically exchanges heartbeat frames and checks "
                    "distributed quorum state before rotating epoch tokens."
                ),
            }
            for i in range(520)
        ]
        target_idx = 460
        chunks[target_idx]["text"] = (
            "Emergency failover invokes custom_shard_rebalancer_v2 with --lease-seconds 90 "
            "over HTTP/2 verified by SHA-256 checksums."
        )

        # Construct realistic embeddings where decoys have moderate cosine (~0.41, top-200 saturated)
        # while target_idx sits at rank 520/520 in FAISS (cosine ~0.05), outside top-200 dense hits.
        dim = 16
        embs = np.zeros((len(chunks), dim), dtype=np.float32)
        embs[:, 0] = 0.40
        embs[:, 1] = 0.90
        embs[target_idx, 0] = 0.05
        embs[target_idx, 1] = 0.0
        embs[target_idx, 2] = 0.99

        query_vec = np.zeros((1, dim), dtype=np.float32)
        query_vec[0, 0] = 1.0

        tmp = Path(tempfile.mkdtemp(prefix="phase2_rare_"))
        try:
            vector_database.save_vector_database(chunks, embs, storage_dir=str(tmp))

            class _FixedQueryEmb:
                def encode(self, texts, convert_to_numpy=True, **kwargs):
                    return np.repeat(query_vec, len(texts), axis=0)

            with mock.patch("vector_database.get_embedding_model", return_value=_FixedQueryEmb()):
                hits = vector_database.search_similar_chunks(
                    "How does custom_shard_rebalancer_v2 use --lease-seconds over HTTP/2 and SHA-256?",
                    top_k=3,
                    storage_dir=str(tmp),
                )
                multi_hits = vector_database.search_diverse_focused_chunks(
                    "Compare custom_shard_rebalancer_v2 and HTTP/2 failover",
                    concepts=["custom_shard_rebalancer_v2", "HTTP/2"],
                    top_k=4,
                    storage_dir=str(tmp),
                )

            self.assertTrue(
                any("custom_shard_rebalancer_v2" in h["text"] for h in hits),
                f"Rare identifier missed in single search: {hits}",
            )
            self.assertTrue(
                any("custom_shard_rebalancer_v2" in h["text"] for h in multi_hits),
                f"Rare identifier missed in multi-concept search: {multi_hits}",
            )
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_10_large_corpus_caches_tokenization_across_queries(self):
        chunks = [
            {
                "page": (i // 3) + 1,
                "chunk_index": i,
                "section_heading": f"Section {i // 30}",
                "content_type": "prose",
                "text": (
                    f"Subsystem {i} monitors latency metrics, queue depth, and v1.2.3 health checks."
                ),
            }
            for i in range(600)
        ]
        embs = _DeterministicFakeEmb(dim=16).encode([c["text"] for c in chunks])
        tmp = Path(tempfile.mkdtemp(prefix="phase2_cache_"))
        try:
            vector_database.save_vector_database(chunks, embs, storage_dir=str(tmp))

            tok_calls = 0
            orig_tok = vector_database._tokenize_lexical

            def _counting_tokenize(text, *, keep_identifiers=True):
                nonlocal tok_calls
                tok_calls += 1
                return orig_tok(text, keep_identifiers=keep_identifiers)

            with (
                mock.patch("vector_database.get_embedding_model", return_value=_DeterministicFakeEmb(dim=16)),
                mock.patch("vector_database._tokenize_lexical", side_effect=_counting_tokenize),
            ):
                # Warmup query builds corpus lexical cache once (600 chunks)
                vector_database.search_similar_chunks("queue depth latency", top_k=4, storage_dir=str(tmp))
                warmup_calls = tok_calls
                self.assertGreaterEqual(warmup_calls, 600)

                # Subsequent searches must not re-tokenize the 600-chunk corpus
                tok_calls = 0
                vector_database.search_similar_chunks("v1.2.3 health checks", top_k=4, storage_dir=str(tmp))
                vector_database.search_diverse_focused_chunks(
                    "Compare latency metrics and queue depth across v1.2.3",
                    concepts=["latency metrics", "queue depth", "v1.2.3"],
                    top_k=5,
                    storage_dir=str(tmp),
                )
                self.assertEqual(tok_calls, 0, f"Unexpected corpus re-tokenization calls: {tok_calls}")

                # Cache invalidation clears both vector and lexical caches
                vector_database.invalidate_vector_database_cache(str(tmp))
                vector_database.search_similar_chunks("queue depth", top_k=4, storage_dir=str(tmp))
                self.assertGreaterEqual(tok_calls, 600)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
