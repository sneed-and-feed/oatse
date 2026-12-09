"""Tests for oatse row-tiled O(B*N^2) tropical_min_plus_matmul and
negative-cycle preservation/detection in tropical_kleene_closure (CC0-1.0).
"""

from __future__ import annotations

import tracemalloc

import numpy as np
import pytest
import torch

from oatse.engine import tropical_kleene_closure, tropical_min_plus_matmul


class TestTiledTropicalMatmul:
    """Verify exact equivalence across tile sizes and bounded O(B*N^2) peak memory."""

    def test_numpy_and_torch_tiled_exact_parity_with_reference(self):
        rng = np.random.default_rng(7)
        A = rng.uniform(-2.0, 10.0, size=(73, 41))
        B = rng.uniform(-1.0, 8.0, size=(41, 59))
        # Inject infinities and exact ties
        A[A > 8.5] = np.inf
        B[B > 7.0] = np.inf
        A[5, 3] = 1.0
        B[3, 7] = 2.0
        A[5, 9] = 1.5
        B[9, 7] = 1.5

        # Reference unchunked computation (tile_rows >= M)
        c_ref, w_ref = tropical_min_plus_matmul(A, B, return_witness=True, tile_rows=100)
        for tile_sz in (1, 7, 16, 32):
            c_tiled, w_tiled = tropical_min_plus_matmul(A, B, return_witness=True, tile_rows=tile_sz)
            assert np.array_equal(c_tiled, c_ref)
            assert np.array_equal(w_tiled, w_ref)

        # Torch Tensor parity across tile sizes
        tA = torch.tensor(A, dtype=torch.float64)
        tB = torch.tensor(B, dtype=torch.float64)
        tc_ref, tw_ref = tropical_min_plus_matmul(tA, tB, return_witness=True, tile_rows=100)
        assert np.array_equal(tc_ref.numpy(), c_ref)
        assert np.array_equal(tw_ref.numpy(), w_ref)
        for tile_sz in (1, 13, 32):
            tc_t, tw_t = tropical_min_plus_matmul(tA, tB, return_witness=True, tile_rows=tile_sz)
            assert torch.equal(tc_t, tc_ref)
            assert torch.equal(tw_t, tw_ref)

    def test_peak_memory_bounded_by_tile_rows_not_n_cubed(self):
        """For N=160, full 3D float64 tensor would allocate 160^3 * 8 = 32.8 MB.
        With tile_rows=8, peak allocation stays well below 8 MB."""
        rng = np.random.default_rng(99)
        N = 160
        A = rng.uniform(0.0, 5.0, size=(N, N))
        B = rng.uniform(0.0, 5.0, size=(N, N))

        tracemalloc.start()
        tracemalloc.reset_peak()
        out = tropical_min_plus_matmul(A, B, return_witness=False, tile_rows=8)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        assert out.shape == (N, N)
        # Full O(N^3) tensor alone would be 32.77 MB; tiled peak must be far smaller (< 10 MB)
        assert peak_bytes < 10 * 1024 * 1024, f"Peak memory {peak_bytes / (1024*1024):.2f} MB exceeded O(B*N^2) bound"

    def test_invalid_tile_rows_raises(self):
        A = np.zeros((4, 4))
        with pytest.raises(ValueError, match="tile_rows"):
            tropical_min_plus_matmul(A, A, tile_rows=0)


class TestKleeneNegativeCycleDetection:
    """Verify preserve_negative_cycles and check_negative_cycles without breaking defaults."""

    def test_three_node_negative_cycle_detected_and_preserved(self):
        # 3-node arbitrage cycle: 0 -> 1 (-1.0), 1 -> 2 (-1.0), 2 -> 0 (+0.5) => cycle weight -1.5
        W = np.array(
            [
                [0.0, -1.0, np.inf],
                [np.inf, 0.0, -1.0],
                [0.5, np.inf, 0.0],
            ],
            dtype=np.float64,
        )

        # Backwards-compatible default still pins diagonal to 0.0
        star_default = tropical_kleene_closure(W)
        assert np.all(np.diag(star_default) == 0.0)

        # preserve_negative_cycles=True exposes exact negative diagonal & cycle routing
        star_neg, hop_neg = tropical_kleene_closure(
            W, return_routing=True, preserve_negative_cycles=True
        )
        assert np.all(np.diag(star_neg) < -1.0)
        assert hop_neg[0, 0] == 1
        assert hop_neg[1, 1] == 2
        assert hop_neg[2, 2] == 0

        # check_negative_cycles=True raises loudly
        with pytest.raises(ValueError, match="Negative-weight cycle detected"):
            tropical_kleene_closure(W, check_negative_cycles=True)

    def test_bounded_hop_negative_cycle_and_negative_self_loop(self):
        # 4-node graph with a 2-hop negative cycle between nodes 1 <-> 2 (-0.6)
        W = np.full((4, 4), np.inf, dtype=np.float64)
        np.fill_diagonal(W, 0.0)
        W[0, 1] = 1.0
        W[1, 2] = -1.0
        W[2, 1] = 0.4
        W[2, 3] = 2.0

        # Bounded max_steps=2 catches the 2-hop negative cycle
        star_2, hop_2 = tropical_kleene_closure(
            W, max_steps=2, return_routing=True, preserve_negative_cycles=True
        )
        assert star_2[0, 0] == 0.0
        assert star_2[3, 3] == 0.0
        assert np.isclose(star_2[1, 1], -0.6)
        assert np.isclose(star_2[2, 2], -0.6)
        assert hop_2[1, 1] == 2
        assert hop_2[2, 2] == 1

        with pytest.raises(ValueError, match="Negative-weight cycle detected"):
            tropical_kleene_closure(W, max_steps=2, check_negative_cycles=True)

        # Negative self-loop
        W_self = np.array([[-0.25, 1.0], [2.0, 0.0]], dtype=np.float64)
        star_s = tropical_kleene_closure(W_self, preserve_negative_cycles=True)
        assert star_s[0, 0] < -0.2
        with pytest.raises(ValueError, match="Negative-weight cycle detected"):
            tropical_kleene_closure(W_self, check_negative_cycles=True)

    def test_positive_weight_graph_passes_check_negative_cycles(self):
        W = np.array(
            [
                [0.0, 2.0, 9.0],
                [np.inf, 0.0, 3.0],
                [4.0, np.inf, 0.0],
            ],
            dtype=np.float64,
        )
        star, hop = tropical_kleene_closure(
            W, return_routing=True, check_negative_cycles=True, preserve_negative_cycles=True
        )
        assert np.all(np.diag(star) == 0.0)
        assert np.isclose(star[0, 2], 5.0)
        assert hop[0, 2] == 1
