from types import SimpleNamespace

import numpy as np

from train.experiments.final_hybrid.residual_diagnostics import (
    bilinear_gfs_to_wrf,
    grouped_diagnostics,
    quantile_labels,
)
from train.experiments.final_hybrid.chronological_blend import (
    apply_weights,
    fit_regularized_weights,
)


def test_bilinear_geographic_sampler_matches_linear_field_and_zero_padding():
    static = SimpleNamespace(
        gfs_lats=np.asarray((2.0, 1.0, 0.0)),
        gfs_lons=np.asarray((0.0, 1.0, 2.0)),
        wrf_lats=np.asarray((2.0, 1.5, 1.0, 0.0, -0.5)),
        wrf_lons=np.asarray((0.0, 0.5, 1.0, 2.0)),
    )
    rr, cc = np.meshgrid(np.arange(3), np.arange(3), indexing="ij")
    field = 2.0 * rr + 3.0 * cc

    sampled, inside = bilinear_gfs_to_wrf(field, static)

    expected_rows = np.asarray((0.0, 0.5, 1.0, 2.0))
    expected_cols = np.asarray((0.0, 0.5, 1.0, 2.0))
    assert np.allclose(sampled[:4], 2 * expected_rows[:, None] + 3 * expected_cols[None, :])
    assert inside[:4].all()
    assert not inside[4].any()
    assert np.allclose(sampled[4], 0.5 * (2 * 2 + 3 * expected_cols))


def test_quantile_bins_use_training_reference_and_are_reproducible():
    reference = np.arange(100, dtype=np.float64)
    values = np.asarray((0.0, 24.0, 49.0, 74.0, 99.0))

    labels_a, names_a, edges_a = quantile_labels(values, reference, "wind")
    labels_b, names_b, edges_b = quantile_labels(values, reference, "wind")

    assert np.array_equal(labels_a, labels_b)
    assert names_a == names_b
    assert edges_a == edges_b
    assert len(names_a) == 5


def test_grouped_diagnostics_counts_only_official_times_and_reports_small_groups():
    truth = np.zeros((4, 2, 2, 4), dtype=np.float32)
    f15 = np.full_like(truth, 2.0)
    h03 = np.full_like(truth, 1.0)
    times = np.asarray(("2024010100", "2024010101", "2024010102", "2024010103"))
    groups = {"terrain": np.broadcast_to(np.asarray([[0, 0], [1, 1]]), (4, 2, 2))}

    rows = grouped_diagnostics(f15, h03, truth, times, groups)

    assert len(rows) == 8
    assert {row["n"] for row in rows} == {4}
    assert all(not row["adequate_n"] for row in rows)
    assert all(row["favored"] == "H03" for row in rows)


def test_regularized_chronological_weights_are_convex_and_shrunk_to_f15():
    times = np.asarray(("2024010100", "2024010101", "2024010103", "2024010104"))
    f15 = np.zeros((4, 1, 1, 4), dtype=np.float32)
    h03 = np.full_like(f15, 2.0)
    truth = np.full_like(f15, 1.0)

    weights = fit_regularized_weights(f15, h03, truth, times, multiplier=4.0)
    mixed = apply_weights(f15, h03, weights)

    assert all(0.0 <= weights[v]["h03_weight"] <= 1.0 for v in ("RH", "T", "U", "V"))
    assert all(np.isclose(weights[v]["h03_weight"], 0.1) for v in ("RH", "T", "U", "V"))
    assert np.allclose(mixed, 0.2)
    assert all(weights[v]["training_n"] == 2 for v in ("RH", "T", "U", "V"))
    assert all(weights[v]["training_start"] == "2024010100" for v in ("RH", "T", "U", "V"))
    assert all(weights[v]["training_end"] == "2024010103" for v in ("RH", "T", "U", "V"))
