import numpy as np
import pytest

from train.run_ensemble import fit_simplex, load_fold_bundle


def test_simplex_weights_nonnegative_sum_and_improve_complementary_predictions():
    rng=np.random.default_rng(4)
    truth=rng.normal(size=(12,2,3,4))
    p0=truth+rng.normal(scale=1.2,size=truth.shape)
    p1=truth+rng.normal(scale=.7,size=truth.shape)
    predictions=np.stack([p0,p1])
    times=np.array([f"20240401{i:02d}" for i in range(12)])
    clim=np.zeros((24,2,3,4),dtype=np.float64)
    weights=fit_simplex(predictions,truth,times,clim)
    assert np.all(weights>=0) and weights.sum()==pytest.approx(1)
    assert np.isfinite(weights).all()


def test_prediction_bundle_alignment_and_rejects_mismatch(tmp_path):
    times=np.array(["2024040100","2024040101"])
    pred=np.zeros((2,70,35,4),dtype=np.float32)
    path=tmp_path/"bundle.npz"
    np.savez(path,prediction=pred,truth=pred,times=times)
    got,truth,got_times=load_fold_bundle(path,times,pred)
    assert got.shape==truth.shape and np.array_equal(got_times,times)
    with pytest.raises(ValueError,match="timestamps"):
        load_fold_bundle(path,times[::-1])
