"""Real-weight tests; skipped unless GLAUCOFUSE_WEIGHTS points at the bundle folder."""
import os
from pathlib import Path
import pytest

W = os.getenv("GLAUCOFUSE_WEIGHTS")
pytestmark = pytest.mark.skipif(not W, reason="GLAUCOFUSE_WEIGHTS not set")
S = Path(__file__).resolve().parent.parent / "samples"


@pytest.fixture(scope="module")
def gf():
    from glaucofuse.pipeline import load_default
    return load_default(W, device="cpu")


def test_fundus_samples(gf):
    g = gf.predict(fundus=next(S.glob("fundus_glaucoma_*.png")), eye="OD")
    n = gf.predict(fundus=next(S.glob("fundus_normal_*.png")), eye="OD")
    assert g.probability > 0.5 > n.probability
    assert g.branches_used == ["F1", "F2", "FBM"] and g.fundus_biomarkers["disc_found"]


def test_clinical_only(gf):
    r = gf.predict(clinical={"age": 70, "iop": 24, "pachymetry": 520})
    assert r.branches_used == ["CLIN"] and 0 <= r.probability <= 1 and len(r.clinical_imputed) == 7


def test_empty_rejected(gf):
    with pytest.raises(ValueError):
        gf.predict()
