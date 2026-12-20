"""Offline tests: shapes, masks and preprocessing, with randomly initialised networks (no weights needed)."""
import io
import numpy as np
import pytest
import torch
from PIL import Image

from glaucofuse import models as M
from glaucofuse import pipeline as P


def test_fusion_any_subset():
    m = M.GatedFusion().eval()
    feats = [torch.randn(3, d) for d in M.DIMS]
    for pattern in ([1, 1, 0, 0, 1, 0], [0, 0, 1, 0, 0, 1], [0, 0, 0, 1, 0, 0], [1, 1, 1, 1, 1, 1]):
        mask = torch.tensor([pattern] * 3, dtype=torch.float32)
        lo, g = m(*feats, mask)
        assert lo.shape == (3, 2) and g.shape == (3, M.N_MOD)
        assert torch.all(g[:, torch.tensor(pattern) == 0] == 0), "absent branches must get zero gate"


def test_absent_branch_ignores_values():
    m = M.GatedFusion().eval(); mask = torch.tensor([[1, 1, 0, 0, 1, 0]], dtype=torch.float32)
    f = [torch.randn(1, d) for d in M.DIMS]; f2 = list(f); f2[2] = torch.randn(1, M.DIMS[2]) * 100
    assert torch.allclose(m(*f, mask)[0], m(*f2, mask)[0]), "an absent OCT slot must not change the output"


@pytest.mark.parametrize("builder,size,dim", [(M.build_f1, 384, 512), (M.build_f2, 299, 2048)])
def test_fundus_encoders(builder, size, dim):
    lo, fe = builder().eval()(torch.rand(1, 3, size, size))
    assert lo.shape == (1, 2) and fe.shape == (1, dim)


def test_segmenter_and_vol2map():
    assert M.UNetR34(2).eval()(torch.rand(1, 3, 256, 256)).shape == (1, 2, 256, 256)
    t, d = M.Vol2Map().eval()(torch.randn(1, 1, 128, 64, 64))
    assert t.shape == d.shape == (1, 64, 64) and (t >= 0).all()


def test_gru_and_clinical():
    lo, f = M.GRUClassifier().eval()(torch.randn(2, 64, 1024)); assert f.shape == (2, 256)
    net = M.ClinicalEmbeddingNet(60, 8, 10).eval()
    f, lo = net(torch.randint(0, 8, (2, 60)), torch.randn(2, 10)); assert f.shape == (2, 64)


def test_standardise_fundus_shapes():
    a = np.zeros((300, 400, 3), np.uint8); a[20:280, 60:340] = 120
    out = P.standardise_fundus(Image.fromarray(a))
    assert out.shape == (512, 512, 3) and out.dtype == np.uint8
    crop = P.standardise_fundus(Image.fromarray(a), disc_crop=True)
    assert crop[:100].max() == 0, "disc-crop canvas must leave a black border"


def test_smdg_images_untouched():
    a = (np.random.default_rng(0).random((512, 512, 3)) * 200 + 30).astype(np.uint8); a[:40] = 0; a[-40:] = 0
    assert np.array_equal(P.standardise_fundus(Image.fromarray(a)), a), "SMDG-format images must pass through unchanged"


def test_bad_inputs():
    with pytest.raises(ValueError):
        P.read_image(b"not an image")
    with pytest.raises(ValueError):
        P.read_oct_volume(np.zeros((10, 10)))
    buf = io.BytesIO(); np.save(buf, np.zeros((64, 128, 64), np.uint8))
    assert P.read_oct_volume(buf.getvalue()).shape == (64, 128, 64)


def test_fundus_biomarkers_geometry():
    yy, xx = np.mgrid[:256, :256]
    disc = (yy - 128) ** 2 + (xx - 128) ** 2 < 60 ** 2; cup = (yy - 128) ** 2 + (xx - 128) ** 2 < 30 ** 2
    o = P.fundus_biomarkers(disc, cup, "OD", 1.0)
    assert abs(o["vcdr"] - 0.5) < 0.03 and abs(o["acdr"] - 0.25) < 0.02 and o["isnt_obeyed"] in (0.0, 1.0)


def test_rnfl_biomarkers_ring():
    yy, xx = np.mgrid[:64, :64]; tmap = np.full((64, 64), 100.0, np.float32)
    disc = ((yy - 32) ** 2 + (xx - 32) ** 2 < 36).astype(np.float32)
    o = P.rnfl_biomarkers(tmap, disc, "OD")
    assert abs(o["rnfl_global"] - 100) < 1e-3 and o["SI_asym"] < 1e-3 and o["disc_found"]


def test_parse_number_empty_means_unknown():
    import pytest
    from app.guard import parse_number
    assert parse_number(None, "IOP") is None and parse_number("", "IOP") is None and parse_number("  ", "Age") is None
    assert parse_number("17", "IOP") == 17.0 and parse_number("23,86", "Axial length") == 23.86
    assert parse_number(-0.5, "Cylinder") == -0.5
    for bad, name in (("abc", "IOP"), ("0", "IOP"), ("900", "Central corneal thickness"), ("181", "Axis")):
        with pytest.raises(ValueError):
            parse_number(bad, name)


def test_client_ip_ignores_spoofed_first_hop():
    from types import SimpleNamespace
    from app.guard import client_ip
    req = SimpleNamespace(headers={"x-forwarded-for": "6.6.6.6, 203.0.113.7"}, client=SimpleNamespace(host="10.0.0.1"))
    assert client_ip(req) == "203.0.113.7"
    assert client_ip(SimpleNamespace(headers={}, client=SimpleNamespace(host="198.51.100.2"))) == "198.51.100.2"


def test_input_guards():
    import io
    import pytest
    from PIL import Image
    from glaucofuse.pipeline import read_image, read_oct_volume
    with pytest.raises(ValueError):
        read_image(Image.new("RGB", (64, 12000)))                     # pad-to-square memory bomb
    big = Image.new("RGB", (6000, 4000)); assert max(read_image(big).size) == 4096
    g16 = Image.fromarray((np.random.rand(128, 128) * 65535).astype(np.uint16))
    assert (np.asarray(read_image(g16)) == 255).mean() < 0.01        # 16-bit is rescaled, not clipped
    buf = io.BytesIO(); ex = Image.Exif(); ex[0x0112] = 3
    x = np.zeros((400, 600, 3), np.uint8); x[:, 90:110] = 255; Image.fromarray(x).save(buf, "JPEG", exif=ex)
    assert np.argmax(np.asarray(read_image(buf.getvalue()))[..., 0].mean(0)) > 450   # EXIF rotation applied
    for bad in (np.zeros((8, 8, 1048576), np.uint8), np.zeros((64, 128, 64), np.complex64),
                np.full((64, 128, 64), 1e38), np.zeros((300, 128, 64), np.uint8)):
        with pytest.raises(ValueError):
            read_oct_volume(bad)
    assert read_oct_volume(np.zeros((64, 128, 64), ">f4")).dtype == np.float32
