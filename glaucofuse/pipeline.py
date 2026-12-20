"""GlaucoFuse inference: fundus photo, OCT volume and clinical values in, glaucoma probability out.

Preprocessing reproduces the research notebooks exactly:
  fundus   SMDG-style standardisation (crop the camera field of view, pad square, 512 px), then
           F1/F2: PIL bilinear to 384 -> [0,1] -> bilinear (antialias) to the model size -> ImageNet norm
           FBM:   512 px [0,1] -> stage-1 disc U-Net (flip TTA) -> 2x disc box crop at 256 -> stage-2 disc+cup
  OCT      GRU:   centre 64 B-scans, per-slice min-max to uint8, grey->RGB 224 px, ImageNet norm,
                  RETFound-OCT CLS token per slice -> Bi-GRU
           OBM:   volume (B-scans, depth, A-scans) -> (B-scans, A-scans, depth) -> depth 128, z-score -> Vol2Map
                  (2 seeds x mirror TTA) -> 3.46 mm circle around the predicted disc -> sector means
  clinical PAPILA schema (10 columns), median imputation, standardisation, LightGBM leaves -> MLP
  fusion   gated fusion over whichever branches are present; absent ones use learned placeholders
"""
from __future__ import annotations

import io
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from scipy import ndimage

from . import models as M
from .bundle import load_bundle_file, load_retfound_file

FUNDUS_SIZE, CACHE_PX, ROI_OUT = 512, 384, 256
OCT_SEQ, OCT_IMG = 64, 224
CLIN_COLUMNS = ["age", "gender", "dioptre_1", "dioptre_2", "astigmatism", "phakic_pseudophakic",
                "iop", "pachymetry", "axial_length", "eye_side"]
_BOUNDS, _i = [], 0
for _d in M.DIMS:
    _BOUNDS.append((_i, _i + _d)); _i += _d
TOTAL_F = _i


# ============================================================================================
# Input handling
# ============================================================================================
MAX_IMAGE_PIXELS = 40_000_000     # far above any fundus camera; blocks decompression bombs
MAX_IMAGE_SIDE = 4096             # larger photos are downscaled first (pad-to-square memory stays bounded)
MAX_ASPECT = 3.0
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


def read_image(data) -> Image.Image:
    """bytes / path / PIL / ndarray -> RGB PIL image. Raises ValueError on anything undecodable or implausible."""
    try:
        if isinstance(data, Image.Image):
            im = data
        elif isinstance(data, np.ndarray):
            im = Image.fromarray(data.astype(np.uint8))
        elif isinstance(data, (bytes, bytearray)):
            im = Image.open(io.BytesIO(data))
        else:
            im = Image.open(str(data))
        w, h = im.size                                    # header only: checked before decoding
        if w * h > MAX_IMAGE_PIXELS:
            raise ValueError(f"The fundus image is too large ({w} x {h} pixels).")
        im.load()
        im = ImageOps.exif_transpose(im)                  # phone photos: honour the EXIF rotation tag
    except ValueError:
        raise
    except Exception as e:  # noqa: BLE001  (includes PIL's DecompressionBombError)
        raise ValueError(f"Could not read the fundus image ({type(e).__name__}).") from e
    if min(im.size) < 64:
        raise ValueError("The fundus image is too small (need at least 64 x 64 pixels).")
    if max(im.size) / min(im.size) > MAX_ASPECT:
        raise ValueError(f"The fundus image has an implausible shape ({im.size[0]} x {im.size[1]} pixels).")
    if im.mode in ("I;16", "I;16B", "I;16L", "I;16N", "I", "F"):   # 16-bit / float greyscale: rescale, don't clip
        a = np.asarray(im, dtype=np.float64)
        lo, hi = float(np.nanmin(a)), float(np.nanmax(a))
        im = Image.fromarray(((a - lo) / (hi - lo + 1e-12) * 255).clip(0, 255).astype(np.uint8))
    if max(im.size) > MAX_IMAGE_SIDE:
        im = im.copy(); im.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.BILINEAR)
    return im.convert("RGB")


def standardise_fundus(im: Image.Image, autocrop: bool = True, disc_crop: bool = False) -> np.ndarray:
    """SMDG-19 style: crop to the camera field of view, pad to a square, resize to 512 px (uint8 HWC).

    disc_crop=True applies the research "50% canvas" fix for tight optic-disc crops (KEH external test):
    the crop is shrunk into the centre of a black frame so the disc covers a full-fundus-like share.
    """
    a = np.asarray(im, dtype=np.uint8)
    fov = a.max(axis=2) > 15
    xs_any = np.nonzero(fov.any(axis=0))[0]
    already_smdg = a.shape[0] == a.shape[1] and len(xs_any) and (xs_any[-1] - xs_any[0] + 1) >= 0.95 * a.shape[1]
    cropped = False
    if autocrop and not disc_crop and not already_smdg:
        lab, n = ndimage.label(fov)
        if n:
            k = np.argmax(ndimage.sum(fov, lab, range(1, n + 1))) + 1
            ys, xs = np.nonzero(lab == k)
            if len(ys) > 0.05 * fov.size:
                a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]; cropped = True
    h, w = a.shape[:2]
    if h != w:
        s = max(h, w); c = np.zeros((s, s, 3), np.uint8)
        c[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = a; a = c
    out = np.asarray(Image.fromarray(a).resize((FUNDUS_SIZE, FUNDUS_SIZE), Image.BILINEAR), dtype=np.uint8) \
        if a.shape[0] != FUNDUS_SIZE else a
    if cropped:   # SMDG masked raw photos to the field-of-view circle (removes camera notches and rim artefacts)
        yy, xx = np.mgrid[:FUNDUS_SIZE, :FUNDUS_SIZE]; c0 = FUNDUS_SIZE / 2 - 0.5
        f = out.max(axis=2) > 15; xs2 = np.nonzero(f.any(axis=0))[0]
        rad = (xs2[-1] - xs2[0] + 1) / 2 if len(xs2) else FUNDUS_SIZE / 2
        out = out.copy(); out[(yy - c0) ** 2 + (xx - c0) ** 2 > (rad - 1) ** 2] = 0
    if disc_crop:
        k = FUNDUS_SIZE // 2; c = np.zeros_like(out); o = (FUNDUS_SIZE - k) // 2
        c[o:o + k, o:o + k] = np.asarray(Image.fromarray(out).resize((k, k), Image.BILINEAR)); out = c
    return out


def read_oct_volume(data) -> np.ndarray:
    """.npy bytes / path / ndarray -> 3D array (B-scans, depth, A-scans), as in the Maetschke cohort."""
    try:
        if isinstance(data, np.ndarray):
            v = data
        elif isinstance(data, (bytes, bytearray)):
            v = np.load(io.BytesIO(data), allow_pickle=False)
        else:
            v = np.load(str(data), allow_pickle=False)
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"Could not read the OCT volume; upload a 3D .npy array ({type(e).__name__}).") from e
    if v.ndim == 4:
        v = v[..., 0]
    if v.ndim != 3:
        raise ValueError(f"The OCT volume must be 3D (B-scans, depth, A-scans); got shape {tuple(v.shape)}.")
    b, d, a = v.shape   # bounded per axis so padding to 64 B-scans and float copies stay small
    if not (8 <= b <= 256 and 8 <= d <= 1024 and 8 <= a <= 1024 and d * a <= 1024 * 256):
        raise ValueError(f"Unsupported OCT volume shape {tuple(v.shape)}: expected B-scans 8-256, depth and "
                         "A-scans 8-1024 (for example 64 x 128 x 64).")
    if v.dtype.kind not in "iuf":
        raise ValueError(f"Unsupported OCT data type {v.dtype}; use uint8, integer or float values.")
    if not v.dtype.isnative:
        v = v.astype(v.dtype.newbyteorder("="))
    if v.dtype.kind == "f":
        if not np.isfinite(v).all():
            raise ValueError("The OCT volume contains NaN or infinite values.")
        if np.abs(v).max() > 1e6:
            raise ValueError("The OCT volume values are out of range (expected image intensities).")
        v = v.astype(np.float32)
    return v


# ============================================================================================
# Fundus biomarkers (fundus_biomarker_v3, CELL 3 + CELL 6)
# ============================================================================================
def _boxes_from_masks(dm, scale=2.0, min_side=64):
    B, H, W = dm.shape; out = torch.zeros(B, 3, device=dm.device)
    for i in range(B):
        ys, xs = torch.nonzero(dm[i], as_tuple=True)
        if len(ys) == 0:
            out[i] = torch.tensor([H / 2, W / 2, 0.25 * W])
        else:
            y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
            out[i] = torch.stack([(y0 + y1 + 1) / 2, (x0 + x1 + 1) / 2, torch.maximum(y1 - y0 + 1, x1 - x0 + 1) * scale])
    out[:, 2] = out[:, 2].clamp(min=min_side * W / 512)
    return out


def _crop(t, box, out):
    B, C, H, W = t.shape; cy, cx, side = box[:, 0], box[:, 1], box[:, 2]
    th = torch.zeros(B, 2, 3, device=t.device)
    th[:, 0, 0], th[:, 0, 2] = side / W, cx / W * 2 - 1
    th[:, 1, 1], th[:, 1, 2] = side / H, cy / H * 2 - 1
    return F.grid_sample(t, F.affine_grid(th, [B, C, out, out], align_corners=False), mode="bilinear", padding_mode="zeros", align_corners=False)


def _paste(r, box, H, W):
    B, C = r.shape[:2]; cy, cx, side = box[:, 0], box[:, 1], box[:, 2]
    sx, sy = side / W, side / H; th = torch.zeros(B, 2, 3, device=r.device)
    th[:, 0, 0], th[:, 0, 2] = 1 / sx, -(cx / W * 2 - 1) / sx
    th[:, 1, 1], th[:, 1, 2] = 1 / sy, -(cy / H * 2 - 1) / sy
    return F.grid_sample(r, F.affine_grid(th, [B, C, H, W], align_corners=False), mode="bilinear", padding_mode="zeros", align_corners=False)


def _lcc(m):
    lab, n = ndimage.label(m)
    if n == 0:
        return m
    k = np.argmax(ndimage.sum(m, lab, range(1, n + 1))) + 1
    return ndimage.binary_fill_holes(lab == k)


_ANG2 = np.deg2rad(np.arange(0, 360, 2)); _DEG2 = np.rad2deg(_ANG2)
_Q2 = {"S": (_DEG2 >= 45) & (_DEG2 < 135), "I": (_DEG2 >= 225) & (_DEG2 < 315),
       "R": (_DEG2 < 45) | (_DEG2 >= 315), "L": (_DEG2 >= 135) & (_DEG2 < 225)}


def fundus_biomarkers(disc, cup, lat, px):
    """disc/cup bool ROI masks; lat 'OD'/'OS'/None; px = full-image pixels per ROI pixel."""
    cols = M.FBM_COLS + ["disc_area_px", "cup_area_px", "disc_h_px", "disc_w_px"]
    o = dict.fromkeys(cols, np.nan); o["disc_found"] = bool(disc.sum() >= 20); o["cup_found"] = bool(cup.sum() > 0)
    if not o["disc_found"]:
        return o
    ys, xs = np.nonzero(disc); dh, dw = np.ptp(ys) + 1, np.ptp(xs) + 1
    ch = (np.ptp(np.nonzero(cup)[0]) + 1) if cup.any() else 0
    cw = (np.ptp(np.nonzero(cup)[1]) + 1) if cup.any() else 0
    o.update(vcdr=ch / dh, hcdr=cw / dw, acdr=cup.sum() / disc.sum(), disc_area_px=disc.sum() * px * px,
             cup_area_px=cup.sum() * px * px, disc_h_px=dh * px, disc_w_px=dw * px)
    cy, cx = ys.mean(), xs.mean(); r = np.arange(0, max(disc.shape), 0.5)
    Y = np.rint(cy - np.outer(np.sin(_ANG2), r)).astype(int); X = np.rint(cx + np.outer(np.cos(_ANG2), r)).astype(int)
    inb = (Y >= 0) & (Y < disc.shape[0]) & (X >= 0) & (X < disc.shape[1])
    Yc, Xc = Y.clip(0, disc.shape[0] - 1), X.clip(0, disc.shape[1] - 1)
    rd = np.where(disc[Yc, Xc] & inb, r, 0).max(1); rcup = np.where(cup[Yc, Xc] & inb, r, 0).max(1)
    rim = np.clip(rd - rcup, 0, None) / ((dh + dw) / 2)
    o["rdr"] = float(rim.min()); o["rim_S"] = float(rim[_Q2["S"]].mean()); o["rim_I"] = float(rim[_Q2["I"]].mean())
    if lat in ("OD", "OS"):
        nas, tem = ("R", "L") if lat == "OD" else ("L", "R")
        o["rim_N"], o["rim_T"] = float(rim[_Q2[nas]].mean()), float(rim[_Q2[tem]].mean())
        o["isnt_obeyed"] = float(o["rim_I"] >= o["rim_S"] >= o["rim_N"] >= o["rim_T"])
    return o


# ============================================================================================
# OCT RNFL biomarkers (oct_rnflt_biomarker, CELL 6; orientation rules from rnflt_manifest.json)
# ============================================================================================
_ANG1 = np.deg2rad(np.arange(0, 360, 1.0))
_Q1 = {"R": (_ANG1 < np.deg2rad(45)) | (_ANG1 >= np.deg2rad(315)), "U": (_ANG1 >= np.deg2rad(45)) & (_ANG1 < np.deg2rad(135)),
       "L": (_ANG1 >= np.deg2rad(135)) & (_ANG1 < np.deg2rad(225)), "D": (_ANG1 >= np.deg2rad(225)) & (_ANG1 < np.deg2rad(315))}
CIRCLE_R_PX = 1.73 / (6.0 / M.VOL_GRID)
SUPERIOR, INFERIOR, OD_TEMPORAL = "U", "D", "L"


def _disc_centre(dmask):
    lab, n = ndimage.label(dmask > 0.5)
    if n == 0:
        return (M.VOL_GRID / 2 - 0.5, M.VOL_GRID / 2 - 0.5), False
    k = np.argmax(ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))) + 1
    return ndimage.center_of_mass(lab == k), True


def rnfl_biomarkers(tmap, dprob, eye=None):
    (cy, cx), ok = _disc_centre(dprob)
    ys, xs = cy - CIRCLE_R_PX * np.sin(_ANG1), cx + CIRCLE_R_PX * np.cos(_ANG1)
    prof = ndimage.map_coordinates(tmap, [ys, xs], order=1, mode="nearest")
    inside = (ys >= 0) & (ys <= M.VOL_GRID - 1) & (xs >= 0) & (xs <= M.VOL_GRID - 1)
    prof = np.where(inside, prof, np.nan)
    q = {k: np.nanmean(prof[m]) for k, m in _Q1.items()}
    sec = [np.nanmean(np.roll(prof, -i * 30 + 15)[:30]) for i in range(12)]
    up, dn = np.nan_to_num(prof[:180], nan=-1), np.nan_to_num(prof[180:], nan=-1)
    lean = np.cos(_ANG1[np.argmax(up)]) + np.cos(_ANG1[180 + np.argmax(dn)])
    eye_src = "given"
    if eye not in ("OD", "OS"):
        eye = "OD" if (lean < 0) == (OD_TEMPORAL == "L") else "OS"; eye_src = "inferred from RNFL hump lean"
    tl = (OD_TEMPORAL == "L") if eye == "OD" else (OD_TEMPORAL != "L")
    o = {"rnfl_global": float(np.nanmean(prof)), "rnfl_S": float(q[SUPERIOR]), "rnfl_I": float(q[INFERIOR]),
         "rnfl_T": float(q["L"] if tl else q["R"]), "rnfl_N": float(q["R"] if tl else q["L"]),
         "rnfl_SI_min": float(np.nanmin(np.array(sec)[[2, 3, 4, 8, 9, 10]]))}
    o["SI_asym"] = abs(o["rnfl_S"] - o["rnfl_I"])
    o.update(eye=eye, eye_source=eye_src, disc_found=bool(ok), disc_cy=float(cy), disc_cx=float(cx),
             coverage=float(np.isfinite(prof).mean()), sectors=[float(s) for s in sec])
    return o


# ============================================================================================
# The model
# ============================================================================================
@dataclass
class Result:
    probability: float
    label: str
    threshold: float
    branches_used: list
    gates: dict
    branch_probs: dict
    fundus_biomarkers: dict | None = None
    oct_biomarkers: dict | None = None
    clinical_imputed: list | None = None
    warnings: list = field(default_factory=list)
    timings_ms: dict = field(default_factory=dict)
    overlay: np.ndarray | None = None        # fundus with disc (green) / cup (blue) contours
    rnfl_map: np.ndarray | None = None       # predicted 64 x 64 thickness map (um)
    rnfl_disc: np.ndarray | None = None


class GlaucoFuse:
    """Loads the single GlaucoFuse bundle (+ RETFound-OCT backbone) and runs any subset of inputs."""

    def __init__(self, bundle_path, retfound_path=None, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        b = load_bundle_file(bundle_path)
        self.meta = b["meta"]
        dev = self.device

        def mk(m, sd):
            m.load_state_dict(sd, strict=True); return m.to(dev).eval()

        self.f1 = mk(M.build_f1(), b["f1"]); self.f2 = mk(M.build_f2(), b["f2"])
        self.seg1 = mk(M.UNetR34(1), b["seg1"]); self.seg2 = mk(M.UNetR34(2), b["seg2"])
        self.vol2map = [mk(M.Vol2Map(), sd) for sd in b["vol2map"]]
        self.gru = mk(M.GRUClassifier(), b["oct_gru"])
        c = b["clin"]
        self.clin_net = mk(M.ClinicalEmbeddingNet(int(c["n_trees"]), M.CLIN_NUM_LEAVES, int(c["raw_dim"])), b["clin_net"])
        self.clin = {k: (v.numpy() if torch.is_tensor(v) else v) for k, v in c.items()}
        import lightgbm as lgb
        self.gbm = lgb.Booster(model_str=c["lgbm_model"])
        self.fbm_sc = {k: v.numpy() for k, v in b["fbm_scaler"].items()}
        self.obm_sc = {k: v.numpy() for k, v in b["obm_scaler"].items()}
        self.fusion = mk(M.GatedFusion(), b["fusion"])
        self.threshold = float(self.meta.get("threshold", 0.5))
        self.retfound = None
        if retfound_path is not None:
            vit = M.build_retfound_oct()
            vit.load_state_dict(load_retfound_file(retfound_path), strict=True)
            self.retfound = vit.to(dev).eval()

    def to(self, device) -> "GlaucoFuse":
        """A copy whose networks live on `device` (LightGBM and scalers are shared, they run on CPU)."""
        import copy
        new = copy.copy(self); new.device = torch.device(device)
        for name in ("f1", "f2", "seg1", "seg2", "gru", "clin_net", "fusion", "retfound"):
            m = getattr(self, name)
            setattr(new, name, None if m is None else copy.deepcopy(m).to(new.device).eval())
        new.vol2map = [copy.deepcopy(m).to(new.device).eval() for m in self.vol2map]
        return new

    # ---------------------------------------------------------------- fundus branches
    @torch.no_grad()
    def _fundus_deep(self, img512):
        im = Image.fromarray(img512)
        u8 = np.asarray(im.resize((CACHE_PX, CACHE_PX), Image.BILINEAR), dtype=np.uint8)
        x = torch.from_numpy(u8[None]).to(self.device).permute(0, 3, 1, 2).float().div_(255.0)
        out = {}
        for name, net, size in (("F1", self.f1, 384), ("F2", self.f2, 299)):
            xi = x if x.shape[-1] == size else F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False, antialias=x.shape[-1] > size)
            xi = (xi - M.IMNET_MEAN.to(xi.device)) / M.IMNET_STD.to(xi.device)
            lo, fe = net(xi)
            out[name] = (fe.float().cpu().numpy()[0], float(F.softmax(lo.float(), 1)[0, 1]))
        return out

    @torch.no_grad()
    def _segment(self, img512):
        x = torch.from_numpy(np.ascontiguousarray(img512[None])).to(self.device).permute(0, 3, 1, 2).float() / 255

        def tta(m, t):
            return (torch.sigmoid(m(t).float()) + torch.sigmoid(m(t.flip(3)).float()).flip(3)) / 2

        p1 = tta(self.seg1, x)[:, 0]; d1 = (p1 > 0.5).cpu().numpy()
        d1[0] = _lcc(d1[0]); found = d1[0].sum() > 0
        box = _boxes_from_masks(torch.from_numpy(d1).to(self.device))
        if not found:
            yx = torch.nonzero(p1[0] == p1[0].max())[0].float() + 0.5; box[0, :2] = yx; box[0, 2] = 0.25 * FUNDUS_SIZE
        p2 = tta(self.seg2, _crop(x, box, ROI_OUT)); r = (p2 > 0.5).cpu().numpy()
        rd = _lcc(r[0, 0]); rc = _lcc(r[0, 1] & rd) if (r[0, 1] & rd).any() else np.zeros_like(rd)
        full = _paste(torch.from_numpy(np.stack([rd, rc])[None]).float().to(self.device), box, FUNDUS_SIZE, FUNDUS_SIZE).cpu().numpy()[0] > 0.5
        return rd, rc, box.cpu().numpy()[0], full[0], full[1], bool(found)

    # ---------------------------------------------------------------- OCT branches
    @torch.no_grad()
    def _oct_features(self, vol):
        T = vol.shape[0]
        if T >= OCT_SEQ:
            s = T // 2 - OCT_SEQ // 2; v = vol[s:s + OCT_SEQ]
        else:
            v = np.concatenate([vol, np.zeros((OCT_SEQ - T, *vol.shape[1:]), vol.dtype)], 0)
        v = v.astype(np.float32)
        mn = v.min(axis=(1, 2), keepdims=True); mx = v.max(axis=(1, 2), keepdims=True)
        q = ((v - mn) / (mx - mn + 1e-6) * 255).astype(np.uint8)
        x = torch.from_numpy(q).to(self.device).float().div_(255).unsqueeze(1)
        x = F.interpolate(x, size=(OCT_IMG, OCT_IMG), mode="bilinear", align_corners=False, antialias=True).repeat(1, 3, 1, 1)
        x = (x - M.IMNET_MEAN.to(x.device)) / M.IMNET_STD.to(x.device)
        cls = []
        for s in range(0, len(x), 16):
            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda"):
                tok = self.retfound(x[s:s + 16])
            cls.append(tok[:, 0, :].float())
        seq = torch.cat(cls)[None]
        lo, f = self.gru(seq)
        return f.cpu().numpy()[0], float(F.softmax(lo, 1)[0, 1])

    @torch.no_grad()
    def _rnfl_map(self, vol):
        v = np.moveaxis(vol, 1, 2)                                     # (B-scans, A-scans, depth)
        x = torch.as_tensor(np.ascontiguousarray(v[None]), device=self.device).float().permute(0, 3, 1, 2).unsqueeze(1)
        x = F.interpolate(x, size=(M.VOL_DEPTH, M.VOL_GRID, M.VOL_GRID), mode="trilinear", align_corners=False)
        x = (x - x.mean((2, 3, 4), keepdim=True)) / (x.std((2, 3, 4), keepdim=True) + 1e-6)
        acc_t, acc_d = 0, 0
        for m in self.vol2map:
            for flip in (False, True):
                xi = x.flip(-1) if flip else x
                pt, pdl = m(xi); pt, pd_ = pt.float(), torch.sigmoid(pdl.float())
                if flip:
                    pt, pd_ = pt.flip(-1), pd_.flip(-1)
                acc_t = acc_t + pt; acc_d = acc_d + pd_
        k = 2 * len(self.vol2map)
        return (acc_t / k).cpu().numpy()[0], (acc_d / k).cpu().numpy()[0]

    # ---------------------------------------------------------------- clinical branch
    @torch.no_grad()
    def _clinical(self, values: dict):
        x = np.array([[np.nan if values.get(c) is None else float(values[c]) for c in CLIN_COLUMNS]], np.float64)
        imputed = [c for c, v in zip(CLIN_COLUMNS, x[0]) if not np.isfinite(v)]
        x = np.where(np.isfinite(x), x, self.clin["imp_median"][None])
        xs = ((x - self.clin["sc_mean"][None]) / self.clin["sc_scale"][None]).astype(np.float32)
        leaves = self.gbm.predict(xs, pred_leaf=True).astype(np.int64).reshape(1, -1)
        f, lo = self.clin_net(torch.tensor(leaves, device=self.device), torch.tensor(xs, device=self.device))
        return f.cpu().numpy()[0], float(F.softmax(lo.float(), 1)[0, 1]), imputed

    @staticmethod
    def _scale_bm(raw, sc):
        r = np.where(np.isfinite(raw), raw, sc["median"])
        return np.clip((r - sc["mean"]) / sc["scale"], -6, 6).astype(np.float32)

    # ---------------------------------------------------------------- public API
    def predict(self, fundus=None, oct_volume=None, clinical: dict | None = None, eye: str | None = None,
                disc_crop: bool = False, use_biomarkers: bool = True) -> Result:
        t_all = time.perf_counter(); tm = {}; warn = []
        X = np.zeros(TOTAL_F, np.float32); mask = np.zeros(M.N_MOD, np.float32)
        own, fbm_out, obm_out, overlay, tmap, dmap, imputed = {}, None, None, None, None, None, None
        eye = eye if eye in ("OD", "OS") else None

        def put(i, vec):
            s, e = _BOUNDS[i]; X[s:e] = vec; mask[i] = 1

        if fundus is not None:
            t = time.perf_counter()
            img = standardise_fundus(read_image(fundus), disc_crop=disc_crop)
            deep = self._fundus_deep(img)
            put(0, deep["F1"][0]); put(1, deep["F2"][0]); own["F1"], own["F2"] = deep["F1"][1], deep["F2"][1]
            tm["fundus_encoders"] = (time.perf_counter() - t) * 1000
            t = time.perf_counter()
            rd, rc, box, fd, fc, found = self._segment(img)
            lat, lsrc = eye, "given"
            if lat is None:
                cx = box[1]
                if abs(cx - FUNDUS_SIZE / 2) > 0.1 * FUNDUS_SIZE:
                    lat, lsrc = ("OD" if cx > FUNDUS_SIZE / 2 else "OS"), "inferred from disc position"
                else:
                    lsrc = "unknown (rim N/T and ISNT imputed)"
            fbm_out = fundus_biomarkers(rd, rc, lat, box[2] / ROI_OUT)
            fbm_out.update(laterality=lat, laterality_source=lsrc)
            disc_area_frac = fbm_out["disc_area_px"] / FUNDUS_SIZE ** 2 if fbm_out["disc_found"] else np.nan
            fbm_out["qc_ok"] = bool(fbm_out["disc_found"] and 0.002 <= disc_area_frac <= 0.08)
            if not found:
                warn.append("The disc segmenter found no clear optic disc; biomarkers come from the most disc-like region.")
            if not fbm_out["qc_ok"]:
                warn.append("Optic disc size is outside the expected range (image may be a disc crop, low quality or not a fundus photo).")
            if use_biomarkers:   # as in training: always on for fundus rows, missing values median-imputed
                raw = np.array([fbm_out[c] for c in M.FBM_COLS], np.float64)
                put(4, self._scale_bm(raw, self.fbm_sc))
            overlay = _draw_overlay(img, fd, fc)
            tm["disc_cup_segmentation"] = (time.perf_counter() - t) * 1000

        if oct_volume is not None:
            vol = read_oct_volume(oct_volume)
            if self.retfound is None:
                warn.append("RETFound-OCT backbone not loaded; the deep OCT branch was skipped.")
            else:
                t = time.perf_counter(); f, p = self._oct_features(vol); put(2, f); own["OCT"] = p
                tm["oct_retfound_gru"] = (time.perf_counter() - t) * 1000
            t = time.perf_counter(); tmap, dmap = self._rnfl_map(vol)
            obm_out = rnfl_biomarkers(tmap, dmap, eye)
            if use_biomarkers:
                put(5, self._scale_bm(np.array([obm_out[c] for c in M.OBM_COLS], np.float64), self.obm_sc))
            tm["oct_rnfl_vol2map"] = (time.perf_counter() - t) * 1000
            if vol.shape != (64, 128, 64):
                warn.append(f"OCT volume shape {tuple(vol.shape)} differs from the training cohort (64, 128, 64); results are less reliable.")

        if clinical:
            vals = dict(clinical)
            if eye is not None and vals.get("eye_side") is None:
                vals["eye_side"] = 1.0 if eye == "OD" else 0.0
            if any(vals.get(c) is not None for c in CLIN_COLUMNS if c != "eye_side"):
                t = time.perf_counter(); f, p, imputed = self._clinical(vals); put(3, f); own["CLIN"] = p
                tm["clinical"] = (time.perf_counter() - t) * 1000
                if len(imputed) > 5:
                    warn.append(f"{len(imputed)} of 10 clinical values were missing and imputed with training medians.")

        if mask.sum() == 0:
            raise ValueError("Provide at least one input: a fundus photo, an OCT volume or clinical values.")
        if mask[[0, 1, 4]].any() and mask[[2, 5]].any():
            warn.append("Fundus and OCT were given together. The model was trained on unpaired cohorts, so same-patient "
                        "fundus + OCT fusion is untested (see the paper's limitations).")

        t = time.perf_counter()
        with torch.no_grad():
            xb = torch.from_numpy(X[None]).to(self.device); mb = torch.from_numpy(mask[None]).to(self.device)
            lo, g = self.fusion(*[xb[:, s:e] for s, e in _BOUNDS], mb)
            prob = float(F.softmax(lo.float(), -1)[0, 1]); g = g.cpu().numpy()[0]
        tm["fusion"] = (time.perf_counter() - t) * 1000
        tm["total"] = (time.perf_counter() - t_all) * 1000
        used = [n for n, m in zip(M.MOD_NAMES, mask) if m]
        return Result(probability=prob, label="Glaucoma suspected" if prob >= self.threshold else "No glaucoma detected",
                      threshold=self.threshold, branches_used=used,
                      gates={n: float(v) for n, v, m in zip(M.MOD_NAMES, g, mask) if m},
                      branch_probs=own, fundus_biomarkers=fbm_out, oct_biomarkers=obm_out, clinical_imputed=imputed,
                      warnings=warn, timings_ms={k: round(v, 1) for k, v in tm.items()},
                      overlay=overlay, rnfl_map=tmap, rnfl_disc=dmap)


def _draw_overlay(img, disc, cup):
    out = img.copy()
    for m, col in ((disc, (40, 220, 90)), (cup, (60, 140, 255))):
        if m.any():
            edge = m & ~ndimage.binary_erosion(m, iterations=2)
            out[edge] = col
    return out


def load_default(weights_dir: str | Path, device=None) -> GlaucoFuse:
    d = Path(weights_dir)
    rf = d / "retfound_oct_encoder_fp16.pt"
    return GlaucoFuse(d / "glaucofuse_v2.3.pt", rf if rf.exists() else None, device=device)
