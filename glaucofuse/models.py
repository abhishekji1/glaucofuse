"""Every network used by GlaucoFuse v2.3, in one module.

The classes are copied verbatim (layer for layer, same attribute names) from the research
notebooks so the trained state dicts load with strict=True:

  F1   G4_FLAIR_SwinT              fundus_comparison_v4 / grand_fusion-2.3   -> 512-d
  F2   OptD_InceptionV3_CAM_CBAM   fundus_comparison_v4 / grand_fusion-2.3   -> 2048-d
  OCT  RETFound-OCT ViT-L/16 (frozen, CLS per B-scan) + Bi-GRU             -> 256-d
  CLIN LightGBM leaf embedding + MLP (ClinicalEmbeddingNet)                -> 64-d
  FBM  UNetR34 two-stage optic disc / cup segmenter -> 9 rim biomarkers   (fundus_biomarker_v3)
  OBM  Vol2Map 3D->2D RNFL thickness model -> 7 RNFL biomarkers            (oct_rnflt_biomarker)
  HEAD GatedFusion over the 6 branches with availability masks            (grand_fusion-2.3)

No pretrained weights are downloaded here: every module is built empty and filled from the
GlaucoFuse bundle (see glaucofuse/bundle.py).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

# Fusion layout (grand_fusion-2.3, CELL 1)
MOD_NAMES = ["F1", "F2", "OCT", "CLIN", "FBM", "OBM"]
FBM_COLS = ["vcdr", "hcdr", "acdr", "rdr", "rim_I", "rim_S", "rim_N", "rim_T", "isnt_obeyed"]
OBM_COLS = ["rnfl_global", "rnfl_S", "rnfl_I", "rnfl_N", "rnfl_T", "rnfl_SI_min", "SI_asym"]
DIMS = [512, 2048, 256, 64, len(FBM_COLS), len(OBM_COLS)]
N_MOD = len(DIMS)
PROJ_DIM, LEAF_EMB_DIM = 128, 6
CLIN_NUM_LEAVES = 8


# --------------------------------------------------------------------------------------------
# F1: FLAIR ResNet-50 vision encoder + Swin-T hybrid (G4)
# --------------------------------------------------------------------------------------------
class FlairProjectionLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(2048, 512, bias=False)

    def forward(self, x):
        x = x / x.norm(dim=-1, keepdim=True)
        x = self.projection(x)
        return x / x.norm(dim=-1, keepdim=True)


class FlairVisionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = models.resnet50(weights=None)
        self.model.fc = nn.Identity()
        self.projection_head_vision = FlairProjectionLayer()

    def forward(self, x):
        return self.projection_head_vision(self.model(x))


class FlairBackbone(nn.Module):
    """Takes ImageNet-normalised input, feeds FLAIR the [0,1] image it was pre-trained on."""

    def __init__(self, vision):
        super().__init__()
        self.vision = vision

    def forward(self, x):
        x01 = (x * IMNET_STD.to(x.device) + IMNET_MEAN.to(x.device)).clamp(0, 1)
        return self.vision(x01)


class SwinHybrid(nn.Module):
    """G-series head: backbone feature + Swin-T pooled feature -> 512-d -> 2 logits."""

    def __init__(self, backbone, bb_dim, swin_size=None, nc=2):
        super().__init__()
        self.bb, self.swin_size = backbone, swin_size
        self.sw = models.swin_t(weights=None)
        self.sp = nn.AdaptiveAvgPool2d((1, 1))
        self.ff = nn.Sequential(nn.Linear(bb_dim + 768, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.3))
        self.clf = nn.Linear(512, nc)

    def forward(self, x):
        f = self.bb(x)
        xs = x if self.swin_size is None or x.shape[-1] == self.swin_size else \
            F.interpolate(x, size=(self.swin_size, self.swin_size), mode="bilinear", align_corners=False, antialias=True)
        s = self.sp(self.sw.norm(self.sw.features(xs)).permute(0, 3, 1, 2)).flatten(1)
        feat = self.ff(torch.cat([f, s], dim=1))
        return self.clf(feat), feat


def build_f1() -> SwinHybrid:
    return SwinHybrid(FlairBackbone(FlairVisionModel()), 512, swin_size=224)


# --------------------------------------------------------------------------------------------
# F2: InceptionV3 + triplet channel attention + spatial attention + CBAM (OptD)
# --------------------------------------------------------------------------------------------
class TripletChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.fc1 = nn.Linear(channels, channels // reduction)
        self.fc2 = nn.Linear(channels // reduction, channels)
        self.cb2 = nn.Conv2d(1, 1, 1)
        self.cb3 = nn.Conv2d(1, 1, 1)
        self.w1 = nn.Parameter(torch.tensor(1.))
        self.w2 = nn.Parameter(torch.tensor(1.))
        self.w3 = nn.Parameter(torch.tensor(1.))

    def forward(self, x):
        b, c, h, w = x.size()
        se = torch.sigmoid(self.fc2(F.relu(self.fc1(x.view(b, c, -1).mean(2))))).view(b, c, 1, 1)
        b1 = x * se
        m2 = x.mean(2, keepdim=True).permute(0, 2, 1, 3)
        b2 = x * torch.sigmoid(self.cb2(m2)).permute(0, 2, 1, 3)
        m3 = x.mean(3, keepdim=True).permute(0, 3, 1, 2)
        b3 = x * torch.sigmoid(self.cb3(m3)).permute(0, 2, 3, 1)
        return self.w1 * b1 + self.w2 * b2 + self.w3 * b3


class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.c = nn.Conv2d(1, 1, 1)

    def forward(self, x):
        return x * torch.sigmoid(self.c(x.mean(1, keepdim=True)))


class CBAMoptD(nn.Module):
    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(nn.Conv2d(channels, channels // reduction, 1, bias=False), nn.ReLU(),
                                nn.Conv2d(channels // reduction, channels, 1, bias=False))
        pad = (kernel_size - 1) // 2
        self.sp_conv = nn.Conv2d(2, 1, kernel_size, padding=pad, bias=False)

    def forward(self, x):
        ca = torch.sigmoid(self.fc(self.avg_pool(x)) + self.fc(self.max_pool(x)))
        x = x * ca
        sp = torch.cat([x.mean(1, keepdim=True), x.max(1, keepdim=True).values], dim=1)
        return x * torch.sigmoid(self.sp_conv(sp))


def _inc_seq(inc):
    return nn.Sequential(
        inc.Conv2d_1a_3x3, inc.Conv2d_2a_3x3, inc.Conv2d_2b_3x3,
        inc.maxpool1, inc.Conv2d_3b_1x1, inc.Conv2d_4a_3x3, inc.maxpool2,
        inc.Mixed_5b, inc.Mixed_5c, inc.Mixed_5d,
        inc.Mixed_6a, inc.Mixed_6b, inc.Mixed_6c, inc.Mixed_6d, inc.Mixed_6e,
        inc.Mixed_7a, inc.Mixed_7b, inc.Mixed_7c)


class InceptionV3CamCbamoptD(nn.Module):
    def __init__(self, nc: int = 2):
        super().__init__()
        inc = models.inception_v3(weights=None, aux_logits=True, init_weights=False)
        inc.aux_logits = False
        self.feats = _inc_seq(inc)
        self.tcab = TripletChannelAttention(2048)
        self.sab = SpatialAttention()
        self.cbam = CBAMoptD(2048)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.clf = nn.Linear(2048, nc)

    def forward(self, x):
        x = self.cbam(self.sab(self.tcab(self.feats(x))))
        feat = self.pool(x).flatten(1)
        return self.clf(feat), feat


def build_f2() -> InceptionV3CamCbamoptD:
    return InceptionV3CamCbamoptD()


# --------------------------------------------------------------------------------------------
# FBM: two-stage U-Net (ResNet-34 encoder) optic disc / cup segmenter
# --------------------------------------------------------------------------------------------
class _Dec(nn.Module):
    def __init__(s, cin, cskip, cout):
        super().__init__()
        s.conv = nn.Sequential(nn.Conv2d(cin + cskip, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                               nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    def forward(s, x, skip=None):
        if skip is None:
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        else:
            x = torch.cat([F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False), skip], 1)
        return s.conv(x)


class UNetR34(nn.Module):
    """U-Net with a ResNet-34 encoder. Input RGB in [0,1]; output logits at input size."""

    def __init__(s, n_out):
        super().__init__()
        r = models.resnet34(weights=None)
        s.stem, s.pool = nn.Sequential(r.conv1, r.bn1, r.relu), r.maxpool
        s.l1, s.l2, s.l3, s.l4 = r.layer1, r.layer2, r.layer3, r.layer4
        s.d4, s.d3, s.d2, s.d1, s.d0 = _Dec(512, 256, 256), _Dec(256, 128, 128), _Dec(128, 64, 64), _Dec(64, 64, 32), _Dec(32, 0, 16)
        s.head = nn.Conv2d(16, n_out, 1)
        s.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        s.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(s, x):
        x0 = s.stem((x - s.mean) / s.std); x1 = s.l1(s.pool(x0)); x2 = s.l2(x1); x3 = s.l3(x2); x4 = s.l4(x3)
        return s.head(s.d0(s.d1(s.d2(s.d3(s.d4(x4, x3), x2), x1), x0)))


# --------------------------------------------------------------------------------------------
# OBM: Vol2Map (3D depth encoder -> 2D U-Net -> RNFL thickness map + disc mask)
# --------------------------------------------------------------------------------------------
VOL_GRID, VOL_DEPTH = 64, 128


def _cbr3(ci, co, stride=(1, 1, 1)):
    return nn.Sequential(nn.Conv3d(ci, co, 3, stride=stride, padding=1, bias=False), nn.BatchNorm3d(co), nn.ReLU(inplace=True))


def _cbr2(ci, co):
    return nn.Sequential(nn.Conv2d(ci, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True),
                         nn.Conv2d(co, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True))


class Vol2Map(nn.Module):
    """Input (B,1,D=128,64,64). Output: thickness map in um (B,64,64) and disc logit (B,64,64)."""

    def __init__(s, c3=(16, 24, 32, 48, 64), c2=(128, 192, 256)):
        super().__init__()
        L = [_cbr3(1, c3[0])] + [_cbr3(c3[i], c3[i + 1], (2, 1, 1)) for i in range(4)]
        s.enc3 = nn.Sequential(*L)
        s.fold = nn.Conv2d(c3[-1] * (VOL_DEPTH // 16), c2[0], 1)
        s.e1, s.e2, s.e3 = _cbr2(c2[0], c2[0]), _cbr2(c2[0], c2[1]), _cbr2(c2[1], c2[2])
        s.d2, s.d1 = _cbr2(c2[2] + c2[1], c2[1]), _cbr2(c2[1] + c2[0], c2[0])
        s.head = nn.Conv2d(c2[0], 2, 1)

    def forward(s, x):
        f = s.enc3(x); B, C, D, H, W = f.shape; f = s.fold(f.reshape(B, C * D, H, W))
        e1 = s.e1(f); e2 = s.e2(F.max_pool2d(e1, 2)); e3 = s.e3(F.max_pool2d(e2, 2))
        d2 = s.d2(torch.cat([F.interpolate(e3, scale_factor=2, mode="bilinear", align_corners=False), e2], 1))
        d1 = s.d1(torch.cat([F.interpolate(d2, scale_factor=2, mode="bilinear", align_corners=False), e1], 1))
        o = s.head(d1)
        return F.softplus(o[:, 0]) * 100.0, o[:, 1]


# --------------------------------------------------------------------------------------------
# OCT: RETFound-OCT backbone (built empty; weights from the bundle) + Bi-GRU head
# --------------------------------------------------------------------------------------------
def build_retfound_oct():
    import timm
    return timm.create_model("vit_large_patch16_224", pretrained=False, num_classes=0, global_pool="", drop_path_rate=0.0)


class GRUClassifier(nn.Module):
    def __init__(self, nc=2):
        super().__init__()
        self.gru1 = nn.GRU(1024, 256, batch_first=True, bidirectional=True); self.d1 = nn.Dropout(0.3)
        self.gru2 = nn.GRU(512, 128, batch_first=True, bidirectional=True); self.d2 = nn.Dropout(0.3)
        self.pool = nn.AdaptiveMaxPool1d(1); self.clf = nn.Linear(256, nc)

    def forward(self, x):
        o, _ = self.gru1(x); o = self.d1(o); o, _ = self.gru2(o); o = self.d2(o)
        p = self.pool(o.transpose(1, 2)).squeeze(-1)
        return self.clf(p), p


# --------------------------------------------------------------------------------------------
# CLIN: LightGBM leaf embeddings + raw standardised features -> 64-d
# --------------------------------------------------------------------------------------------
class ClinicalEmbeddingNet(nn.Module):
    def __init__(self, n_trees, n_leaves_per_tree, raw_dim, leaf_emb_dim=LEAF_EMB_DIM, hidden=(128, 96), embed_dim=64, nc=2):
        super().__init__()
        self.leaf_emb = nn.ModuleList([nn.Embedding(n_leaves_per_tree, leaf_emb_dim) for _ in range(n_trees)])
        in_dim = n_trees * leaf_emb_dim + raw_dim; h1, h2 = hidden
        self.net = nn.Sequential(nn.Linear(in_dim, h1), nn.BatchNorm1d(h1), nn.GELU(), nn.Dropout(0.3),
                                 nn.Linear(h1, h2), nn.BatchNorm1d(h2), nn.GELU(), nn.Dropout(0.2),
                                 nn.Linear(h2, embed_dim))
        self.feat_act = nn.GELU(); self.clf = nn.Linear(embed_dim, nc)

    def encode(self, leaf_idx, raw):
        parts = [emb(leaf_idx[:, i]) for i, emb in enumerate(self.leaf_emb)]; parts.append(raw)
        return self.feat_act(self.net(torch.cat(parts, dim=1)))

    def forward(self, leaf_idx, raw):
        f = self.encode(leaf_idx, raw); return f, self.clf(f)


# --------------------------------------------------------------------------------------------
# HEAD: gated fusion with learned "absent" placeholders and availability masks
# --------------------------------------------------------------------------------------------
class ModalityProjector(nn.Module):
    def __init__(self, in_dim, out_dim=PROJ_DIM, dropout=0.10):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, out_dim), nn.LayerNorm(out_dim), nn.GELU(), nn.Dropout(dropout))
        self.absent = nn.Parameter(torch.zeros(in_dim))

    def forward(self, x, mask_i):
        m = mask_i.unsqueeze(1)
        return self.proj(m * x + (1 - m) * self.absent)


def _mlp(in_dim, h=(512, 256, 128), d=(0.25, 0.15, 0.10)):
    layers, prev = [], in_dim
    for hi, di in zip(h, d):
        layers += [nn.Linear(prev, hi), nn.BatchNorm1d(hi), nn.GELU(), nn.Dropout(di)]; prev = hi
    layers.append(nn.Linear(prev, 2))
    return nn.Sequential(*layers)


class GatedFusion(nn.Module):
    """Gated fusion over (F1, F2, OCT, CLIN, FBM, OBM). Absent branches use their learned placeholder."""

    def __init__(self):
        super().__init__()
        self.projs = nn.ModuleList([ModalityProjector(d) for d in DIMS])
        self.gate_net = nn.Sequential(nn.Linear(N_MOD * PROJ_DIM + N_MOD, 64), nn.GELU(), nn.Linear(64, N_MOD), nn.Sigmoid())
        self.cls = _mlp(N_MOD * PROJ_DIM + N_MOD)

    def forward(self, *args):
        feats, mask = args[:-1], args[-1]
        proj = [self.projs[i](feats[i], mask[:, i]) for i in range(N_MOD)]
        gates = self.gate_net(torch.cat(proj + [mask], dim=-1)) * mask
        gated = torch.cat([p * g.unsqueeze(-1) for p, g in zip(proj, gates.unbind(1))] + [mask], dim=-1)
        return self.cls(gated), gates
