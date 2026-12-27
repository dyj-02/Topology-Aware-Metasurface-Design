import torch,math
from torch import nn
import numpy as np
def strip_tokens(gene: np.ndarray, design_window_mm: float=9.0) -> tuple[np.ndarray, np.ndarray]:
    """Encode each bidirectionally extended strip by its physical line.

    The two stored points are construction references, not finite endpoints.
    A strip is therefore represented by a canonical line normal, its signed
    offset, and the two intersections with the 9 mm design window.  This makes
    the token invariant to swapping or sliding the two references along the
    same line while retaining the exact physical geometry.
    """
    refs = gene.reshape(-1, 5, 2, 2).astype(np.float32)
    delta = refs[:, :, 1] - refs[:, :, 0]
    length = np.linalg.norm(delta, axis=-1)
    active = length > 1e-06
    unit = delta / np.maximum(length[..., None], 1e-06)
    flip = (unit[..., 0] < 0) | (np.abs(unit[..., 0]) < 1e-07) & (unit[..., 1] < 0)
    unit = np.where(flip[..., None], -unit, unit)
    normal = np.stack((-unit[..., 1], unit[..., 0]), axis=-1)
    offset = np.sum(normal * refs[:, :, 0], axis=-1)
    half_window = design_window_mm / 2.0
    if not np.isfinite(half_window) or half_window <= 0.0:
        raise ValueError('design_window_mm must be finite and positive')
    intersections = np.full((*offset.shape, 4, 2), np.nan, dtype=np.float32)
    nx, ny = (normal[..., 0], normal[..., 1])
    for slot, x in enumerate((-half_window, half_window)):
        y = (offset - nx * x) / np.where(np.abs(ny) > 1e-07, ny, np.nan)
        intersections[..., slot, 0] = x
        intersections[..., slot, 1] = y
    for slot, y in enumerate((-half_window, half_window), start=2):
        x = (offset - ny * y) / np.where(np.abs(nx) > 1e-07, nx, np.nan)
        intersections[..., slot, 0] = x
        intersections[..., slot, 1] = y
    valid_point = np.all(np.isfinite(intersections), axis=-1) & np.all(np.abs(intersections) <= half_window + 1e-05, axis=-1)
    clipped = np.zeros((*offset.shape, 2, 2), dtype=np.float32)
    for row in range(len(refs)):
        for strip in range(5):
            points = intersections[row, strip, valid_point[row, strip]]
            if active[row, strip] and len(points) >= 2:
                points = np.unique(np.round(points, 6), axis=0)
                order = np.lexsort((points[:, 1], points[:, 0]))
                clipped[row, strip] = points[order[[0, -1]]]
    orientation = np.stack((unit[..., 0] ** 2 - unit[..., 1] ** 2, 2 * unit[..., 0] * unit[..., 1]), -1)
    tokens = np.concatenate(((offset / (half_window * math.sqrt(2.0)))[..., None], orientation, clipped.reshape(len(refs), 5, 4) / half_window, active[..., None]), axis=-1).astype(np.float32)
    return (tokens, active)
def canonical_physical_features(tokens: np.ndarray, active: np.ndarray) -> np.ndarray:
    """Build permutation-invariant deterministic features from physical lines.

    The stored gene points are construction references for bidirectionally
    extended lines.  Sorting the already canonical physical-line tokens avoids
    reintroducing raw reference-point position, direction, or strip-index
    dependence through the legacy spatial56 feature vector.
    """
    tokens = np.asarray(tokens, dtype=np.float32)
    active = np.asarray(active, dtype=bool)
    if tokens.ndim != 3 or tokens.shape[:2] != active.shape:
        raise ValueError('tokens and active masks have incompatible shapes')
    canonical = np.zeros_like(tokens)
    for row in range(len(tokens)):
        selected = tokens[row, active[row]]
        if len(selected) == 0:
            continue
        key = np.round(selected[:, :-1], 6)
        order = np.lexsort(tuple((key[:, column] for column in reversed(range(key.shape[1])))))
        canonical[row, :len(selected)] = selected[order]
    mask = active[..., None].astype(np.float32)
    count = np.maximum(mask.sum(axis=1), 1.0)
    physical = tokens[..., :-1]
    mean = (physical * mask).sum(axis=1) / count
    centered = (physical - mean[:, None, :]) * mask
    standard_deviation = np.sqrt((centered * centered).sum(axis=1) / count)
    minimum = np.where(active[..., None], physical, np.inf).min(axis=1)
    maximum = np.where(active[..., None], physical, -np.inf).max(axis=1)
    empty = ~active.any(axis=1)
    minimum[empty] = 0.0
    maximum[empty] = 0.0
    return np.concatenate((canonical.reshape(len(tokens), -1), mean, standard_deviation, minimum, maximum, active.sum(axis=1, keepdims=True).astype(np.float32)), axis=1).astype(np.float32)
def rasterize(gene: np.ndarray, resolution: int, strip_width_mm: float=1.5, design_window_mm: float=9.0) -> np.ndarray:
    """Rasterize bidirectionally extended strip centerlines in a square window."""
    half_window = design_window_mm / 2.0
    if not np.isfinite(half_window) or half_window <= 0.0:
        raise ValueError('design_window_mm must be finite and positive')
    axis = np.linspace(-half_window, half_window, resolution, dtype=np.float32)
    yy, xx = np.meshgrid(axis, axis, indexing='ij')
    points = np.stack((xx, yy), -1)[None, None]
    seg = gene.reshape(-1, 5, 2, 2).astype(np.float32)
    out = np.empty((len(seg), 2, resolution, resolution), np.float32)
    chunk = 256
    for start in range(0, len(seg), chunk):
        s = seg[start:start + chunk]
        a = s[:, :, 0, None, None, :]
        d = (s[:, :, 1] - s[:, :, 0])[:, :, None, None, :]
        denom = np.sum(d * d, axis=-1)
        cross = (points[..., 0] - a[..., 0]) * d[..., 1] - (points[..., 1] - a[..., 1]) * d[..., 0]
        distance = np.abs(cross) / np.sqrt(np.maximum(denom, 1e-12))
        active = denom > 1e-12
        occupancy = np.any((distance <= strip_width_mm / 2.0) & active, axis=1)
        soft = np.max(np.exp(-np.square(distance / (strip_width_mm / 2.0 + 1e-06))) * active, axis=1)
        out[start:start + len(s), 0] = occupancy.astype(np.float32)
        out[start:start + len(s), 1] = soft.astype(np.float32)
    return out
ROTATION_MATRICES = np.asarray((((1.0, 0.0), (0.0, 1.0)), ((0.0, -1.0), (1.0, 0.0)), ((-1.0, 0.0), (0.0, -1.0)), ((0.0, 1.0), (-1.0, 0.0))), dtype=np.float32)
def rotate_gene(gene: np.ndarray, quarter_turns: int) -> np.ndarray:
    """Rotate exact 20D construction references around the cell centre."""
    matrix = ROTATION_MATRICES[int(quarter_turns) % 4]
    points = np.asarray(gene, dtype=np.float32).reshape(-1, 5, 2, 2)
    return (points @ matrix.T).reshape(-1, 20).astype(np.float32)
def rotate_topology_features(features: np.ndarray, quarter_turns: int) -> np.ndarray:
    """Rotate scalar topology descriptors used by the baseline surrogate.

    All scalar descriptors are invariant under a square-cell rotation except
    the left/right and bottom/top boundary-touch indicators (columns 6 and 7).
    """
    rotated = np.asarray(features, dtype=np.float32).copy()
    if rotated.ndim != 2 or rotated.shape[1] != 11:
        raise ValueError('rotation augmentation requires the 11 scalar topology descriptors')
    if int(quarter_turns) % 2:
        rotated[:, [6, 7]] = rotated[:, [7, 6]]
    return rotated
class ConvBlock(nn.Module):

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False), nn.GroupNorm(8, out_channels), nn.SiLU(), nn.Conv2d(out_channels, out_channels, 3, stride=2, padding=1, bias=False), nn.GroupNorm(8, out_channels), nn.SiLU())

    def forward(self, x):
        return self.net(x)

class Encoder(nn.Module):
 def __init__(self,dim):
  super().__init__()
  self.raster=nn.Sequential(ConvBlock(2,32),ConvBlock(32,64),ConvBlock(64,128),ConvBlock(128,192),nn.AdaptiveAvgPool2d((2,2)),nn.Flatten(),nn.Linear(768,256),nn.SiLU())
  self.token_in=nn.Sequential(nn.Linear(8,128),nn.SiLU(),nn.LayerNorm(128))
  self.token_encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(128,4,384,.12,batch_first=True,norm_first=True,activation='gelu'),1,enable_nested_tensor=False)
  self.deterministic=nn.Sequential(nn.Linear(dim,192),nn.SiLU(),nn.LayerNorm(192),nn.Linear(192,192),nn.SiLU())
  self.trunk=nn.Sequential(nn.Linear(704,512),nn.SiLU(),nn.Dropout(.12),nn.Linear(512,512),nn.SiLU(),nn.Dropout(.12),nn.Linear(512,256),nn.SiLU(),nn.LayerNorm(256))
  self.register_buffer('mu',torch.zeros(dim));self.register_buffer('sd',torch.ones(dim))
 def forward(self,r,t,a,d):
  v=self.token_encoder(self.token_in(t),src_key_padding_mask=~a)
  h=(v*a[...,None]).sum(1)/a.sum(1,keepdim=True).clamp_min(1)
  w=v.masked_fill(~a[...,None],-10000.).amax(1)
  return self.trunk(torch.cat([self.raster(r),h,w,self.deterministic((d-self.mu)/self.sd)],1))

@torch.inference_mode()
def encode(nets,gene,top,device='cpu',batch=96,views=8):
 gene=np.asarray(gene,dtype=np.float32);top=np.asarray(top,dtype=np.float32)
 assert gene.shape==(len(gene),20) and top.shape==(len(gene),11)
 assert np.isfinite(gene).all() and np.isfinite(top).all()
 for ix in range(views):
  g=gene.copy()
  if ix>=4:g[:,::2]*=-1
  g=rotate_gene(g,ix%4);tok,a=strip_tokens(g,9)
  det=np.concatenate([canonical_physical_features(tok,a),rotate_topology_features(top,ix%4)],1).astype('f')
  r=rasterize(g,64)
  parts=[]
  for start in range(0,len(g),batch):
   inputs=[torch.as_tensor(x[start:start+batch],device=device) for x in [r,tok,a,det]]
   parts.append(torch.stack([m(*inputs) for m in nets],1).cpu())
  yield torch.cat(parts)
