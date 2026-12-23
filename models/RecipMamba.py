import math
import numpy as np
import spglib
import torch
import torch.nn as nn
import torch.nn.functional as F
from mamba_ssm import Mamba

Q_MIN = 1.0 / 17.659  # 0.056628 A^-1
Q_MAX = 1.0 / 0.889   # 1.124859 A^-1

LAUE_MAP = {
    "1": "-1", "-1": "-1",
    "2": "2/m", "m": "2/m", "2/m": "2/m",
    "222": "mmm", "mm2": "mmm", "mmm": "mmm",
    "4": "4/m", "-4": "4/m", "4/m": "4/m",
    "422": "4/mmm", "4mm": "4/mmm", "-42m": "4/mmm", "-4m2": "4/mmm", "4/mmm": "4/mmm",
    "3": "-3", "-3": "-3",
    "32": "-3m", "3m": "-3m", "-3m": "-3m",
    "6": "6/m", "-6": "6/m", "6/m": "6/m",
    "622": "6/mmm", "6mm": "6/mmm", "-6m2": "6/mmm", "-62m": "6/mmm", "6/mmm": "6/mmm",
    "23": "m-3", "m-3": "m-3",
    "432": "m-3m", "-43m": "m-3m", "m-3m": "m-3m",
}
LAUE_CLASSES = sorted(set(LAUE_MAP.values()))
CENTERING_TO_ID = {"P": 0, "I": 1, "F": 2, "C": 3, "A": 3, "B": 3, "R": 4}
_CACHED_TABLES = None


def _sg_to_crystal_system_1idx(sg_num: int) -> int:
    if sg_num <= 2:
        return 0
    if sg_num <= 15:
        return 1
    if sg_num <= 74:
        return 2
    if sg_num <= 142:
        return 3
    if sg_num <= 167:
        return 4
    if sg_num <= 194:
        return 5
    return 6


def build_crystallographic_tables():
    """Build exact International Tables mappings for 0-indexed space groups 0..229."""
    sg_to_hall = {}
    for hall_num in range(1, 531):
        sg_type = spglib.get_spacegroup_type(hall_num)
        if sg_type.number not in sg_to_hall:
            sg_to_hall[sg_type.number] = (hall_num, sg_type)
    assert len(sg_to_hall) == 230

    hkl_grid = np.mgrid[-4:5, -4:5, -4:5].reshape(3, -1).T
    hkl_grid = hkl_grid[np.any(hkl_grid != 0, axis=1)]

    sg_to_cs = np.zeros(230, dtype=np.int64)
    sg_to_centering = np.zeros(230, dtype=np.int64)
    sg_to_laue = np.zeros(230, dtype=np.int64)
    sg_to_ext = np.zeros(230, dtype=np.int64)
    laue_to_id = {name: idx for idx, name in enumerate(LAUE_CLASSES)}

    ext_key_to_id = {}
    for sg_1idx in range(1, 231):
        idx0 = sg_1idx - 1
        hall_num, sg_type = sg_to_hall[sg_1idx]
        cs_id = _sg_to_crystal_system_1idx(sg_1idx)
        cent_id = CENTERING_TO_ID[sg_type.international_short[0]]
        laue_id = laue_to_id[LAUE_MAP[sg_type.pointgroup_international]]

        sym = spglib.get_symmetry_from_database(hall_num)
        absent = np.zeros(len(hkl_grid), dtype=bool)
        for rot, trans in zip(sym["rotations"], sym["translations"]):
            same = np.all((hkl_grid @ rot) == hkl_grid, axis=1)
            phase = hkl_grid @ trans
            non_int = np.abs(phase - np.round(phase)) > 1e-4
            absent |= same & non_int

        ext_key = (cs_id, absent.tobytes())
        if ext_key not in ext_key_to_id:
            ext_key_to_id[ext_key] = len(ext_key_to_id)

        sg_to_cs[idx0] = cs_id
        sg_to_centering[idx0] = cent_id
        sg_to_laue[idx0] = laue_id
        sg_to_ext[idx0] = ext_key_to_id[ext_key]

    num_ext = len(ext_key_to_id)
    dist_mat = np.full((230, 230), 4.0, dtype=np.float32)
    for i in range(230):
        for j in range(230):
            if i == j:
                dist_mat[i, j] = 0.0
            elif sg_to_ext[i] == sg_to_ext[j]:
                dist_mat[i, j] = 1.0
            elif sg_to_laue[i] == sg_to_laue[j] and sg_to_centering[i] == sg_to_centering[j]:
                dist_mat[i, j] = 2.0
            elif sg_to_cs[i] == sg_to_cs[j]:
                dist_mat[i, j] = 3.0

    return {
        "sg_to_cs": sg_to_cs,
        "sg_to_centering": sg_to_centering,
        "sg_to_laue": sg_to_laue,
        "sg_to_ext": sg_to_ext,
        "num_cs": 7,
        "num_centering": 5,
        "num_laue": len(LAUE_CLASSES),
        "num_ext": num_ext,
        "dist_mat": dist_mat,
    }


def get_crystallographic_tables():
    global _CACHED_TABLES
    if _CACHED_TABLES is None:
        _CACHED_TABLES = build_crystallographic_tables()
    return _CACHED_TABLES


def morphological_tophat_1d(spec: torch.Tensor, kernel_size: int) -> torch.Tensor:
    """
    Differentiable 1D Morphological Top-Hat baseline stripping (rolling-ball opening).
    Removes smooth amorphous/fluorescence backgrounds while preserving exact Bragg peak
    positions and sharp experimental doublet widths.
    """
    spec_fp32 = spec.float().unsqueeze(1)
    pad = kernel_size // 2
    eroded = -F.max_pool1d(-spec_fp32, kernel_size=kernel_size, stride=1, padding=pad)
    opening = F.max_pool1d(eroded, kernel_size=kernel_size, stride=1, padding=pad)
    tophat = (spec_fp32 - opening).clamp(min=0.0)
    peak_max = tophat.amax(dim=-1, keepdim=True).clamp(min=1e-4)
    return (tophat / peak_max).squeeze(1).to(spec.dtype)


class LayerNorm1d(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.layer_norm = nn.LayerNorm(num_channels, eps=eps)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.layer_norm(feat.transpose(1, 2)).transpose(1, 2)


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return feat
        keep_prob = 1.0 - self.drop_prob
        shape = (feat.shape[0],) + (1,) * (feat.ndim - 1)
        rand_mask = torch.empty(shape, dtype=feat.dtype, device=feat.device).bernoulli_(keep_prob)
        return feat.div(keep_prob) * rand_mask


class RecipCleanFrontEnd(nn.Module):
    """
    Streamlined unified reciprocal-space front-end (no redundant coordinate channels):
      - Raw normalized intensity I(q) on unified q = 1/d in [Q_MIN, Q_MAX]
      - Optional 1D Morphological Top-Hat background-stripped intensity I_tophat(q)
    """

    def __init__(self, seq_len: int = 4096, use_tophat: bool = True):
        super().__init__()
        self.seq_len = seq_len
        self.use_tophat = use_tophat
        self.tophat_kernel = max(33, (seq_len // 32) | 1)
        self.out_channels = 2 if use_tophat else 1

    def forward(self, q_spec: torch.Tensor) -> torch.Tensor:
        _, seq_len = q_spec.shape
        if seq_len != self.seq_len:
            q_spec = F.interpolate(
                q_spec.unsqueeze(1), size=self.seq_len, mode="linear", align_corners=False
            ).squeeze(1)

        channels = [q_spec.unsqueeze(1)]
        if self.use_tophat:
            channels.append(morphological_tophat_1d(q_spec, self.tophat_kernel).unsqueeze(1))
        return torch.cat(channels, dim=1)


class MultiScaleStem1D(nn.Module):
    """Parallel multi-scale 1D convolutions preserving both sharp single peaks and broadened peak clusters."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 4):
        super().__init__()
        branch_ch = out_ch // 4
        rem_ch = out_ch - 3 * branch_ch
        self.branch_k3 = nn.Conv1d(in_ch, branch_ch, kernel_size=3, stride=stride, padding=1)
        self.branch_k7 = nn.Conv1d(in_ch, branch_ch, kernel_size=7, stride=stride, padding=3)
        self.branch_k15 = nn.Conv1d(in_ch, branch_ch, kernel_size=15, stride=stride, padding=7)
        self.branch_k31 = nn.Conv1d(in_ch, rem_ch, kernel_size=31, stride=stride, padding=15)
        self.norm = LayerNorm1d(out_ch)
        self.act = nn.GELU()

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        merged = torch.cat(
            [self.branch_k3(feat), self.branch_k7(feat), self.branch_k15(feat), self.branch_k31(feat)],
            dim=1,
        )
        return self.act(self.norm(merged))


class ConvNeXtBlock1D(nn.Module):
    """Local Bragg peak-profile encoder block."""

    def __init__(self, dim: int, kernel_size: int = 7, expand: int = 4, drop: float = 0.15):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, dim * expand)
        self.act = nn.GELU()
        self.drop = nn.Dropout(drop)
        self.pwconv2 = nn.Linear(dim * expand, dim)
        self.gamma = nn.Parameter(1e-2 * torch.ones(dim))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        residual = feat
        hidden = self.dwconv(feat).transpose(1, 2)
        hidden = self.pwconv2(self.drop(self.act(self.pwconv1(self.norm(hidden)))))
        hidden = (self.gamma * hidden).transpose(1, 2)
        return residual + hidden


class BiMambaBlock(nn.Module):
    """Bidirectional CUDA Mamba block + FFN for O(L) global reciprocal peak-ratio and extinction modeling."""

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2, drop: float = 0.15):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.mamba_fwd = Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.mamba_bwd = Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.merge = nn.Linear(d_model * 2, d_model)
        self.drop1 = nn.Dropout(drop)

        self.norm2 = nn.LayerNorm(d_model)
        hidden_dim = int(d_model * 2.5)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(drop),
        )

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        normed = self.norm1(seq)
        fwd_out = self.mamba_fwd(normed)
        bwd_out = torch.flip(self.mamba_bwd(torch.flip(normed, dims=[1])), dims=[1])
        seq = seq + self.drop1(self.merge(torch.cat([fwd_out, bwd_out], dim=-1)))
        seq = seq + self.ffn(self.norm2(seq))
        return seq


class AttentionPool1D(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.scorer = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Linear(dim // 2, 1),
        )

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        weights = F.softmax(self.scorer(seq).squeeze(-1), dim=-1).unsqueeze(-1)
        return torch.sum(seq * weights, dim=1)


class SpatialPyramidReadout1D(nn.Module):
    """
    Position-preserving reciprocal-space readout:
      - Ordered K-bin spatial flattening (retains absolute q locations)
      - Attention pooling (focuses on diagnostic Bragg reflections)
    """

    def __init__(self, dim: int, num_bins: int = 16, out_dim: int = 768):
        super().__init__()
        self.num_bins = num_bins
        self.bin_reduce = nn.Conv1d(dim, dim // 4, kernel_size=1)
        self.attn_pool = AttentionPool1D(dim)
        flat_dim = (dim // 4) * num_bins + dim
        self.proj = nn.Sequential(
            nn.LayerNorm(flat_dim),
            nn.Linear(flat_dim, out_dim),
            nn.GELU(),
        )

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        binned = F.adaptive_avg_pool1d(self.bin_reduce(seq.transpose(1, 2)), self.num_bins).flatten(1)
        attn = self.attn_pool(seq)
        return self.proj(torch.cat([binned, attn], dim=-1))


class RecipCleanHead(nn.Module):
    """
    Single-head linear space-group classifier (512 -> 230).
    Extinction-group (112) and crystal-system (7) posteriors are derived via exact
    log-space crystallographic marginalization (zero extra heads, 0% hierarchy inconsistency).
    """

    def __init__(self, in_dim: int, emb_dim: int = 512, drop: float = 0.25):
        super().__init__()
        self.shared = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(drop),
            nn.Linear(in_dim, emb_dim),
            nn.GELU(),
            nn.LayerNorm(emb_dim),
            nn.Dropout(drop * 0.5),
        )
        self.sg_head = nn.Linear(emb_dim, 230)

    def forward(self, feat: torch.Tensor) -> dict:
        return {"sg_logits": self.sg_head(self.shared(feat))}


class RecipMambaClean(nn.Module):
    """
    RecipMamba architecture focused on 3 sharp physics-driven pillars:
      1. Unified high-resolution reciprocal-space q=1/d front-end ([I(q), I_tophat(q)])
      2. Local peak-profile encoder (MultiScaleStem + 2 ConvNeXt-1D) + 4 BiMamba + SpatialPyramidReadout1D
      3. Single linear SG(230) head with exact log-space crystallographic marginalization to Ext(112) & CS(7)
    """

    def __init__(
        self,
        seq_len: int = 4096,
        d_model: int = 256,
        n_layers: int = 4,
        use_tophat: bool = True,
        drop: float = 0.15,
        drop_path: float = 0.12,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.front_end = RecipCleanFrontEnd(seq_len=seq_len, use_tophat=use_tophat)

        self.stem = MultiScaleStem1D(self.front_end.out_channels, 128, stride=4)
        self.local_stage1 = nn.Sequential(
            ConvNeXtBlock1D(128, kernel_size=7, expand=4, drop=drop),
            LayerNorm1d(128),
            nn.Conv1d(128, 192, kernel_size=4, stride=2, padding=1),
            LayerNorm1d(192),
            nn.GELU(),
        )
        self.local_stage2 = nn.Sequential(
            ConvNeXtBlock1D(192, kernel_size=7, expand=4, drop=drop),
            LayerNorm1d(192),
            nn.Conv1d(192, d_model, kernel_size=4, stride=2, padding=1),
            LayerNorm1d(d_model),
            nn.GELU(),
        )

        drop_rates = [drop_path * idx / max(1, n_layers - 1) for idx in range(n_layers)]
        self.mamba_blocks = nn.ModuleList(
            [BiMambaBlock(d_model=d_model, d_state=16, d_conv=4, expand=2, drop=drop) for _ in range(n_layers)]
        )
        self.drop_paths = nn.ModuleList([DropPath(rate) for rate in drop_rates])
        self.norm = nn.LayerNorm(d_model)

        self.readout = SpatialPyramidReadout1D(d_model, num_bins=16, out_dim=768)
        self.head = RecipCleanHead(768, emb_dim=512, drop=0.25)

    def forward(self, q_spec: torch.Tensor) -> dict:
        feat = self.front_end(q_spec)
        feat = self.stem(feat)
        feat = self.local_stage1(feat)
        feat = self.local_stage2(feat)
        seq = feat.transpose(1, 2)
        for block, drop_path_layer in zip(self.mamba_blocks, self.drop_paths):
            seq = seq + drop_path_layer(block(seq) - seq)
        seq = self.norm(seq)
        pooled = self.readout(seq)
        return self.head(pooled)


@torch.no_grad()
def gpu_physics_xrd_augment(q_spec: torch.Tensor, is_sim: bool = True) -> torch.Tensor:
    """
    GPU-vectorized physics-preserving powder XRD augmentation:
      1. Isotropic lattice strain scaling around q=0 (preserves exact q_i/q_j symmetry ratios)
      2. Small goniometer zero-shift delta_q
      3. Preferred orientation (texture) envelope + intensity power gamma
      4. Sim-to-Real domain randomization: random Top-Hat baseline stripping, amorphous background,
         Poisson-Gaussian noise, and high-q angular cutoff
    """
    batch_size, seq_len = q_spec.shape
    device = q_spec.device
    spec_f = q_spec.float()

    q_grid = torch.linspace(Q_MIN, Q_MAX, seq_len, device=device, dtype=torch.float32).view(1, seq_len)
    if is_sim:
        do_scale = (torch.rand(batch_size, 1, device=device) < 0.55).float()
        scale = 1.0 + do_scale * (torch.rand(batch_size, 1, device=device) * 0.09 - 0.045)
        do_shift = (torch.rand(batch_size, 1, device=device) < 0.45).float()
        shift = do_shift * (torch.rand(batch_size, 1, device=device) * 0.005 - 0.0025)
    else:
        do_scale = (torch.rand(batch_size, 1, device=device) < 0.50).float()
        scale = 1.0 + do_scale * (torch.rand(batch_size, 1, device=device) * 0.03 - 0.015)
        do_shift = (torch.rand(batch_size, 1, device=device) < 0.50).float()
        shift = do_shift * (torch.rand(batch_size, 1, device=device) * 0.003 - 0.0015)

    q_src = q_grid * scale + shift
    u_norm = 2.0 * (q_src - Q_MIN) / (Q_MAX - Q_MIN) - 1.0
    sample_grid = torch.stack([u_norm, torch.zeros_like(u_norm)], dim=-1).unsqueeze(1)
    spec_f = F.grid_sample(
        spec_f.view(batch_size, 1, 1, seq_len),
        sample_grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    ).view(batch_size, seq_len)

    unit_axis = torch.linspace(0.0, 1.0, seq_len, device=device, dtype=torch.float32).view(1, seq_len)
    do_texture = (torch.rand(batch_size, 1, device=device) < 0.50).float()
    tex_amp = 0.25 if is_sim else 0.18
    coeff1 = (torch.rand(batch_size, 1, device=device) * 2.0 - 1.0) * tex_amp
    coeff2 = (torch.rand(batch_size, 1, device=device) * 2.0 - 1.0) * tex_amp
    envelope = (
        1.0 + do_texture * (coeff1 * torch.cos(math.pi * unit_axis) + coeff2 * torch.sin(2.0 * math.pi * unit_axis))
    ).clamp(0.55, 1.45)
    spec_f = (spec_f * envelope).clamp(min=0.0)

    do_gamma = (torch.rand(batch_size, 1, device=device) < 0.45).float()
    gamma = 1.0 + do_gamma * (torch.rand(batch_size, 1, device=device) * 0.50 - 0.22)
    spec_f = spec_f.clamp(min=1e-6).pow(gamma)

    if is_sim:
        do_strip = (torch.rand(batch_size, 1, device=device) < 0.45).float()
        if do_strip.any():
            tophat_k = max(33, (seq_len // 32) | 1)
            stripped = morphological_tophat_1d(spec_f, tophat_k)
            blend = (0.55 + 0.45 * torch.rand(batch_size, 1, device=device)) * do_strip
            spec_f = (1.0 - blend) * spec_f + blend * stripped

        do_bg = (torch.rand(batch_size, 1, device=device) < 0.35).float()
        bg_level = torch.rand(batch_size, 1, device=device) * 0.08 * do_bg
        bg_slope = (torch.rand(batch_size, 1, device=device) * 2.0 - 1.0) * 0.05 * do_bg
        bg_center = 0.15 + 0.50 * torch.rand(batch_size, 1, device=device)
        bg_bump = torch.exp(-((unit_axis - bg_center) ** 2) / 0.04) * (
            torch.rand(batch_size, 1, device=device) * 0.08 * do_bg
        )
        spec_f = (spec_f + bg_level + bg_slope * (unit_axis - 0.5) + bg_bump).clamp(min=0.0)

        do_noise = (torch.rand(batch_size, 1, device=device) < 0.45).float()
        sigma = (0.003 + 0.020 * torch.rand(batch_size, 1, device=device)) * do_noise
        noise = torch.randn_like(spec_f) * sigma * (0.35 + 0.65 * torch.sqrt(spec_f.clamp(min=0.0)))
        spec_f = (spec_f + noise).clamp(min=0.0)

        do_cut = (torch.rand(batch_size, 1, device=device) < 0.25).float()
        if do_cut.any():
            q_cut = 0.84 + 0.14 * torch.rand(batch_size, 1, device=device)
            cut_mask = (q_grid > q_cut) & (do_cut > 0.5)
            spec_f = spec_f.masked_fill(cut_mask, 0.0)
    else:
        do_noise = (torch.rand(batch_size, 1, device=device) < 0.50).float()
        sigma = (0.002 + 0.012 * torch.rand(batch_size, 1, device=device)) * do_noise
        spec_f = (spec_f + torch.randn_like(spec_f) * sigma).clamp(min=0.0)

    spec_min = spec_f.amin(dim=1, keepdim=True)
    spec_max = spec_f.amax(dim=1, keepdim=True)
    denom = (spec_max - spec_min).clamp(min=1e-6)
    return ((spec_f - spec_min) / denom).to(q_spec.dtype)


class RecipCleanLoss(nn.Module):
    """
    Conflict-free crystallographic objective:
      - Primary: Logit-Adjusted Cross-Entropy (LA-CE) on 230 Space Groups
      - Hierarchy (Extinction 112 + Crystal System 7):
          * hier_mode='marginal': exact log-space marginalization of SG posterior into Ext(112) & CS(7)
                                  (zero extra heads, guaranteed 0% crystallographic inconsistency)
          * hier_mode='none'    : primary SG LA-CE only (for ablation)
    """

    def __init__(
        self,
        class_log_prior: torch.Tensor = None,
        tau_la: float = 0.25,
        hier_mode: str = "marginal",
        w_cs: float = 0.20,
        w_ext: float = 0.25,
    ):
        super().__init__()
        if hier_mode not in ("marginal", "none"):
            raise ValueError(f"Unsupported hier_mode={hier_mode!r}; expected 'marginal' or 'none'.")

        tables = get_crystallographic_tables()
        sg_to_cs = torch.tensor(tables["sg_to_cs"], dtype=torch.long)
        sg_to_ext = torch.tensor(tables["sg_to_ext"], dtype=torch.long)
        num_cs = int(tables["num_cs"])
        num_ext = int(tables["num_ext"])

        self.register_buffer("sg_to_cs", sg_to_cs)
        self.register_buffer("sg_to_ext", sg_to_ext)

        cs_mask = torch.zeros((num_cs, 230), dtype=torch.bool)
        cs_mask[sg_to_cs, torch.arange(230)] = True
        ext_mask = torch.zeros((num_ext, 230), dtype=torch.bool)
        ext_mask[sg_to_ext, torch.arange(230)] = True
        self.register_buffer("cs_mask", cs_mask)
        self.register_buffer("ext_mask", ext_mask)

        if class_log_prior is not None:
            self.register_buffer("class_log_prior", class_log_prior.float().view(1, -1))
        else:
            self.class_log_prior = None

        self.tau_la = float(tau_la)
        self.hier_mode = hier_mode
        self.w_cs = float(w_cs)
        self.w_ext = float(w_ext)

    @staticmethod
    def _marginal_log_probs(sg_log_probs: torch.Tensor, group_mask: torch.Tensor) -> torch.Tensor:
        masked = sg_log_probs.unsqueeze(1).expand(-1, group_mask.shape[0], -1)
        masked = masked.masked_fill(~group_mask.unsqueeze(0), -1e9)
        return torch.logsumexp(masked, dim=-1)

    def forward(self, outputs: dict, sg_targets: torch.Tensor) -> torch.Tensor:
        sg_logits = outputs["sg_logits"].float()
        if self.class_log_prior is not None and self.tau_la > 0.0:
            adj_logits = sg_logits + self.tau_la * self.class_log_prior
        else:
            adj_logits = sg_logits

        loss = F.cross_entropy(adj_logits, sg_targets)

        if self.hier_mode == "marginal":
            cs_targets = self.sg_to_cs[sg_targets]
            ext_targets = self.sg_to_ext[sg_targets]
            sg_log_probs = F.log_softmax(adj_logits, dim=-1)
            cs_log_probs = self._marginal_log_probs(sg_log_probs, self.cs_mask)
            ext_log_probs = self._marginal_log_probs(sg_log_probs, self.ext_mask)
            loss = loss + self.w_cs * F.nll_loss(cs_log_probs, cs_targets)
            loss = loss + self.w_ext * F.nll_loss(ext_log_probs, ext_targets)

        return loss
