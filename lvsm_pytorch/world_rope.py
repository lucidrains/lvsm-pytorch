from __future__ import annotations

import math
from math import pi, sqrt
from collections import namedtuple

import torch
from torch import nn, arange, cat, stack, is_tensor
from torch.nn import Module, Parameter
from torch.amp import autocast
import torch.nn.functional as F

import einx
from einops import einsum, pack, rearrange, reduce, repeat
from torch_einops_utils.shape import size, is_shape, assert_shape
from PoPE_pytorch import flash_attn_with_pope

# constants

UNIFORM_PATCH_STD = 1. / sqrt(12.) # std of uniform [-0.5, 0.5] patch footprint
MAX_PHASE_STD = sqrt(80.)          # caps phase variance at 80 before exp(-0.5 * var)

CameraCache = namedtuple('CameraCache', (
    'num_views',
    'grid_size',
    'patch_size',
    'patch_centers',
    'rays_in_query',
    'trans_in_query',
    'tangents_in_query',
    'focal_lengths',
    'principal_points'
))

# helpers

def exists(v):
    return v is not None

def divisible_by(num, den):
    return (num % den) == 0

def log(t, eps = 1e-20):
    return torch.log(t.clamp(min = eps))

# coordinate descent from CoLT5 (Ainslie et al., 2023 - https://arxiv.org/abs/2303.09752)

def coor_descent(
    scores,
    *,
    k,
    n_iters = 25,
    eps = 0.25,
    eps_init = 2.,
    eps_decay = 0.85
):
    with autocast(device_type = scores.device.type, enabled = False):
        scores = scores.float()

        k = k.to(scores) if is_tensor(k) else scores.new_tensor(k)
        if k.ndim == scores.ndim - 1:
            k = rearrange(k, '... -> ... 1')

        log_k = log(k)
        dual_a, dual_b = 0., -scores
        curr_eps = max(eps_init, eps)

        # alternating dual updates: dual_a enforces sum(gates) == k, dual_b enforces gates <= 1

        for _ in range(n_iters):
            shifted = (scores + dual_b) / curr_eps
            dual_a = curr_eps * (log_k - shifted.logsumexp(dim = -1, keepdim = True))
            dual_b = -F.relu(scores + dual_a)
            curr_eps = max(curr_eps * eps_decay, eps)

        return ((scores + dual_a + dual_b) / curr_eps).exp()

# camera geometry

def to_intrinsics_matrix(intrinsics):
    if is_shape(intrinsics, '... 3 3'):
        return intrinsics

    assert_shape(intrinsics, '... 4')
    fx, fy, cx, cy = intrinsics.unbind(dim = -1)
    zero, one = torch.zeros_like(fx), torch.ones_like(fx)

    return stack((
        stack((fx,   zero, cx ), dim = -1),
        stack((zero, fy,   cy ), dim = -1),
        stack((zero, zero, one), dim = -1)
    ), dim = -2)

def to_rotation_matrix(rotation):
    if is_shape(rotation, '... 3 3'):
        return rotation

    assert_shape(rotation, '... 4')
    w, x, y, z = F.normalize(rotation, dim = -1).unbind(dim = -1)

    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    return stack((
        stack((1. - 2. * (yy + zz), 2. * (xy - wz),      2. * (xz + wy)),      dim = -1),
        stack((2. * (xy + wz),      1. - 2. * (xx + zz), 2. * (yz - wx)),      dim = -1),
        stack((2. * (xz - wy),      2. * (yz + wx),      1. - 2. * (xx + yy)), dim = -1)
    ), dim = -2)

def extract_intrinsics(intrinsics):
    focal = intrinsics.diagonal(dim1 = -2, dim2 = -1)[..., :2]
    principal = intrinsics[..., :2, 2]
    return focal, principal

def unpack_camera(camera):
    if len(camera) == 2:
        intrinsics, w2c = camera
        rotation, translation = w2c[..., :3, :3], w2c[..., :3, 3]
    else:
        intrinsics, rotation, translation = camera

    return to_intrinsics_matrix(intrinsics), to_rotation_matrix(rotation), translation

def pack_cameras(target_camera, input_cameras):
    target_intrinsics, target_rot, target_trans = unpack_camera(target_camera)
    input_intrinsics, input_rot, input_trans = unpack_camera(input_cameras)

    intrinsics, _ = pack([target_intrinsics, input_intrinsics], 'b * r c')
    rotations, _ = pack([target_rot, input_rot], 'b * r c')
    translations, _ = pack([target_trans, input_trans], 'b * c')

    return intrinsics, rotations, translations

def prepare_cameras(cameras, view_mask = None):
    intrinsics, rotations, translations = unpack_camera(cameras)

    if exists(view_mask):
        eye = torch.eye(3, device = intrinsics.device, dtype = intrinsics.dtype)
        zero = torch.zeros(3, device = translations.device, dtype = translations.dtype)

        intrinsics = einx.where('b v, b v r c, r c -> b v r c', view_mask, intrinsics, eye)
        rotations = einx.where('b v, b v r c, r c -> b v r c', view_mask, rotations, eye)
        translations = einx.where('b v, b v c, c -> b v c', view_mask, translations, zero)

    return intrinsics, rotations, translations

def make_grid_coords(height, width, device):
    ys = arange(height, device = device, dtype = torch.float32) + 0.5
    xs = arange(width, device = device, dtype = torch.float32) + 0.5
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing = 'ij')
    return stack((grid_x, grid_y), dim = -1)

def invert_intrinsics(intrinsics):
    focal, principal = extract_intrinsics(to_intrinsics_matrix(intrinsics))
    inv_focal = 1. / focal
    return to_intrinsics_matrix(cat((inv_focal, -principal * inv_focal), dim = -1))

def camera_to_local_rays(intrinsics, height, width):
    device = intrinsics.device
    homog_grid = F.pad(make_grid_coords(height, width, device), (0, 1), value = 1.)

    with autocast(device_type = device.type, enabled = False):
        intrinsics_inv = invert_intrinsics(intrinsics.float())
        directions = einsum(intrinsics_inv, homog_grid, '... i j, h w j -> ... i h w')
        directions = F.normalize(directions, dim = -3, eps = 1e-6)
        moments = torch.zeros_like(directions) # camera sits at origin in its own frame
        return cat((directions, moments), dim = -3).to(intrinsics.dtype)

# rotary & polar helpers

def apply_rot2d(x, cos, sin, inverse = False):
    x0, x1 = rearrange(x, '... (d two) -> two ... d', two = 2)

    if inverse:
        sin = -sin

    return rearrange([cos * x0 - sin * x1, sin * x0 + cos * x1], 'two ... d -> ... (d two)')

def to_polar(mag, cos, sin):
    return rearrange([mag * cos, mag * sin], 'two ... d -> ... (d two)')

def make_2d_frequencies(dim_head, heads, mixed = False, freq_base = 100.):
    assert divisible_by(dim_head, 4), f'dim_head must be divisible by 4 for 2D WorldRoPE, got {dim_head}'

    num_freqs = dim_head // 2
    half_freqs = num_freqs // 2
    mags = freq_base ** -(arange(half_freqs, dtype = torch.float32) / half_freqs)

    if not mixed:
        zeros = torch.zeros_like(mags)
        freq_u = stack((mags, zeros), dim = -1)
        freq_v = stack((zeros, mags), dim = -1)
        return rearrange(cat((freq_u, freq_v), dim = 0), 'f xy -> 1 f xy')

    angles = torch.rand(heads, num_freqs) * (2. * pi)
    dirs = stack((angles.cos(), angles.sin()), dim = -1)
    return einx.multiply('h f xy, f -> h f xy', dirs, cat((mags, mags)))

# layer-invariant camera geometry cache

def build_camera_cache(cameras, grid_size, patch_size):
    intrinsics, rotations, translations = unpack_camera(cameras)
    device = intrinsics.device

    num_views = size(intrinsics, 'b [v] 3 3')
    grid_h, grid_w = grid_size
    num_patches = grid_h * grid_w

    with autocast(device_type = device.type, enabled = False):
        intrinsics = intrinsics.float()
        rotations = rotations.float()
        translations = translations.float()

        patch_centers = rearrange(make_grid_coords(grid_h, grid_w, device), 'h w xy -> (h w) xy')
        pixel_coords = F.pad(patch_centers * float(patch_size), (0, 1), value = 1.)

        intrinsics_inv = invert_intrinsics(intrinsics)
        camera_rays = einsum(intrinsics_inv, pixel_coords, 'b v i j, n j -> b v n i')
        camera_tangents = intrinsics_inv[..., :2]

        # pairwise relative transform: x_q = R_q R_k^T x_k + (t_q - R_q R_k^T t_k)

        rel_rot = einsum(rotations, rotations, 'b q i c, b k j c -> b q k i j')
        rotated_trans = einsum(rel_rot, translations, 'b q k i j, b k j -> b q k i')
        rel_trans = einx.subtract('b q i, b q k i -> b q k i', translations, rotated_trans)

        rays_in_query = einsum(rel_rot, camera_rays, 'b q k i j, b k n j -> b q k n i')
        rays_in_query = rearrange(rays_in_query, 'b q k n i -> (b q) (k n) i')

        trans_in_query = repeat(rel_trans, 'b q k i -> (b q) (k n) i', n = num_patches)

        tangents_in_query = einsum(rel_rot, camera_tangents, 'b q k i j, b k j xy -> b q k xy i')
        tangents_in_query = repeat(tangents_in_query, 'b q k xy i -> (b q) (k n) xy i', n = num_patches)

        focal, principal = extract_intrinsics(intrinsics)
        focal_lengths = rearrange(focal, 'b v xy -> (b v) 1 1 xy')
        principal_points = rearrange(principal, 'b v xy -> (b v) 1 1 xy')

    return CameraCache(
        num_views = num_views,
        grid_size = grid_size,
        patch_size = float(patch_size),
        patch_centers = patch_centers,
        rays_in_query = rays_in_query,
        trans_in_query = trans_in_query,
        tangents_in_query = tangents_in_query,
        focal_lengths = focal_lengths,
        principal_points = principal_points
    )

# WorldRoPE (Kim et al., 2026 - https://arxiv.org/abs/2610.16337)
# with optional PoPE (Gopalakrishnan et al., 2025) and CoLT5 coor_descent (Ainslie et al., 2023)

class WorldRoPE(Module):
    def __init__(
        self,
        dim,
        *,
        heads = 8,
        dim_head = 64,
        num_hypotheses = 4,
        min_depth = 1.,
        max_depth = 10.,
        init_sigma = 0.6,
        min_depth_gap = 0.25,
        mixed = False,
        freq_base = 100.,
        use_vo_rot = True,
        use_pope = False,
        use_coor_descent = False,
        coor_descent_kwargs = dict()
    ):
        super().__init__()
        self.dim_head = dim_head
        self.num_hypotheses = num_hypotheses
        self.min_depth = min_depth
        self.min_depth_gap = min_depth_gap
        self.use_vo_rot = use_vo_rot
        self.use_pope = use_pope
        self.use_coor_descent = use_coor_descent
        self.coor_descent_kwargs = coor_descent_kwargs

        # PoPE assigns one frequency per scalar head dim (2x resolution vs RoPE)

        rope_dim = dim_head * 2 if use_pope else dim_head
        freqs = make_2d_frequencies(rope_dim, heads, mixed = mixed, freq_base = freq_base)

        if mixed:
            self.freqs = Parameter(freqs)
        else:
            self.register_buffer('freqs', freqs, persistent = False)

        # per-layer 3d depth GMM predictor: tokens -> (logits, depths, log_stds)

        self.to_gmm = nn.Linear(dim, 3 * num_hypotheses)
        nn.init.zeros_(self.to_gmm.weight)

        with torch.no_grad():
            bias_logits, bias_depths, bias_log_stds = self.to_gmm.bias.chunk(3)

            if use_coor_descent:
                nn.init.normal_(self.to_gmm.weight[:num_hypotheses], std = 0.05)
                bias_logits.copy_(torch.linspace(0.6, -0.6, num_hypotheses))
                bias_depths.fill_(-1.)
            else:
                bias_logits.zero_()
                init_depths = (
                    torch.linspace(min_depth, max_depth, num_hypotheses)
                    if num_hypotheses > 1 else
                    torch.full((1,), 0.5 * (min_depth + max_depth))
                )
                bias_depths.copy_(init_depths)

            bias_log_stds.fill_(math.log(init_sigma))

        # optional CoLT5 learned hypothesis budget k in (1, num_hypotheses)

        self.to_budget_k = None
        if use_coor_descent:
            self.to_budget_k = nn.Linear(dim, 1)
            nn.init.normal_(self.to_budget_k.weight, std = 0.02)
            nn.init.constant_(self.to_budget_k.bias, -1.)

        # optional PoPE per-head key phase bias

        self.pope_bias = Parameter(torch.zeros(heads, dim_head)) if use_pope else None

    def predict_gmm(self, view_tokens):
        depth_logits, raw_depths, raw_log_stds = self.to_gmm(view_tokens).float().chunk(3, dim = -1)

        budget_k = None

        if self.use_coor_descent:
            budget_frac = rearrange(self.to_budget_k(view_tokens).float(), '... 1 -> ...').sigmoid()
            budget_k = 1. + (self.num_hypotheses - 1.) * budget_frac

            gates = coor_descent(depth_logits, k = budget_k, **self.coor_descent_kwargs)
            mix_weights = gates / gates.sum(dim = -1, keepdim = True).clamp(min = 1e-6)

            # strictly ordered cumulative depth hypotheses

            increments = F.softplus(raw_depths)
            first_depth = self.min_depth + increments[..., :1]
            depth_gaps = self.min_depth_gap + increments[..., 1:]
            depths = cat((first_depth, depth_gaps), dim = -1).cumsum(dim = -1)
        else:
            mix_weights = depth_logits.softmax(dim = -1)
            depths = raw_depths.clamp(min = 0.05)

        depth_stds = raw_log_stds.clamp(-6., 4.).exp()
        return mix_weights, depths, depth_stds, budget_k

    def compute_rotations(self, cache, mix_weights, depths, depth_stds):
        grid_h, grid_w = cache.grid_size
        device = cache.patch_centers.device

        with autocast(device_type = device.type, enabled = False):
            # broadcast key-view GMM parameters across all query views

            mix_weights, depths, depth_stds = [
                repeat(t.float(), 'b k n m -> (b q) (k n) m', q = cache.num_views)
                for t in (mix_weights, depths, depth_stds)
            ]
            freqs = self.freqs.float()

            # 1. deterministic query rotations at 2D patch-grid centers

            query_phases = einsum(cache.patch_centers, freqs, 'n xy, h f xy -> h n f')
            query_phases = rearrange(query_phases, 'h n f -> 1 h n f')
            query_cos, query_sin = query_phases.cos(), query_phases.sin()

            # 2. project 3D Gaussian centers into each query view's patch grid

            ray_offsets = einsum(cache.rays_in_query, depths, 'bv s c, bv s m -> bv s m c')
            points = einx.add('bv s c, bv s m c -> bv s m c', cache.trans_in_query, ray_offsets)
            point_xy, point_z = points[..., :2], points[..., 2:]

            safe_z = point_z.abs().clamp(min = 1e-5)
            inv_z = 1. / safe_z
            in_front = (point_z > 1e-3).float()

            norm_xy = point_xy * inv_z
            projected_uv = (cache.focal_lengths * norm_xy + cache.principal_points) / cache.patch_size

            grid_wh = torch.tensor((grid_w, grid_h), device = device, dtype = torch.float32)
            uv_min, uv_max = -2. * grid_wh, 3. * grid_wh
            in_bounds = reduce((projected_uv > uv_min) & (projected_uv < uv_max), '... xy -> ... 1', 'all').float() * in_front

            key_phases = einsum(projected_uv.clamp(uv_min, uv_max), freqs, 'bv s m xy, h f xy -> bv h s m f')
            weights = einx.multiply('bv s m, bv s m 1 -> bv s m', mix_weights, in_bounds)

            # 3. 3D covariance factors: longitudinal depth std + lateral patch footprint

            depth_factor = einsum(cache.rays_in_query, depth_stds, 'bv s c, bv s m -> bv s m c')
            depth_factor = rearrange(depth_factor, 'bv s m c -> bv s m 1 c')

            patch_spread = depths * (cache.patch_size * UNIFORM_PATCH_STD)
            lateral_factors = einsum(cache.tangents_in_query, patch_spread, 'bv s xy c, bv s m -> bv s m xy c')
            factors_3d = cat((depth_factor, lateral_factors), dim = -2)

            # 4. linearized pinhole Jacobian: J * L_3d -> L_2d in patch-grid coordinates

            proj_scale = in_bounds * cache.focal_lengths * inv_z / cache.patch_size
            proj_scale = rearrange(proj_scale, 'bv s m xy -> bv s m 1 xy')
            norm_xy = rearrange(norm_xy, 'bv s m xy -> bv s m 1 xy')
            factors_2d = proj_scale * (factors_3d[..., :2] - norm_xy * factors_3d[..., 2:])

            # 5. analytic GMM expectation: sum_m w_m * exp(-0.5 * ||L_2d^T w||^2) * e^{i w . mu_m}

            freq_proj = einsum(factors_2d, freqs, 'bv s m l xy, h f xy -> bv h s m l f')
            freq_proj = freq_proj.clamp(-MAX_PHASE_STD, MAX_PHASE_STD)

            phase_var = reduce(freq_proj.square(), 'bv h s m l f -> bv h s m f', 'sum')
            damping = (-0.5 * phase_var).exp()
            attenuation = einx.multiply('bv s m, bv h s m f -> bv h s m f', weights, damping)

            key_cos = einsum(attenuation, key_phases.cos(), 'bv h s m f, bv h s m f -> bv h s f')
            key_sin = einsum(attenuation, key_phases.sin(), 'bv h s m f, bv h s m f -> bv h s f')

            return query_cos, query_sin, key_cos, key_sin

    def forward(self, tokens, q, k, v, camera_cache, mask = None):
        num_views = camera_cache.num_views
        num_patches = math.prod(camera_cache.grid_size)
        batch = size(tokens, '[b] (v n) d', v = num_views, n = num_patches)

        view_tokens = rearrange(tokens, 'b (v n) d -> b v n d', v = num_views, n = num_patches)
        mix_weights, depths, depth_stds, _ = self.predict_gmm(view_tokens)
        query_cos, query_sin, key_cos, key_sin = self.compute_rotations(camera_cache, mix_weights, depths, depth_stds)

        # view-conditioned attention: each query view attends over all views in its own frame

        queries = rearrange(q, 'b h (v n) d -> (b v) h n d', v = num_views, n = num_patches)
        keys = repeat(k, 'b h s d -> (b v) h s d', v = num_views)
        values = repeat(v, 'b h s d -> (b v) h s d', v = num_views)
        attn_mask = repeat(mask, 'b s -> (b v) 1 1 s', v = num_views) if exists(mask) else None

        dtype = queries.dtype
        query_cos, query_sin = query_cos.to(dtype), query_sin.to(dtype)
        key_cos, key_sin = key_cos.to(dtype), key_sin.to(dtype)

        # optionally rotate values into query frame, then unrotate outputs back

        if self.use_vo_rot:
            stride = 2 if self.use_pope else 1
            vo_query_cos, vo_query_sin = query_cos[..., ::stride], query_sin[..., ::stride]
            vo_key_cos, vo_key_sin = key_cos[..., ::stride], key_sin[..., ::stride]
            values = apply_rot2d(values, vo_key_cos, vo_key_sin)

        if self.use_pope:
            # shift key phase by learnable per-head bias: e^{i(theta + delta)}

            phase_bias = rearrange(self.pope_bias.float().clamp(-2. * pi, 0.), 'h d -> 1 h 1 d')
            bias_cos, bias_sin = phase_bias.cos().to(dtype), phase_bias.sin().to(dtype)

            biased_key_cos = key_cos * bias_cos - key_sin * bias_sin
            biased_key_sin = key_sin * bias_cos + key_cos * bias_sin

            polar_queries = to_polar(F.softplus(queries), query_cos, query_sin)
            polar_keys = to_polar(F.softplus(keys), biased_key_cos, biased_key_sin)

            out = flash_attn_with_pope(
                polar_queries, polar_keys, values,
                pos_emb = None,
                mask = attn_mask,
                softmax_scale = self.dim_head ** -0.5,
                fused = False
            )
        else:
            queries = apply_rot2d(queries, query_cos, query_sin)
            keys = apply_rot2d(keys, key_cos, key_sin)
            out = F.scaled_dot_product_attention(queries, keys, values, attn_mask = attn_mask)

        if self.use_vo_rot:
            out = apply_rot2d(out, vo_query_cos, vo_query_sin, inverse = True)

        return rearrange(out, '(b v) h n d -> b h (v n) d', b = batch, v = num_views)
