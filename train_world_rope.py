# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "einops>=0.8.0",
#   "einx>=0.3.0",
#   "fire",
#   "jaxtyping",
#   "PoPE-pytorch>=0.2.2",
#   "torch>=2.5",
#   "torch-einops-utils>=0.2.10",
#   "torchvision",
#   "tqdm",
# ]
# ///

import math
from math import pi
from time import perf_counter

import fire
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch import arange, cat, stack
from torch.optim import AdamW
from torch.nn.utils import clip_grad_norm_

import einx
from einops import einsum, rearrange, reduce
from torch_einops_utils import log_table
from torch_einops_utils.shape import size

from lvsm_pytorch import (
    LVSM,
    WorldRoPE,
    invert_intrinsics,
    to_intrinsics_matrix,
    to_rotation_matrix
)

# helpers

def exists(v):
    return v is not None

def psnr_from_mse(mse):
    return -10. * math.log10(max(mse, 1e-10))

def look_at_w2c(eye):
    up = torch.tensor([0., 1., 0.], device = eye.device, dtype = eye.dtype).expand_as(eye)

    z_axis = F.normalize(-eye, dim = -1)
    x_axis = F.normalize(torch.cross(up, z_axis, dim = -1), dim = -1)
    y_axis = torch.cross(z_axis, x_axis, dim = -1)

    rotation = stack((x_axis, y_axis, z_axis), dim = -2)
    translation = -einsum(rotation, eye, '... i j, ... j -> ... i')
    return rotation, translation

def camera_rays_world(intrinsics, rotations, translations, image_size):
    device = intrinsics.device

    coords = arange(image_size, device = device, dtype = torch.float32) + 0.5
    grid_y, grid_x = torch.meshgrid(coords, coords, indexing = 'ij')
    homog_grid = stack((grid_x, grid_y, torch.ones_like(grid_x)), dim = -1)

    rays_cam = einsum(invert_intrinsics(intrinsics), homog_grid, '... i j, h w j -> ... h w i')
    dir_cam = F.normalize(rays_cam, dim = -1)
    dir_world = einsum(rotations, dir_cam, '... i j, ... h w i -> ... h w j')
    origin = -einsum(rotations, translations, '... i j, ... i -> ... j')

    return origin, dir_world, dir_cam, grid_y

def to_world_plucker_rays(origin, dir_world):
    origin_exp = rearrange(origin, '... c -> ... 1 1 c').expand_as(dir_world)
    moment = torch.cross(origin_exp, dir_world, dim = -1)
    return rearrange(cat((dir_world, moment), dim = -1), '... h w c -> ... c h w')

# analytic 3d ray-sphere toy world

def sample_batch(batch, num_views, image_size, device, num_spheres = 5, focal_scale = 1.):
    sphere_centers = (torch.rand(batch, num_spheres, 3, device = device) * 2. - 1.) * 0.95
    sphere_radii = 0.22 + 0.20 * torch.rand(batch, num_spheres, device = device)
    sphere_colors = 0.15 + 0.85 * torch.rand(batch, num_spheres, 3, device = device)

    # orbiting cameras looking at origin

    azimuth = torch.rand(batch, num_views, device = device) * (2. * pi)
    elevation = (torch.rand(batch, num_views, device = device) * 2. - 1.) * 0.55
    radius = 2.6 + 0.8 * torch.rand(batch, num_views, device = device)

    eye = stack((
        radius * elevation.cos() * azimuth.cos(),
        radius * elevation.sin(),
        radius * elevation.cos() * azimuth.sin()
    ), dim = -1)

    rotations, translations = look_at_w2c(eye)

    focal, center = focal_scale * image_size, image_size * 0.5
    intrinsics_vec = torch.tensor([focal, focal, center, center], device = device).expand(batch, num_views, 4)
    intrinsics = to_intrinsics_matrix(intrinsics_vec)

    origin, dir_world, dir_cam, grid_y = camera_rays_world(intrinsics, rotations, translations, image_size)

    # analytic ray-sphere intersection: ||o + t d - c||^2 = r^2

    origin_to_center = einx.subtract('b v c, b m c -> b v m c', origin, sphere_centers)
    proj_b = einsum(origin_to_center, dir_world, 'b v m c, b v h w c -> b v h w m')
    dist_sq = origin_to_center.square().sum(dim = -1)
    quad_c = einx.subtract('b v m, b m -> b v 1 1 m', dist_sq, sphere_radii.square())
    discriminant = proj_b.square() - quad_c

    hit_dist = -proj_b - discriminant.clamp(min = 0.).sqrt()
    valid = (discriminant > 0.) & (hit_dist > 0.05)

    nearest_dist, hit_idx = hit_dist.masked_fill(~valid, 1e6).min(dim = -1)
    fg_mask = valid.any(dim = -1)

    # Lambertian shading

    ray_step = einx.multiply('b v h w, b v h w c -> b v h w c', nearest_dist, dir_world)
    hit_pos = einx.add('b v c, b v h w c -> b v h w c', origin, ray_step)
    hit_center = einx.get_at('b [m] c, b v h w -> b v h w c', sphere_centers, hit_idx)
    hit_color = einx.get_at('b [m] c, b v h w -> b v h w c', sphere_colors, hit_idx)

    normal = F.normalize(hit_pos - hit_center, dim = -1)
    light_dir = F.normalize(torch.tensor([0.6, 0.8, 0.5], device = device), dim = -1)
    shade = 0.3 + 0.7 * einsum(normal, light_dir, 'b v h w c, c -> b v h w').clamp(min = 0.)

    fg_rgb = einx.multiply('b v h w c, b v h w -> b v h w c', hit_color, shade)
    sky_t = grid_y / image_size
    bg_rgb = stack((0.10 + 0.08 * sky_t, 0.12 + 0.10 * sky_t, 0.18 + 0.12 * sky_t), dim = -1)

    images = einx.where('b v h w, b v h w c, h w c -> b v c h w', fg_mask, fg_rgb, bg_rgb).clamp(0., 1.)

    return dict(
        images = images,
        rays = to_world_plucker_rays(origin, dir_world),
        intrinsics = intrinsics,
        rotations = rotations,
        translations = translations,
        fg_mask = fg_mask,
        gt_depth = nearest_dist * dir_cam[..., 2]
    )

def apply_se3_shift(batch):
    intrinsics, rotations, translations = batch['intrinsics'], batch['rotations'], batch['translations']
    batch_size = size(intrinsics, '[b] v 3 3')
    image_size = size(batch['images'], 'b v c [h] w')

    rot_aug = to_rotation_matrix(torch.randn(batch_size, 4, device = intrinsics.device))
    trans_aug = (torch.rand(batch_size, 3, device = intrinsics.device) * 2. - 1.) * 6.

    rot_shifted = einsum(rotations, rot_aug, 'b v i c, b j c -> b v i j')
    trans_shifted = translations - einsum(rot_shifted, trans_aug, 'b v i j, b j -> b v i')
    origin, dir_world, _, _ = camera_rays_world(intrinsics, rot_shifted, trans_shifted, image_size)

    return {
        **batch,
        'rotations': rot_shifted,
        'translations': trans_shifted,
        'rays': to_world_plucker_rays(origin, dir_world)
    }

# train & evaluate

def forward_model(model, batch, use_world_rope, compute_loss = True):
    images = batch['images']
    kwargs = dict(
        input_images = images[:, 1:],
        target_images = images[:, 0] if compute_loss else None
    )

    if use_world_rope:
        intrinsics, rotations, translations = batch['intrinsics'], batch['rotations'], batch['translations']
        kwargs.update(
            input_cameras = (intrinsics[:, 1:], rotations[:, 1:], translations[:, 1:]),
            target_cameras = (intrinsics[:, 0], rotations[:, 0], translations[:, 0])
        )
    else:
        kwargs.update(
            input_rays = batch['rays'][:, 1:],
            target_rays = batch['rays'][:, 0]
        )

    return model(**kwargs)

@torch.no_grad()
def evaluate(model, eval_batches, use_world_rope):
    model.eval()
    mses, depth_corrs, fg_budgets, bg_budgets = [], [], [], []
    captured = {}

    def capture_last_gmm(module, args, _out):
        tokens, _, _, _, cache = args[:5]
        view_tokens = rearrange(tokens, 'b (v n) d -> b v n d', v = cache.num_views)
        captured['gmm'] = module.predict_gmm(view_tokens)

    rope_modules = [m for m in model.modules() if isinstance(m, WorldRoPE)]
    hook = rope_modules[-1].register_forward_hook(capture_last_gmm) if rope_modules else None

    try:
        patch = model.patch_size

        def patch_mean(t):
            return reduce(t, 'b v (gh p1) (gw p2) -> b v (gh gw)', 'mean', p1 = patch, p2 = patch)

        for batch in eval_batches:
            pred = forward_model(model, batch, use_world_rope, compute_loss = False)
            mses.append(F.mse_loss(pred, batch['images'][:, 0]).item())

            if 'gmm' not in captured:
                continue

            mix_weights, depths, _, budget_k = captured.pop('gmm')
            pred_depth = (mix_weights * depths).sum(dim = -1)

            fg_float = batch['fg_mask'].float()
            fg_frac = patch_mean(fg_float)
            gt_fg = fg_frac > 0.5
            gt_depth = patch_mean(batch['gt_depth'] * fg_float) / fg_frac.clamp(min = 1e-6)

            ctx_fg = gt_fg[:, 1:]
            pred_fg_depth = pred_depth[:, 1:][ctx_fg]
            gt_fg_depth = gt_depth[:, 1:][ctx_fg]

            if pred_fg_depth.numel() > 10 and pred_fg_depth.std() > 1e-6 and gt_fg_depth.std() > 1e-6:
                corr = torch.corrcoef(stack((pred_fg_depth, gt_fg_depth)))[0, 1].item()
                depth_corrs.append(corr)

            if exists(budget_k):
                ctx_k = budget_k[:, 1:]
                if ctx_fg.any():
                    fg_budgets.append(ctx_k[ctx_fg].mean().item())
                if (~ctx_fg).any():
                    bg_budgets.append(ctx_k[~ctx_fg].mean().item())
    finally:
        if exists(hook):
            hook.remove()

    metrics = dict(psnr = psnr_from_mse(sum(mses) / len(mses)))
    if depth_corrs:
        metrics['depth_r'] = sum(depth_corrs) / len(depth_corrs)
    if fg_budgets and bg_budgets:
        metrics['k_fg'] = sum(fg_budgets) / len(fg_budgets)
        metrics['k_bg'] = sum(bg_budgets) / len(bg_budgets)
    return metrics

def main(
    steps = 400,
    batch_size = 8,
    num_views = 5,
    image_size = 32,
    patch_size = 4,
    dim = 128,
    depth = 4,
    heads = 4,
    dim_head = 32,
    lr = 1e-3,
    eval_batches = 8,
    seed = 42,
    only = None
):
    device = torch.device(
        'cuda' if torch.cuda.is_available() else
        'mps' if torch.backends.mps.is_available() else
        'cpu'
    )
    print(f'device: {device} | steps: {steps} | {image_size}x{image_size} (patch {patch_size}) | {num_views - 1} ctx -> 1 tgt')

    # fixed validation splits shared across all variants

    torch.manual_seed(seed + 1000)
    val_id = [sample_batch(batch_size, num_views, image_size, device) for _ in range(eval_batches)]

    torch.manual_seed(seed + 1500)
    val_se3 = [apply_se3_shift(b) for b in val_id]

    torch.manual_seed(seed + 2000)
    val_zoom = [sample_batch(batch_size, num_views, image_size, device, focal_scale = 1.6) for _ in range(eval_batches)]

    variants = [
        ('plucker',          dict(use_world_rope = False)),
        ('world_rope',       dict(use_world_rope = True)),
        ('world_rope_colt5', dict(use_world_rope = True, use_coor_descent = True)),
        ('world_pope',       dict(use_world_rope = True, use_pope = True)),
        ('world_pope_colt5', dict(use_world_rope = True, use_pope = True, use_coor_descent = True)),
    ]

    if exists(only):
        variants = [v for v in variants if v[0] == only]

    records = []

    for name, mode_kwargs in variants:
        use_world_rope = mode_kwargs['use_world_rope']
        torch.manual_seed(seed)

        model = LVSM(
            dim = dim,
            max_image_size = image_size,
            patch_size = patch_size,
            depth = depth,
            heads = heads,
            dim_head = dim_head,
            perceptual_loss_weight = 0.,
            **mode_kwargs
        ).to(device)

        opt = AdamW(model.parameters(), lr = lr, weight_decay = 1e-2)
        t0 = perf_counter()

        pbar = tqdm(range(steps), desc = name, leave = False)
        for step in pbar:
            batch = sample_batch(batch_size, num_views, image_size, device)
            loss = forward_model(model, batch, use_world_rope)

            opt.zero_grad()
            loss.backward()
            clip_grad_norm_(model.parameters(), 1.)
            opt.step()

            if step % 50 == 0:
                pbar.set_postfix(mse = f'{loss.item():.4f}')

        elapsed = perf_counter() - t0
        id_metrics = evaluate(model, val_id, use_world_rope)
        se3_metrics = evaluate(model, val_se3, use_world_rope)
        zoom_metrics = evaluate(model, val_zoom, use_world_rope)

        records.append(dict(
            model = name,
            id_psnr = id_metrics['psnr'],
            se3_psnr = se3_metrics['psnr'],
            zoom_psnr = zoom_metrics['psnr'],
            depth_r = id_metrics.get('depth_r', float('nan')),
            k_fg = id_metrics.get('k_fg', float('nan')),
            k_bg = id_metrics.get('k_bg', float('nan')),
            sec = elapsed
        ))

    log_table(
        records,
        formatters = dict(
            id_psnr = '.2f',
            se3_psnr = '.2f',
            zoom_psnr = '.2f',
            depth_r = '.2f',
            k_fg = '.2f',
            k_bg = '.2f',
            sec = '.1f'
        )
    )

if __name__ == '__main__':
    fire.Fire(main)
