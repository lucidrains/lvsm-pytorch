from __future__ import annotations
from lvsm_pytorch.tensor_typing import Float, Int, Bool
from lvsm_pytorch.world_rope import (
    WorldRoPE,
    build_camera_cache,
    camera_to_local_rays,
    pack_cameras,
    prepare_cameras,
    to_intrinsics_matrix,
    to_rotation_matrix
)

import torchvision

import torch
from torch import nn, is_tensor, Tensor
from torch.nn import Module, ModuleList, RMSNorm
import torch.nn.functional as F

import einx
from einops.layers.torch import Rearrange
from einops import einsum, rearrange, reduce, repeat, pack, unpack

from torch_einops_utils import (
    lens_to_mask,
    pad_at_dim,
    pack_with_inverse
)
from torch_einops_utils.shape import shape, size, is_shape

"""
ein notation:
b - batch
n - sequence
h - height
w - width
c - channels (either 6 for plucker rays or 3 for rgb)
i - input images
"""

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def divisible_by(num, den):
    return (num % den) == 0

def l2norm(t, dim = -1, eps = 1e-6):
    return F.normalize(t, dim = dim, eps = eps)

def create_and_init_embed(embed_shape):
    params = nn.Parameter(torch.zeros(embed_shape))
    nn.init.normal_(params, std = 0.02)
    return params

# multi-head attention residual
# https://arxiv.org/abs/2601.21582
# https://arxiv.org/abs/2603.15031
# https://arxiv.org/abs/2607.27230

class AttentionResidual(Module):
    def __init__(
        self,
        dim,
        *,
        heads = 1,
        lora_rank = None
    ):
        super().__init__()
        self.heads = heads
        self.scale = dim ** -0.5

        lora_rank = default(lora_rank, min(64, dim // 2))
        assert 1 <= lora_rank < dim

        self.query_norm = RMSNorm(dim)
        self.key_norm = RMSNorm(dim)

        query_up = nn.Linear(lora_rank, dim * heads, bias = False)
        nn.init.zeros_(query_up.weight)

        self.to_query = nn.Sequential(
            RMSNorm(dim),
            nn.Linear(dim, lora_rank, bias = False),
            query_up,
            Rearrange('b s (h d) -> h b s d', h = heads)
        )

    def forward(self, layer_hiddens):
        stacked = torch.stack(layer_hiddens, dim = 0)
        latest = stacked[-1]

        query_delta = self.to_query(latest)
        query = self.query_norm(einx.add('b s d, h b s d -> h b s d', latest, query_delta))
        keys = self.key_norm(stacked)

        sim = einsum(query, keys, 'h b s d, l b s d -> h l b s') * self.scale
        attn = sim.softmax(dim = 1)

        out = einsum(attn, stacked, 'h l b s, l b s d -> h b s d')
        return out if self.heads > 1 else rearrange(out, '1 b s d -> b s d')

# unified transformer backbone (shared by base Plucker LVSM and WorldRoPE / PoPE / CoLT5)

class FeedForward(Module):
    def __init__(self, dim, mult = 4.):
        super().__init__()
        hidden_dim = int(dim * mult)
        self.proj_in = nn.Linear(dim, hidden_dim * 2, bias = False)
        self.proj_out = nn.Linear(hidden_dim, dim, bias = False)

    def forward(self, x):
        x, gate = self.proj_in(x).chunk(2, dim = -1)
        return self.proj_out(x * F.silu(gate))

class Attention(Module):
    def __init__(
        self,
        dim,
        *,
        heads = 8,
        dim_head = 64,
        res_heads = 1,
        qk_norm = True,
        use_world_rope = False,
        use_pope = False,
        use_coor_descent = False,
        world_rope_kwargs = dict()
    ):
        super().__init__()
        assert divisible_by(heads, res_heads), f'heads ({heads}) must be divisible by res_heads ({res_heads})'

        inner_dim = heads * dim_head
        heads_per_group = heads // res_heads
        self.dim_head = dim_head

        # grouped QKV projection: each residual head feeds its own subset of attention heads

        self.to_qkv_weight = nn.Parameter(torch.empty(res_heads, 3 * heads_per_group * dim_head, dim))
        nn.init.uniform_(self.to_qkv_weight, -(dim ** -0.5), dim ** -0.5)

        self.to_out = nn.Linear(inner_dim, dim, bias = False)

        self.q_norm = RMSNorm(dim_head) if qk_norm else nn.Identity()
        self.k_norm = RMSNorm(dim_head) if qk_norm else nn.Identity()

        self.world_rope = WorldRoPE(
            dim = dim,
            heads = heads,
            dim_head = dim_head,
            use_pope = use_pope,
            use_coor_descent = use_coor_descent,
            **world_rope_kwargs
        ) if use_world_rope else None

    def forward(self, tokens, mask = None, camera_cache = None):
        grouped = tokens if is_shape(tokens, 'g b s d') else rearrange(tokens, 'b s d -> 1 b s d')

        qkv = einsum(grouped, self.to_qkv_weight, 'g b s i, g o i -> b s g o')
        q, k, v = rearrange(qkv, 'b s g (three h d) -> three b (g h) s d', three = 3, d = self.dim_head)
        q, k = self.q_norm(q), self.k_norm(k)

        if exists(self.world_rope):
            pooled = reduce(grouped, 'g b s d -> b s d', 'mean')
            out = self.world_rope(pooled, q, k, v, camera_cache, mask = mask)
        else:
            attn_mask = rearrange(mask, 'b s -> b 1 1 s') if exists(mask) else None
            out = F.scaled_dot_product_attention(q, k, v, attn_mask = attn_mask)

        out = rearrange(out, 'b h s d -> b s (h d)')
        return self.to_out(out)

class Transformer(Module):
    def __init__(
        self,
        dim,
        *,
        depth = 12,
        heads = 8,
        dim_head = 64,
        ff_mult = 4.,
        qk_norm = True,
        attn_res_heads = None,
        attn_res_lora_rank = None,
        use_world_rope = False,
        use_pope = False,
        use_coor_descent = False,
        world_rope_kwargs = dict()
    ):
        super().__init__()
        attn_res_heads = default(attn_res_heads, heads)
        self.layers = ModuleList([])

        for _ in range(depth):
            self.layers.append(ModuleList([
                AttentionResidual(dim, heads = attn_res_heads, lora_rank = attn_res_lora_rank),
                RMSNorm(dim),
                Attention(
                    dim = dim,
                    heads = heads,
                    dim_head = dim_head,
                    res_heads = attn_res_heads,
                    qk_norm = qk_norm,
                    use_world_rope = use_world_rope,
                    use_pope = use_pope,
                    use_coor_descent = use_coor_descent,
                    world_rope_kwargs = world_rope_kwargs
                ),
                AttentionResidual(dim, heads = 1, lora_rank = attn_res_lora_rank),
                RMSNorm(dim),
                FeedForward(dim = dim, mult = ff_mult)
            ]))

        self.final_norm = RMSNorm(dim)

    def forward(
        self,
        tokens,
        mask = None,
        cameras = None,
        grid_size = None,
        patch_size = None
    ):
        camera_cache = build_camera_cache(cameras, grid_size, patch_size) if exists(cameras) else None
        layer_hiddens = []

        for attn_res, attn_norm, attn, ff_res, ff_norm, ff in self.layers:
            layer_hiddens.append(tokens)
            attn_in = attn_norm(attn_res(layer_hiddens))
            tokens = tokens + attn(attn_in, mask = mask, camera_cache = camera_cache)

            layer_hiddens.append(tokens)
            ff_in = ff_norm(ff_res(layer_hiddens))
            tokens = tokens + ff(ff_in)

        return self.final_norm(tokens)

# plucker ray transformer encoder
# it can accept a mask for either dropping out images or rays for a given sample in a batch
# this is needed to generalize for both supervised and self-supervised learning (MAE from Kaiming He)

class ImageAndPluckerRayEncoder(Module):
    def __init__(
        self,
        dim,
        *,
        max_image_size,
        patch_size,
        depth = 12,
        heads = 8,
        max_input_images = 32,
        dim_head = 64,
        channels = 3,
        rand_input_image_embed = True,
        add_axial_pos_emb = False,
        dropout_input_ray_prob = 0.,
        ff_mult = 4.,
        qk_norm = True,
        attn_res_heads = None,
        attn_res_lora_rank = None,
        use_world_rope = False,
        use_pope = False,
        use_coor_descent = False,
        world_rope_kwargs = dict()
    ):
        super().__init__()
        assert divisible_by(max_image_size, patch_size)

        self.patch_size = patch_size
        self.use_world_rope = use_world_rope

        # positional embeddings

        self.add_axial_pos_emb = add_axial_pos_emb
        self.width_embed = create_and_init_embed((max_image_size // patch_size, dim)) if add_axial_pos_emb else None
        self.height_embed = create_and_init_embed((max_image_size // patch_size, dim)) if add_axial_pos_emb else None

        self.input_image_embed = create_and_init_embed((max_input_images, dim)) if not use_world_rope else None

        self.rand_input_image_embed = rand_input_image_embed

        # raw data to patch tokens for attention

        patch_size_sq = patch_size ** 2

        self.images_to_patch_tokens = nn.Sequential(
            Rearrange('b i c (h p1) (w p2) -> b i h w (c p1 p2)', p1 = patch_size, p2 = patch_size),
            nn.Linear(channels * patch_size_sq, dim)
        )

        self.plucker_rays_to_patch_tokens = nn.Sequential(
            Rearrange('b i c (h p1) (w p2) -> b i h w (c p1 p2)', p1 = patch_size, p2 = patch_size),
            nn.Linear(6 * patch_size_sq, dim)
        )

        self.mask_ray_embed = create_and_init_embed(dim)
        self.mask_image_embed = create_and_init_embed(dim)

        self.decoder = Transformer(
            dim = dim,
            depth = depth,
            heads = heads,
            dim_head = dim_head,
            ff_mult = ff_mult,
            qk_norm = qk_norm,
            attn_res_heads = attn_res_heads,
            attn_res_lora_rank = attn_res_lora_rank,
            use_world_rope = use_world_rope,
            use_pope = use_pope,
            use_coor_descent = use_coor_descent,
            world_rope_kwargs = world_rope_kwargs
        )

        self.register_buffer('zero', torch.tensor(0.), persistent = False)

        # for tensor typing

        self._c = channels

    @property
    def device(self):
        return self.zero.device

    def forward(
        self,
        images: Float['b i {self._c} h w'],
        rays: Float['b i 6 h w'] | None = None,
        image_mask: Bool['b i'] | None = None,
        ray_mask: Bool['b i'] | None = None,
        num_images: Int['b'] | None = None,
        cameras: tuple[Tensor, ...] | None = None
    ):
        num_views, img_h, img_w = shape(images, 'b [i] c [h w]')
        view_mask = lens_to_mask(num_images, num_views) if exists(num_images) else None

        if self.use_world_rope:
            assert exists(cameras), 'use_world_rope = True requires cameras'
            assert not (exists(ray_mask) and ray_mask.any()), 'WorldRoPE cannot be used with ray_mask'

            cameras = prepare_cameras(cameras, view_mask)

            if not exists(rays):
                intrinsics = cameras[0]
                rays = camera_to_local_rays(intrinsics, img_h, img_w)
        else:
            assert exists(rays), 'rays must be provided when use_world_rope = False'

        # get image tokens

        image_tokens = self.images_to_patch_tokens(images)

        # get ray tokens

        ray_tokens = self.plucker_rays_to_patch_tokens(rays)

        # take care of masking either image or ray tokens

        if exists(image_mask):
            image_tokens = einx.where('b i, d, b i h w d -> b i h w d', image_mask, self.mask_image_embed, image_tokens)

        if exists(ray_mask):
            ray_tokens = einx.where('b i, d, b i h w d -> b i h w d', ray_mask, self.mask_ray_embed, ray_tokens)

        # input tokens have summed contribution from image + rays

        tokens = image_tokens + ray_tokens

        # optionally add axial positional embeddings

        batch, image_ray_pairs, height, width, _ = shape(tokens, 'b i h w d')

        if self.add_axial_pos_emb:

            height_embed = self.height_embed[:height]
            width_embed = self.width_embed[:width]

            tokens = einx.add('b i h w d, h d, w d -> b i h w d', tokens, height_embed, width_embed)

        # add input image embeddings, make it random to prevent overfitting

        if exists(self.input_image_embed):
            if self.rand_input_image_embed and self.training:
                max_num_images = size(self.input_image_embed, '[m] d')

                randperm = torch.randn((batch, max_num_images), device = self.device).argsort(dim = -1)
                randperm = randperm[:, :image_ray_pairs]

                rand_input_image_embed = self.input_image_embed[randperm]

                tokens = einx.add('b i h w d, b i d -> b i h w d', tokens, rand_input_image_embed)
            else:
                input_image_embed = self.input_image_embed[:image_ray_pairs]
                tokens = einx.add('b i h w d, i d -> b i h w d', tokens, input_image_embed)

        # take care of variable number of input images

        mask = repeat(view_mask, 'b i -> b (i hw)', hw = height * width) if exists(view_mask) else None

        # attention

        tokens, inverse_pack = pack_with_inverse([tokens], 'b * d')

        embed = self.decoder(
            tokens,
            mask = mask,
            cameras = cameras,
            grid_size = (height, width),
            patch_size = self.patch_size
        )

        embed, = inverse_pack(embed)

        return embed

# improvised masked autoencoder class

def get_mask_subset_prob(
    mask: Float['b n'],
    prob: float | Float['b'],
    min_mask: int = 0,
    min_keep_mask: int = 0
):
    batch, seq = shape(mask, 'b n')
    device = mask.device

    if is_tensor(prob):
        prob = rearrange(prob, 'b -> b 1')

    total = mask.sum(dim = -1, keepdim = True)

    max_mask = (total - min_keep_mask).clamp(min = 0)

    num_to_mask = (total * prob).long().clamp(min = min_mask)
    num_to_mask = torch.minimum(num_to_mask, max_mask)

    logits = torch.rand((batch, seq), device = device)
    logits = logits.masked_fill(~mask, -1)

    randperm = logits.argsort(dim = -1).argsort(dim = -1).float()

    num_padding = (~mask).sum(dim = -1, keepdim = True)
    randperm -= num_padding

    subset_mask = randperm < num_to_mask
    subset_mask.masked_fill_(~mask, False)
    return subset_mask

class MAE(Module):
    def __init__(
        self,
        lvsm: LVSM,
        frac_masked = 0.5,                  # 1 in 2 image/ray pair to be masked out. minimum set to 1
        frac_images_to_ray_masked = 0.5,    # for a given image/ray pair that is masked, the proportion of images being masked vs rays (1. would be only images masked, 0. would be only rays masked). they cannot be both masked
        image_to_ray_loss_weight = 1.
    ):
        super().__init__()

        self.lvsm = lvsm
        dim = lvsm.dim
        patch_size = lvsm.patch_size

        assert 0. < frac_masked < 1.
        assert 0. < frac_images_to_ray_masked < 1.

        self.frac_masked = frac_masked
        self.frac_images_to_ray_masked = frac_images_to_ray_masked

        self.unpatchify_to_rays = nn.Sequential(
            nn.Linear(dim, 6 * patch_size ** 2),
            Rearrange('... h w (c p1 p2) -> ... c (h p1) (w p2)', p1 = patch_size, p2 = patch_size, c = 6)
        )

        self._c = lvsm._c

        # loss related

        self.image_to_ray_loss_weight = image_to_ray_loss_weight

    def forward(
        self,
        images: Float['b i {self._c} h w'],
        rays: Float['b i 6 h w'],
        num_images: Int['b'] | None = None,
        return_image_and_ray_recon = False,
        return_loss_breakdown = False
    ):
        batch, image_ray_pairs = shape(images, '[b i] c h w')
        device = images.device

        # first get the full mask - True means sample exists

        if not exists(num_images):
            mask = torch.ones((batch, image_ray_pairs), device = device, dtype = torch.bool)
        else:
            mask = lens_to_mask(num_images, image_ray_pairs)

        assert (mask.sum(dim = -1) > 1).all(), 'need to have at least 2 image / ray to do self supervised learning'

        # get the images / rays to be masked

        image_ray_mask = get_mask_subset_prob(mask, self.frac_masked, min_mask = 1)

        # then determine the image mask vs the ray mask

        image_mask = get_mask_subset_prob(image_ray_mask, self.frac_images_to_ray_masked)
        ray_mask = image_ray_mask & ~image_mask

        # attention is all you need for 3d understanding w/ overparameterized plucker ray rep

        tokens = self.lvsm.image_and_ray_encoder(
            images = images,
            rays = rays,
            image_mask = image_mask,
            ray_mask = ray_mask,
            num_images = num_images
        )

        # determine loss

        pred_rays = self.unpatchify_to_rays(tokens[ray_mask])
        pred_images = self.lvsm.unpatchify_to_image(tokens[image_mask])

        image_recon_loss = F.mse_loss(
            images[image_mask],
            pred_images,
            reduction = 'none'
        )

        ray_recon_loss = F.mse_loss(
            rays[ray_mask],
            pred_rays,
            reduction = 'none'
        )

        total_loss = torch.cat((image_recon_loss.flatten() * self.image_to_ray_loss_weight, ray_recon_loss.flatten())).mean()

        loss_breakdown = (image_recon_loss, ray_recon_loss)

        recons = ((image_mask, pred_images), (ray_mask, pred_rays))

        if not return_loss_breakdown and not return_image_and_ray_recon:
            return total_loss

        if return_loss_breakdown and not return_image_and_ray_recon:
            return total_loss, loss_breakdown

        if not return_loss_breakdown and return_image_and_ray_recon:
            return total_loss, recons

        return total_loss, (loss_breakdown, recons)

# main class

class LVSM(Module):
    def __init__(
        self,
        dim,
        *,
        max_image_size,
        patch_size,
        depth = 12,
        heads = 8,
        max_input_images = 32,
        dim_head = 64,
        channels = 3,
        rand_input_image_embed = True,
        dropout_input_ray_prob = 0.,
        ff_mult = 4.,
        qk_norm = True,
        attn_res_heads = None,
        attn_res_lora_rank = None,
        use_world_rope = False,
        use_pope = False,
        use_coor_descent = False,
        world_rope_kwargs = dict(),
        perceptual_loss_weight = 0.5    # they use 0.5 for scene-level, 1.0 for object-level
    ):
        super().__init__()
        assert divisible_by(max_image_size, patch_size)
        assert not (use_world_rope and dropout_input_ray_prob > 0.)

        self.dim = dim
        self.patch_size = patch_size
        self.use_world_rope = use_world_rope
        patch_size_sq = patch_size ** 2

        self.input_ray_dropout = nn.Dropout(dropout_input_ray_prob)

        self.image_and_ray_encoder = ImageAndPluckerRayEncoder(
            dim = dim,
            max_image_size = max_image_size,
            patch_size = patch_size,
            depth = depth,
            heads = heads,
            max_input_images = max_input_images,
            dim_head = dim_head,
            channels = channels,
            rand_input_image_embed = rand_input_image_embed,
            ff_mult = ff_mult,
            qk_norm = qk_norm,
            attn_res_heads = attn_res_heads,
            attn_res_lora_rank = attn_res_lora_rank,
            use_world_rope = use_world_rope,
            use_pope = use_pope,
            use_coor_descent = use_coor_descent,
            world_rope_kwargs = world_rope_kwargs
        )

        self.unpatchify_to_image = nn.Sequential(
            nn.Linear(dim, channels * patch_size_sq),
            nn.Sigmoid(),
            Rearrange('... h w (c p1 p2) -> ... c (h p1) (w p2)', p1 = patch_size, p2 = patch_size, c = channels)
        )

        self.has_perceptual_loss = perceptual_loss_weight > 0. and channels == 3
        self.perceptual_loss_weight = perceptual_loss_weight

        self.register_buffer('zero', torch.tensor(0.), persistent = False)

        # for tensor typing

        self._c = channels

    @property
    def device(self):
        return self.zero.device

    @property
    def vgg(self):

        if not self.has_perceptual_loss:
            return None

        if hasattr(self, '_vgg'):
            return self._vgg[0]

        vgg = torchvision.models.vgg16(pretrained = True)
        vgg.classifier = nn.Sequential(*vgg.classifier[:-2])
        vgg.requires_grad_(False)

        self._vgg = [vgg]
        return vgg.to(self.device)

    def encode(
        self,
        images: Float['b i {self._c} h w'],
        rays: Float['b i 6 h w'] | None = None,
        cameras: tuple[Tensor, ...] | None = None,
        num_images: Int['b'] | None = None,
        **kwargs
    ):
        return self.image_and_ray_encoder(
            images = images,
            rays = rays,
            cameras = cameras,
            num_images = num_images,
            **kwargs
        )

    def forward(
        self,
        input_images: Float['b i {self._c} h w'],
        input_rays: Float['b i 6 h w'] | None = None,
        target_rays: Float['b 6 h w'] | None = None,
        target_images: Float['b {self._c} h w'] | None = None,
        num_input_images: Int['b'] | None = None,
        input_cameras: tuple[Tensor, ...] | None = None,
        target_cameras: tuple[Tensor, ...] | None = None,
        return_loss_breakdown = False,
        return_embed = False
    ):
        # ray mask, by default attend using all rays, but this may not be true for MAE

        batch, num_input = shape(input_images, '[b i] c h w')

        ray_mask = torch.zeros((batch, num_input), device = self.device, dtype = torch.bool)
        image_mask = torch.zeros((batch, num_input), device = self.device, dtype = torch.bool)

        # maybe dropout input rays

        dropout_mask = self.input_ray_dropout((~ray_mask).float())
        ray_mask = dropout_mask == 0.

        # target ray will never be masked out

        ray_mask = F.pad(ray_mask, (1, 0), value = False)

        # place the target image and ray at the very left-hand side

        # add a dummy image for the target image being predicted
        # target mask will be set to True

        images = pad_at_dim(input_images, (1, 0), dim = 1)
        image_mask = F.pad(image_mask, (1, 0), value = True)

        # pack target at index 0 followed by inputs

        rays = None
        if exists(input_rays) or exists(target_rays):
            assert exists(input_rays) and exists(target_rays)
            rays, _ = pack([target_rays, input_rays], 'b * c h w')
        else:
            assert self.use_world_rope, 'input_rays and target_rays must be passed when use_world_rope = False'

        cameras = pack_cameras(target_cameras, input_cameras) if self.use_world_rope else None

        # add 1 to num_input_images for target

        if exists(num_input_images):
            num_input_images = num_input_images + 1

        # image and plucker ray encoder

        tokens = self.image_and_ray_encoder(
            images = images,
            rays = rays,
            ray_mask = ray_mask,
            image_mask = image_mask,
            num_images = num_input_images,
            cameras = cameras
        )

        # extract target tokens

        target_tokens, input_tokens = tokens[:, 0], tokens[:, 1:]

        # allow for returning embeddings (which should contain rich geometric information)

        if return_embed:
            return target_tokens, input_tokens

        # project back to image

        pred_target_images = self.unpatchify_to_image(target_tokens)

        if not exists(target_images):
            return pred_target_images

        loss = F.mse_loss(pred_target_images, target_images)

        perceptual_loss = self.zero

        if self.has_perceptual_loss:
            self.vgg.eval()

            target_image_vgg_feats = self.vgg(target_images)
            pred_target_image_vgg_feats = self.vgg(pred_target_images)

            perceptual_loss = F.mse_loss(target_image_vgg_feats, pred_target_image_vgg_feats)

        total_loss = (
            loss +
            perceptual_loss * self.perceptual_loss_weight
        )

        if not return_loss_breakdown:
            return total_loss

        return total_loss, (loss, perceptual_loss)

# a wrapper for converting camera in/ex - trinsics into the Plucker 6D representation
# complete noob in this area, but following figure 2. in https://arxiv.org/html/2402.14817v1
# feel free to open an issue if you see some obvious error

def to_plucker_rays(
    intrinsic_rotation: Float['... 3 3'] | Float['... 4'],
    extrinsic_rotation: Float['... 3 3'] | Float['... 4'],
    translation: Float['... 3'],
    uniform_points: Float['... 3 h w'],
) -> Float['... 6 h w']:

    intrinsic_rotation = to_intrinsics_matrix(intrinsic_rotation)
    extrinsic_rotation = to_rotation_matrix(extrinsic_rotation)

    K_inv = torch.linalg.inv(intrinsic_rotation)

    direction = einsum(extrinsic_rotation, K_inv, uniform_points, '... c1 c2, ... c1 c0, ... c0 h w -> ... c2 h w')
    direction = l2norm(direction, dim = -3)
    points = einsum(-extrinsic_rotation, translation, '... c1 c2, ... c1 -> ... c2')

    height, width = shape(direction, '... c [h w]')
    points = repeat(points, '... c -> ... c h w', h = height, w = width)

    moments = torch.cross(points, direction, dim = -3)

    return torch.cat((direction, moments), dim = -3)

class CameraWrapper(Module):
    def __init__(
        self,
        lvsm: LVSM
    ):
        super().__init__()
        self.lvsm = lvsm

        # tensor typing

        self._c = lvsm._c

    def encode(
        self,
        intrinsic_rotation: Float['b i 3 3'] | Float['b i 4'],
        extrinsic_rotation: Float['b i 3 3'] | Float['b i 4'],
        translation: Float['b i 3'],
        images: Float['b i {self._c} h w'],
        uniform_points: Float['b i 3 h w'] | None = None,
        num_images: Int['b'] | None = None,
        **kwargs
    ):
        if self.lvsm.use_world_rope:
            return self.lvsm.encode(
                images = images,
                cameras = (intrinsic_rotation, extrinsic_rotation, translation),
                num_images = num_images,
                **kwargs
            )

        rays = to_plucker_rays(
            intrinsic_rotation,
            extrinsic_rotation,
            translation,
            uniform_points
        )

        return self.lvsm.encode(
            images = images,
            rays = rays,
            num_images = num_images,
            **kwargs
        )

    def forward(
        self,
        input_intrinsic_rotation: Float['b i 3 3'] | Float['b i 4'],
        input_extrinsic_rotation: Float['b i 3 3'] | Float['b i 4'],
        input_translation: Float['b i 3'],
        input_uniform_points: Float['b i 3 h w'] | None = None,
        target_intrinsic_rotation: Float['b 3 3'] | Float['b 4'] | None = None,
        target_extrinsic_rotation: Float['b 3 3'] | Float['b 4'] | None = None,
        target_translation: Float['b 3'] | None = None,
        target_uniform_points: Float['b 3 h w'] | None = None,
        input_images: Float['b i {self._c} h w'] | None = None,
        target_images: Float['b {self._c} h w'] | None = None,
        num_input_images: Int['b'] | None = None,
        return_loss_breakdown = False
    ):
        if self.lvsm.use_world_rope:
            return self.lvsm(
                input_images = input_images,
                target_images = target_images,
                input_cameras = (input_intrinsic_rotation, input_extrinsic_rotation, input_translation),
                target_cameras = (target_intrinsic_rotation, target_extrinsic_rotation, target_translation),
                num_input_images = num_input_images,
                return_loss_breakdown = return_loss_breakdown
            )

        input_intrinsics = to_intrinsics_matrix(input_intrinsic_rotation)
        target_intrinsics = to_intrinsics_matrix(target_intrinsic_rotation)
        input_extrinsics = to_rotation_matrix(input_extrinsic_rotation)
        target_extrinsics = to_rotation_matrix(target_extrinsic_rotation)

        intrinsic_rotation, packed_shape = pack([input_intrinsics, target_intrinsics], '* i j')
        extrinsic_rotation, _ = pack([input_extrinsics, target_extrinsics], '* i j')
        translation, _ = pack([input_translation, target_translation], '* j')
        uniform_points, _ = pack([input_uniform_points, target_uniform_points], '* c h w')

        plucker_rays = to_plucker_rays(
            intrinsic_rotation,
            extrinsic_rotation,
            translation,
            uniform_points
        )

        input_rays, target_rays = unpack(plucker_rays, packed_shape, '* c h w')

        out = self.lvsm(
            input_images = input_images,
            input_rays = input_rays,
            target_rays = target_rays,
            target_images = target_images,
            num_input_images = num_input_images,
            return_loss_breakdown = return_loss_breakdown
        )

        return out

class MAECameraWrapper(Module):
    def __init__(
        self,
        mae: MAE
    ):
        super().__init__()
        self.mae = mae

        # tensor typing

        self._c = mae._c

    def forward(
        self,
        intrinsic_rotation: Float['b i 3 3'] | Float['b i 4'],
        extrinsic_rotation: Float['b i 3 3'] | Float['b i 4'],
        translation: Float['b i 3'],
        uniform_points: Float['b i 3 h w'],
        images: Float['b i {self._c} h w'],
        num_images: Int['b'] | None = None,
        **kwargs
    ):

        rays = to_plucker_rays(
            intrinsic_rotation,
            extrinsic_rotation,
            translation,
            uniform_points
        )

        out = self.mae(
            images = images,
            rays = rays,
            num_images = num_images,
            **kwargs
        )

        return out
