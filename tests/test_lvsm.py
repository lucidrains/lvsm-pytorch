import pytest
import torch

from lvsm_pytorch import (
    LVSM,
    CameraWrapper,
    MAE,
    WorldRoPE,
    camera_to_local_rays,
    coor_descent,
    to_plucker_rays
)

param = pytest.mark.parametrize

def make_cameras(batch, views, image_size = 32, device = 'cpu'):
    intrinsics = torch.zeros(batch, views, 3, 3, device = device)
    intrinsics[..., 0, 0] = image_size
    intrinsics[..., 1, 1] = image_size
    intrinsics[..., 0, 2] = image_size * 0.5
    intrinsics[..., 1, 2] = image_size * 0.5
    intrinsics[..., 2, 2] = 1.

    angles = torch.linspace(-0.4, 0.4, views, device = device)[None].expand(batch, views)
    c, s = angles.cos(), angles.sin()
    rotations = torch.zeros(batch, views, 3, 3, device = device)
    rotations[..., 0, 0] = c
    rotations[..., 0, 2] = s
    rotations[..., 1, 1] = 1.
    rotations[..., 2, 0] = -s
    rotations[..., 2, 2] = c

    translations = torch.zeros(batch, views, 3, device = device)
    translations[..., 2] = 2.5
    translations[..., 0] = torch.linspace(-0.5, 0.5, views, device = device)[None]
    return intrinsics, rotations, translations

def test_plucker_lvsm_and_mae():
    images = torch.randn(2, 3, 4, 32, 32)
    rays = torch.randn(2, 3, 6, 32, 32)
    target_rays = torch.randn(2, 6, 32, 32)
    target_images = torch.rand(2, 4, 32, 32)

    model = LVSM(dim = 64, max_image_size = 32, patch_size = 8, channels = 4, depth = 2, heads = 4, dim_head = 16)
    model(input_images = images, input_rays = rays, target_rays = target_rays, target_images = target_images).backward()

    pred = model(input_images = images, input_rays = rays, target_rays = target_rays)
    assert pred.shape == target_images.shape

    model.eval()
    embed1 = model.encode(images = images, rays = rays)
    embed2 = model.encode(images = images, rays = rays)
    assert embed1.shape == (2, 3, 4, 4, 64)
    assert torch.allclose(embed1, embed2)

    mae = MAE(lvsm = model)
    mae(torch.randn(2, 4, 4, 32, 32), torch.randn(2, 4, 6, 32, 32)).backward()

    intrinsics, _, _ = make_cameras(1, 2, 16)
    coords = torch.arange(16, dtype = torch.float32) + 0.5
    gy, gx = torch.meshgrid(coords, coords, indexing = 'ij')
    uniform = torch.stack((gx, gy, torch.ones_like(gx)), dim = 0).expand(1, 2, 3, 16, 16)

    plucker = to_plucker_rays(intrinsics, torch.eye(3).expand(1, 2, 3, 3), torch.zeros(1, 2, 3), uniform)
    assert torch.allclose(plucker, camera_to_local_rays(intrinsics, 16, 16), atol = 1e-5)

@param('mixed', (False, True))
@param('use_pope', (False, True))
@param('use_coor_descent', (False, True))
def test_world_rope_modes(mixed, use_pope, use_coor_descent):
    torch.manual_seed(0)
    intrinsics, rotations, translations = make_cameras(2, 4, 32)
    images = torch.rand(2, 3, 3, 32, 32)
    target_images = torch.rand(2, 3, 32, 32)

    model = LVSM(
        dim = 64, max_image_size = 32, patch_size = 8, depth = 2, heads = 4, dim_head = 16,
        perceptual_loss_weight = 0.,
        use_world_rope = True,
        use_pope = use_pope,
        use_coor_descent = use_coor_descent,
        world_rope_kwargs = dict(mixed = mixed)
    )

    loss = model(
        input_images = images,
        target_images = target_images,
        input_cameras = (intrinsics[:, :3], rotations[:, :3], translations[:, :3]),
        target_cameras = (intrinsics[:, 3], rotations[:, 3], translations[:, 3])
    )
    loss.backward()

    world_rope0 = next(m for m in model.modules() if isinstance(m, WorldRoPE))
    assert world_rope0.to_gmm.weight.grad.abs().sum() > 0

    if use_pope:
        assert world_rope0.pope_bias.grad.abs().sum() > 0

    if use_coor_descent:
        assert world_rope0.to_budget_k.weight.grad.abs().sum() > 0

def test_dim4_intrinsics_quaternions_and_w2c():
    torch.manual_seed(0)
    intrinsics, rotations, translations = make_cameras(2, 4, 32)
    images = torch.rand(2, 3, 3, 32, 32)

    intrinsics_4 = torch.stack((
        intrinsics[..., 0, 0],
        intrinsics[..., 1, 1],
        intrinsics[..., 0, 2],
        intrinsics[..., 1, 2]
    ), dim = -1)

    angles = torch.linspace(-0.4, 0.4, 4)[None].expand(2, 4)
    zeros = torch.zeros_like(angles)
    quats = torch.stack((torch.cos(angles * 0.5), zeros, torch.sin(angles * 0.5), zeros), dim = -1)

    w2c = torch.eye(4).repeat(2, 4, 1, 1)
    w2c[..., :3, :3] = rotations
    w2c[..., :3, 3] = translations

    model = LVSM(
        dim = 64, max_image_size = 32, patch_size = 8, depth = 2, heads = 4, dim_head = 16,
        perceptual_loss_weight = 0.,
        use_world_rope = True,
        use_pope = True,
        use_coor_descent = True
    ).eval()

    with torch.no_grad():
        out_mat = model(
            input_images = images,
            input_cameras = (intrinsics[:, :3], rotations[:, :3], translations[:, :3]),
            target_cameras = (intrinsics[:, 3], rotations[:, 3], translations[:, 3])
        )
        out_vec4 = model(
            input_images = images,
            input_cameras = (intrinsics_4[:, :3], quats[:, :3], translations[:, :3]),
            target_cameras = (intrinsics_4[:, 3], quats[:, 3], translations[:, 3])
        )
        out_w2c = model(
            input_images = images,
            input_cameras = (intrinsics[:, :3], w2c[:, :3]),
            target_cameras = (intrinsics[:, 3], w2c[:, 3])
        )

    assert torch.allclose(out_mat, out_vec4, atol = 1e-5)
    assert torch.allclose(out_mat, out_w2c, atol = 1e-5)

    # variable num_input_images with singular padded slot

    intrinsics_pad = intrinsics.clone()
    intrinsics_pad[0, 2].zero_()

    out_var = model(
        input_images = images,
        input_cameras = (intrinsics_pad[:, :3], rotations[:, :3], translations[:, :3]),
        target_cameras = (intrinsics_pad[:, 3], rotations[:, 3], translations[:, 3]),
        num_input_images = torch.tensor([2, 3])
    )
    assert torch.isfinite(out_var).all()

def test_se3_invariance_via_camera_wrapper():
    torch.manual_seed(0)
    intrinsics, rotations, translations = make_cameras(1, 3, 32)
    images = torch.rand(1, 2, 3, 32, 32)

    lvsm = LVSM(
        dim = 64, max_image_size = 32, patch_size = 8, depth = 2, heads = 4, dim_head = 16,
        perceptual_loss_weight = 0.,
        use_world_rope = True,
        use_pope = True
    ).eval()
    wrapper = CameraWrapper(lvsm)

    angle = torch.tensor(0.73)
    c, s = angle.cos(), angle.sin()
    rot_aug = torch.tensor([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    trans_aug = torch.tensor([5., -3., 4.])

    rot_shift = rotations @ rot_aug.T
    trans_shift = translations - (rot_shift @ trans_aug)

    with torch.no_grad():
        out1 = wrapper(
            intrinsics[:, :2], rotations[:, :2], translations[:, :2],
            target_intrinsic_rotation = intrinsics[:, 2],
            target_extrinsic_rotation = rotations[:, 2],
            target_translation = translations[:, 2],
            input_images = images
        )
        out2 = wrapper(
            intrinsics[:, :2], rot_shift[:, :2], trans_shift[:, :2],
            target_intrinsic_rotation = intrinsics[:, 2],
            target_extrinsic_rotation = rot_shift[:, 2],
            target_translation = trans_shift[:, 2],
            input_images = images
        )

        embed1 = wrapper.encode(intrinsics[:, :2], rotations[:, :2], translations[:, :2], images)
        embed2 = wrapper.encode(intrinsics[:, :2], rot_shift[:, :2], trans_shift[:, :2], images)

    assert torch.allclose(out1, out2, atol = 1e-4)
    assert embed1.shape == (1, 2, 4, 4, 64)
    assert torch.allclose(embed1, embed2, atol = 1e-4)

    # out-of-bounds projected keys must be zeroed

    from lvsm_pytorch.world_rope import build_camera_cache

    far_trans = translations[:, :2].clone()
    far_trans[0, 1, 0] = 50.
    cache = build_camera_cache((intrinsics[:, :2], rotations[:, :2], far_trans), grid_size = (4, 4), patch_size = 8)
    rope = next(m for m in lvsm.modules() if isinstance(m, WorldRoPE))

    _, _, key_cos, key_sin = rope.compute_rotations(
        cache,
        torch.full((1, 2, 16, 4), 0.25),
        torch.ones(1, 2, 16, 4),
        torch.full((1, 2, 16, 4), 0.1)
    )
    assert torch.allclose(key_cos[0, :, 16:], torch.zeros_like(key_cos[0, :, 16:]), atol = 1e-6)
    assert torch.allclose(key_sin[0, :, 16:], torch.zeros_like(key_sin[0, :, 16:]), atol = 1e-6)

def test_coor_descent_differentiable_k():
    scores = torch.tensor([[2., 1., 0.2, -0.5, -1.5, -2.5]], requires_grad = True)
    budget_k = torch.tensor([2.5], requires_grad = True)

    gates = coor_descent(scores, k = budget_k)
    assert abs(gates.sum().item() - 2.5) < 0.15

    (gates * torch.arange(6).float()).sum().backward()
    assert budget_k.grad.abs().item() > 0

@pytest.mark.skipif(not torch.backends.mps.is_available(), reason = 'MPS required')
def test_world_pope_mps_eval_matches_grad():
    torch.manual_seed(0)
    device = 'mps'
    intrinsics, rotations, translations = make_cameras(1, 3, 32, device = device)
    images = torch.rand(1, 2, 3, 32, 32, device = device)

    model = LVSM(
        dim = 64, max_image_size = 32, patch_size = 8, depth = 2, heads = 4, dim_head = 16,
        perceptual_loss_weight = 0.,
        use_world_rope = True,
        use_pope = True,
        use_coor_descent = True
    ).to(device).eval()

    cam_kwargs = dict(
        input_cameras = (intrinsics[:, :2], rotations[:, :2], translations[:, :2]),
        target_cameras = (intrinsics[:, 2], rotations[:, 2], translations[:, 2])
    )

    with torch.no_grad():
        out_no_grad = model(input_images = images, **cam_kwargs)

    with torch.enable_grad():
        out_grad = model(input_images = images.clone().requires_grad_(True), **cam_kwargs).detach()

    assert torch.allclose(out_no_grad, out_grad, atol = 1e-4)
