"""LeJEPA with custom (non-timm) encoders and an explicit ``embed_dim``."""

import pytest
import torch
import torch.nn as nn

from stable_pretraining.methods import LeJEPA

pytestmark = pytest.mark.unit

B = 2


class _NoEmbedDimEncoder(nn.Module):
    """Mimics encoders (e.g. MONAI ViT) that do not expose ``.embed_dim``."""

    def __init__(self, in_features: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(in_features, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _Volumetric3DEncoder(nn.Module):
    """3D encoder: a 2D dummy forward pass would fail on it."""

    def __init__(self, out_dim: int = 16):
        super().__init__()
        self.conv = nn.Conv3d(1, out_dim, kernel_size=4, stride=4)
        self.pool = nn.AdaptiveAvgPool3d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.conv(x)).flatten(1)


def _small_lejepa(**kwargs) -> LeJEPA:
    return LeJEPA(n_slices=16, n_points=5, **kwargs)


def test_custom_module_with_explicit_embed_dim_trains():
    encoder = _NoEmbedDimEncoder(in_features=3 * 8 * 8, out_dim=32)
    model = _small_lejepa(encoder_name=encoder, embed_dim=32)
    assert model.backbone is encoder
    assert model.embed_dim == 32

    model.train()
    views = [torch.randn(B, 3, 8, 8) for _ in range(2)]
    out = model(global_views=views, local_views=views)
    assert torch.isfinite(out.loss)
    out.loss.backward()
    assert encoder.net[1].weight.grad is not None


def test_custom_module_embed_dim_read_from_attribute():
    encoder = _NoEmbedDimEncoder(in_features=3 * 8 * 8, out_dim=24)
    encoder.embed_dim = 24
    model = _small_lejepa(encoder_name=encoder)
    assert model.embed_dim == 24


def test_custom_module_without_embed_dim_raises_clear_error():
    encoder = _NoEmbedDimEncoder(in_features=3 * 8 * 8, out_dim=32)
    with pytest.raises(ValueError, match="pass `embed_dim=`"):
        _small_lejepa(encoder_name=encoder)


def test_volumetric_encoder_train_and_eval():
    encoder = _Volumetric3DEncoder(out_dim=16)
    model = _small_lejepa(encoder_name=encoder, embed_dim=16)

    model.train()
    vols = [torch.randn(B, 1, 16, 16, 16) for _ in range(2)]
    out = model(global_views=vols, local_views=vols[:1])
    assert torch.isfinite(out.loss)

    model.eval()
    with torch.no_grad():
        out = model(images=vols[0])
    assert out.embedding.shape == (B, 16)


def test_invalid_encoder_type_raises():
    with pytest.raises(TypeError, match="timm model name or an nn.Module"):
        _small_lejepa(encoder_name=123)


def test_timm_string_still_infers_embed_dim():
    model = _small_lejepa(encoder_name="vit_tiny_patch16_224")
    assert model.embed_dim == 192
