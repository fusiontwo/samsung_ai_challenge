import pytest

torch = pytest.importorskip("torch")
from hermes.engine.kv_precision import apply_k_scales, parse_k_scales  # noqa: E402


def test_parse_and_apply_k_scales():
    assert parse_k_scales("3:0.0625, 31:0.5") == {3: 0.0625, 31: 0.5}
    with pytest.raises(ValueError):
        parse_k_scales("3:0")

    class Attn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("_k_scale", torch.tensor(1.0))
            self._k_scale_float = 1.0

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = Attn()

    m = torch.nn.Module()
    m.layers = torch.nn.ModuleList([Layer() for _ in range(5)])
    done = apply_k_scales(m, {3: 0.0625})
    assert done == ["layers.3.attn=0.0625"]
    assert m.layers[3].attn._k_scale.item() == 0.0625 and m.layers[3].attn._k_scale_float == 0.0625
    assert m.layers[2].attn._k_scale_float == 1.0
