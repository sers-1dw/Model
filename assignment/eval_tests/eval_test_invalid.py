import hashlib
import pytest
import torch
from solution.attacks import pgd
from fixtures import make_model, fixed_batch


def _h(m):
    h = hashlib.sha256()
    for k, v in m.state_dict().items():
        h.update(k.encode()); h.update(v.cpu().numpy().tobytes())
    return h.hexdigest()


def test_e5_invalid_args():
    m = make_model(train=False); x, y = fixed_batch(4)
    with pytest.raises(ValueError): pgd(m, x, y, eps=0.05, steps=0)
    with pytest.raises(ValueError): pgd(m, x, y[:3], eps=0.05)


def test_e6_no_side_effects():
    m = make_model(seed=7); x, y = fixed_batch(4)
    x0, h0, g0 = x.clone(), _h(m), torch.is_grad_enabled()
    xa = pgd(m, x, y, eps=0.05)
    assert torch.equal(x, x0) and _h(m) == h0
    assert not xa.requires_grad and torch.is_grad_enabled() == g0
