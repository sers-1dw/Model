import torch
from solution.attacks import pgd
from fixtures import make_model, fixed_batch

def test_t3_eps_zero():
    m = make_model(); x, y = fixed_batch(4)
    xa = pgd(m, x, y, eps=0.0, steps=5)
    assert torch.equal(xa, x) and torch.isfinite(xa).all()

def test_t4_batch_independence():
    m = make_model(); x, y = fixed_batch(64)
    full = pgd(m, x, y, eps=0.05, steps=5, random_start=False)
    one = pgd(m, x[:1], y[:1], eps=0.05, steps=5, random_start=False)
    assert torch.allclose(full[:1], one, atol=1e-5)
