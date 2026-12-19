import torch
from solution.attacks import pgd, channel_mask
from fixtures import make_model, fixed_batch, acc

def test_t1_pgd_linf_budget_and_drop():
    m = make_model(); x, y = fixed_batch(8)
    xa = pgd(m, x, y, eps=0.05, steps=10, norm="linf", seed=0)
    assert (xa - x).abs().max() <= 0.05 + 1e-6
    assert acc(m, x, y) - acc(m, xa, y) >= 0.30

def test_t2_channel_mask():
    d = torch.randn(22, 1000)
    out = channel_mask(d, [0, 1, 2])
    assert torch.count_nonzero(out[3:]) == 0
    assert torch.equal(out[:3], d[:3])
