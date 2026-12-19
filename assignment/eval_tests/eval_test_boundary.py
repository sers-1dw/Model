import torch
from solution.attacks import pgd
from fixtures import make_model, fixed_batch


class Boom(torch.nn.Module):
    def forward(self, x): raise RuntimeError("boom")


def test_e3_mode_restored_on_exception():
    m = Boom().train(); x, y = fixed_batch(2)
    try: pgd(m, x, y, eps=0.05)
    except Exception: pass
    assert m.training is True


def test_e4_determinism():
    m = make_model(seed=7); x, y = fixed_batch(4, seed=5)
    a = pgd(m, x, y, eps=0.05, seed=1); b = pgd(m, x, y, eps=0.05, seed=1)
    c = pgd(m, x, y, eps=0.05, seed=2)
    assert torch.equal(a, b) and not torch.equal(a, c)
