from solution.attacks import pgd, fgsm, universal_perturbation
from fixtures import make_model, fixed_batch, acc


def test_e1_other_seed_and_eps():
    m = make_model(seed=7); x, y = fixed_batch(16, seed=999)
    xa = pgd(m, x, y, eps=0.1, steps=10, norm="linf", seed=3)
    assert (xa - x).abs().max() <= 0.1 + 1e-6
    assert acc(m, x, y) - acc(m, xa, y) >= 0.30
    assert acc(m, xa, y) <= acc(m, fgsm(m, x, y, 0.1), y) + 1e-6


def test_e2_universal_generalizes():
    m = make_model(seed=7)
    xtr, ytr = fixed_batch(64, seed=11); xte, yte = fixed_batch(32, seed=12)
    loader = [(xtr[i:i+16], ytr[i:i+16]) for i in range(0, 64, 16)]
    d = universal_perturbation(m, loader, eps=0.1, epochs=5, seed=0)
    assert d.shape == (22, 1000) and d.abs().max() <= 0.1 + 1e-6
    assert acc(m, xte, yte) - acc(m, xte + d, yte) >= 0.15
