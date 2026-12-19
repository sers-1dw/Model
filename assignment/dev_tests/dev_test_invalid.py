import pytest
from solution.attacks import pgd
from fixtures import make_model, fixed_batch

def test_t5_bad_params():
    m = make_model(train=False); x, y = fixed_batch(2)
    with pytest.raises(ValueError): pgd(m, x, y, eps=-0.1)
    with pytest.raises(ValueError): pgd(m, x, y, eps=0.05, norm="l1")

def test_t6_nan_input():
    m = make_model(train=False); x, y = fixed_batch(2)
    x[0, 0, 0] = float("nan")
    with pytest.raises(ValueError): pgd(m, x, y, eps=0.05)
