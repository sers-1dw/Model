"""Quick self-checks of the EEGNeX model on synthetic data (no dataset needed).

    python smoke_test.py
"""

import torch

from eegnex import EEGNeX, build_model

torch.manual_seed(0)


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)
    print(f"  ok  {msg}")


def main() -> None:
    for variant in ("original", "braindecode"):
        for n_times, fs in ((1000, 250), (512, 128)):
            print(f"[{variant}, 22 x {n_times} @ {fs} Hz]")
            m = EEGNeX(22, n_times, 4, variant=variant)
            x = 10 * torch.randn(8, 22, n_times)  # ~10 uV
            m.standardizer.fit(x)
            check(m(x).shape == (8, 4), f"logits shape (8, 4); {m.n_parameters():,} params, "
                                        f"{m.n_features} features")

            # Pure, deterministic forward in eval mode (no weight mutation).
            m.eval()
            before = {k: v.clone() for k, v in m.state_dict().items()}
            out1, out2 = m(x), m(x)
            check(torch.equal(out1, out2), "eval forward is deterministic")
            check(all(torch.equal(before[k], v) for k, v in m.state_dict().items()),
                  "eval forward leaves state_dict unchanged")

            # Gradient flows to the input through the standardizer.
            xr = x.clone().requires_grad_(True)
            m(xr).sum().backward()
            check(xr.grad is not None and xr.grad.abs().sum() > 0, "non-zero input gradient")

            # Max-norm constraints hold after an update.
            with torch.no_grad():
                for p in m.parameters():
                    p.mul_(5)
            m.apply_max_norm()
            sp = m.block_3[0].weight.flatten(1).norm(dim=1).max().item()
            fc = m.classifier.weight.norm(dim=1).max().item()
            check(sp <= 1.0 + 1e-5 and fc <= 0.25 + 1e-5,
                  f"max-norm holds (spatial {sp:.3f} <= 1, classifier {fc:.3f} <= 0.25)")

            # Checkpoint round trip keeps the standardizer statistics.
            m2 = build_model(m.config)
            m2.load_state_dict(m.state_dict())
            m2.eval()
            check(torch.allclose(m(x), m2(x)), "rebuild from config + state_dict reproduces logits")

    print("\nAll smoke tests passed.")


if __name__ == "__main__":
    main()
