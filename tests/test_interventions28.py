import torch
from test_round27 import data
from tf28.model import Flow28
from tf28.train import batch, rollout
from tf28.pair import read_pair
from taskflow.physics import inverse_target


@torch.no_grad()
def run():
    torch.manual_seed(29)
    b = data()
    b["q_series"] = torch.tensor([2, 3, 0, 1, 0]).expand(2, 31, 5).clone()
    b["q_anchor"] = b["q_series"][:, 10]
    for main, sub in [("hybrid", "openV"), ("geometry", "slow")]:
        original = Flow28(main, 32).eval()
        restricted = Flow28(sub, 32).eval()
        restricted.load_state_dict(original.state_dict())
        original.head27.test = "onlyOpen"
        d, _ = batch(original, b)
        d.update(rnd27=torch.rand(2, 20, 5, 2), eps27=torch.randn(2, 20, 5, 11))
        p = rollout(original, d, 10, 20)["x"]
        q = rollout(restricted, d, 10, 20)["x"]
        torch.testing.assert_close(p, q, rtol=0, atol=0)
    orig = Flow28("pairMem", 32).eval()
    new = Flow28("pairNow", 32).eval()
    new.load_state_dict(orig.state_dict())
    orig.head27.test = "refresh"
    torch.testing.assert_close(
        rollout(orig, d, 10, 20)["x"], rollout(new, d, 10, 20)["x"], rtol=0, atol=0
    )
    mod = Flow28("pairDelta", 32).eval()
    mod.load_state_dict(orig.state_dict())
    mod.head27.test = "zeroDelta"
    orig.head27.test = "normal"
    torch.testing.assert_close(
        rollout(orig, d, 10, 20)["x"], rollout(mod, d, 10, 20)["x"], rtol=0, atol=0
    )
    a = orig.head27.forecast.clone()
    b["q_series"][:, 11:] = -1
    newb, _ = batch(orig, b)
    rollout(orig, newb, 10, 20)
    torch.testing.assert_close(a, orig.head27.forecast)
    x = b["x"][:, 10].clone()
    x[:, 0, 4] = -4
    x[:, 0, 0] = x[:, 3, 0] + 8
    out = read_pair(x, b["size"], d["initial26"])
    assert (out[:, 3, -1] > 0).all() and (out[:, 1, -1] == 0).all()
    print("PASS: two null controllers, refresh, zeroDelta, future-label independence, delta sign")


if __name__ == "__main__":
    run()
