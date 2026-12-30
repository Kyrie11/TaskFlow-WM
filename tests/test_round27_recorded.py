"""Use exported reference packets only for test fixtures, never for model selection."""

import sys, json, gzip
import torch
from tf27.replay import parsed, sample
from taskflow.episodes15 import annotate
from tf27.model import Flow, auxiliary
from tf27.train import check, evaluate, batch
from taskflow.model import train_loss


def recorded(path):
    torch.manual_seed(1727)
    torch.set_num_threads(2)
    from tf27.routes import generate

    cases = []
    routes = []
    for j, line in enumerate(gzip.open(path)):
        if j in (0, 36, 64, 71, 75):
            row = json.loads(line)
            s = parsed(row["scenario"])
            cases.append(sample(s, 32, 512, 64))
            routes.append(torch.from_numpy(generate(s, cases[-1]["ids"][0].numpy())[0]))
    assert len(cases) == 5
    raw = {
        k: (sum([c[k] for c in cases], []) if k == "sid" else torch.cat([c[k] for c in cases]))
        for k in cases[0]
    }
    truth = annotate(raw)
    raw.update(q_anchor=truth["anchor"], q_series=truth["series"])
    for arm in ("hybrid", "discover", "context", "routes"):
        if arm == "routes":
            raw["q_route27"] = torch.stack(routes)
        net = Flow(arm, 96)
        b, q = batch(net, raw)
        check(net, b, True)
        net.train()
        opt = torch.optim.AdamW(net.parameters(), lr=0.002)
        loss, _ = train_loss(net, b, 10, 20, "measurement")
        aux = auxiliary(net.head27, q, b)
        (loss + aux).backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 5, error_if_nonfinite=True)
        if arm != "context":
            for mod in (net.head27.end, net.head27.choose, net.head27.adapt):
                assert mod[2].weight.grad.norm() > 0
        opt.step()
        check(net, b, False)
        df = evaluate(net, [raw], "normal", True)
        print(
            arm,
            "finite",
            float(norm),
            "scenes",
            len(df[df.group == "all"]),
            "actors",
            df[df.group == "all"].actors.sum(),
        )


if __name__ == "__main__":
    recorded(sys.argv[1])
