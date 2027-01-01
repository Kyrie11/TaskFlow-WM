import pandas as pd
from tf30.plans import paired


def run():
    d = pd.DataFrame(
        [
            ["a", "1", 1, 3.0, 0.0, 2.0],
            ["a", "2", 1, 1.0, 1.0, 0.0],
            ["a", "3", 0, 99.0, -2.0, -1.0],
            ["b", "1", 1, 1.0, 0.0, 0.0],
        ],
        columns="scene action supported reference latent proposed".split(),
    )
    t = paired(d)
    assert len(t) == 1 and t.difference.iloc[0] == -2 and t.switched.iloc[0] == 1
    for invalid in [pd.concat([d, d]), d.drop(columns=["reference"]), d.assign(supported=0)]:
        try:
            paired(invalid)
        except ValueError:
            continue
        raise AssertionError("invalid comparison")
    print("PASS supported panel, independent cost lookup, exclusions, regret")


if __name__ == "__main__":
    run()
