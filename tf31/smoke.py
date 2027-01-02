"""Compatibility launcher. Never modify the hashed inference/training modules."""

from tf29.select import monitor_loader as original
from tf30 import train


def monitor(loader, smoke):
    # Use the same holdout as the parent, but forward one scene in smoke mode.
    full, keys = original(loader, False)
    if smoke:
        tiny, tiny_keys = original(loader, True)
        if not tiny_keys or not tiny_keys.issubset(keys):
            raise RuntimeError("smoke selection not contained in validation holdout")
        return tiny, keys
    return full, keys


if __name__ == "__main__":
    train.monitor_loader = monitor
    train.main()
