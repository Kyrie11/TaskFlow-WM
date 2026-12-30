import numpy as np
from tf28.coverage import audit

t = np.linspace(-10, 10, 21)
x = np.stack([t, t * 0, t * 0], 1)
y = np.stack([t * 0, t, t * 0 + np.pi / 2], 1)
size = np.array([[4, 2], [4, 2]])
r = np.array([[0.0, 0.0, 10, 10, 1], [0.0, 0.0, 10, 10, 1], [-10, 0, 0, 0, 1]])
a = audit(x, y, size, r, 20)
assert (
    a["near_hit"] == a["near_joint"] == a["both_pair"] == a["initial"] == a["tie"] == 1
    and a["both_slots"] == 2
)
q = audit(x, y, size, r[:0], 20)
assert q["near_clear"] == 1 and q["near_hit"] == q["proposed"] == 0
print("Coverage test passed")
