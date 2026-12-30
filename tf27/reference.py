"""Reference-only review. No algorithm ranks, sampling strata or candidate files."""

import gzip, json, sys, math
import numpy as np


def trace(t):
    return np.array(
        [
            [v.get(k, 0) for k in ("center_x", "center_y", "center_z", "heading", "length", "width")]
            for v in t["states"][10:]
        ]
    )


def cross(v, w):
    return v[..., 0] * w[..., 1] - v[..., 1] * w[..., 0]


def review(row):
    s = row["scenario"]
    assert s["scenario_id"] == row["scenario_id"] and s["current_time_index"] == 10
    e = trace(s["tracks"][s["sdc_track_index"]])
    a = trace(next(t for t in s["tracks"] if t["id"] == row["track"]))
    time = np.array(s["timestamps_seconds"][10:])
    time -= time[0]
    p = e[:-1, None, :3]
    q = a[None, :-1, :3]
    u = np.diff(e[:, :3], axis=0)[:, None]
    v = np.diff(a[:, :3], axis=0)[None]
    den = cross(u, v)
    den = np.where(abs(den) > 1e-9, den, np.nan)
    l = cross(q - p, v) / den
    r = cross(q - p, u) / den
    hits = []
    for i, j in zip(*np.where((l >= 0) & (l <= 1) & (r >= 0) & (r <= 1))):

        def at(t, i, f):
            h = t[min(i + 3, 80), :2] - t[max(i - 2, 0), :2]
            return (1 - f) * time[i] + f * time[i + 1], np.arctan2(h[1], h[0]), np.linalg.norm(h)

        te, he, de = at(e, i, l[i, j])
        ta, ha, da = at(a, j, r[i, j])
        P = p[i, 0] + u[i, 0] * l[i, j]
        Q = q[0, j] + v[0, j] * r[i, j]
        angle = math.degrees(math.asin(abs(math.sin(he - ha))))

        def occupied(t):
            c = np.cos(t[:, 3])
            b = np.sin(t[:, 3])
            x, y = (t[:, :2] - P[:2]).T
            return (abs(c * x + b * y) <= t[:, 4] / 2) & (abs(-b * x + c * y) <= t[:, 5] / 2)

        oe, oa = occupied(e), occupied(a)

        def arc(t, i, f):
            return np.linalg.norm(np.diff(t[: i + 1, :2], axis=0), axis=1).sum() + f * np.linalg.norm(
                t[i + 1, :2] - t[i, :2]
            )

        hits.append(
            dict(
                x=P[0],
                y=P[1],
                angle=angle,
                dz=abs(P[2] - Q[2]),
                te=te,
                ta=ta,
                lag=abs(te - ta),
                arc=max(arc(e, i, l[i, j]), arc(a, j, r[i, j])),
                same_frames=int((oe & oa).sum()),
                span=min(de, da),
                he=he,
                ha=ha,
            )
        )
    z = dict(
        key=row["key"],
        scenario_id=row["scenario_id"],
        track=row["track"],
        n=len(hits),
        status="unresolved",
    )
    lanes = []
    for m in s["map_features"]:
        if "lane" in m:
            ln = m["lane"]
            if ln.get("type") == "TYPE_BIKE_LANE":
                continue
            xy = np.array([[pt.get("x", 0.0), pt.get("y", 0.0)] for pt in ln["polyline"]])
            if len(xy) > 1:
                lanes.append((int(m["id"]), xy))
    if hits:
        h = max(hits, key=lambda w: (w["dz"] < 2, w["angle"] >= 20, -w["lag"]))
        z.update(h)
        if h["dz"] < 2 and h["angle"] >= 20 and h["span"] > 0.4:
            z["status"] = "transverse"
        for label in ("he", "ha"):
            choices = []
            for k, xy in lanes:
                d = np.linalg.norm(xy - [h["x"], h["y"]], axis=-1)
                i = d.argmin()
                dx, dy = xy[min(len(xy) - 1, i + 4)] - xy[max(i - 4, 0)]
                err = abs(math.remainder(math.atan2(dy, dx) - h[label], 2 * math.pi))
                if d[i] <= 3 and err < 0.55:
                    choices.append((d[i] + 2 * err, k))
            z[label + "_lanes"] = [k for _, k in sorted(choices)]
    return z, (e, a, lanes)


def main(path, out):
    rows = []
    pictures = []
    for line in gzip.open(path):
        z, p = review(json.loads(line))
        rows.append(z)
        pictures.append(p)
    assert len(set(r["key"] for r in rows)) == len(rows)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, allow_nan=False) + "\n")
    if len(sys.argv) > 3:
        import matplotlib.pyplot as plt

        ids = [i for i, r in enumerate(rows) if r["n"]]
        for k in range(0, len(ids), 25):
            fig, axs = plt.subplots(5, 5, figsize=(13, 13))
            for ax, i in zip(axs.flat, ids[k : k + 25]):
                r = rows[i]
                e, a, lanes = pictures[i]
                pt = np.array([r["x"], r["y"]])
                for _, xy in lanes:
                    if np.min(np.linalg.norm(xy - pt, axis=1)) < 22:
                        ax.plot(*(xy - pt).T, c=".8", lw=0.7)
                for t, c in [(e, "#006bb0"), (a, "#bb4900")]:
                    ax.plot(*(t[:, :2] - pt).T, c=c)
                    ax.scatter(*(t[::10, :2] - pt).T, c=c, s=10)
                ax.set(
                    xlim=(-18, 18),
                    ylim=(-18, 18),
                    xticks=[],
                    yticks=[],
                    aspect=1,
                    title=f"{i}   {r['angle']:.0f}°   {r['lag']:.1f}s",
                )
            fig.tight_layout()
            fig.savefig(sys.argv[3] + str(k) + ".png")
            plt.close(fig)


if __name__ == "__main__":
    main(*sys.argv[1:3])
