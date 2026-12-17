from base import *


def collect(scores, users, keys, r, proto, task, empty, seed, conditions):
    scores = np.asarray(scores)
    assert np.isfinite(scores).all()
    ids = np.asarray([u for u, j in keys])
    ix = np.searchsorted(users, ids)
    assert np.array_equal(np.asarray(users)[ix], ids)
    peak = scores.max(axis=1)
    own = scores[np.arange(len(keys)), ix]
    count = (scores == peak[:, None]).sum(1)
    hit = own == peak
    near = peak[:, None] - scores <= 1e-6
    m = near.sum(1)
    h = peak - own <= 1e-6
    assert np.all(count[np.asarray(empty, bool)] == len(users))
    return np.column_stack(
        [
            np.full(len(keys), seed),
            np.full(len(keys), int(proto == "cross")),
            np.full(len(keys), task),
            np.full(len(keys), r),
            ids,
            np.full(len(keys), len(users)),
            empty,
            count,
            hit,
            m,
            h,
        ]
    )


def save_result(model, c, seed, rows):
    a = np.concatenate(rows).astype("int32")
    assert len(set(map(tuple, a[:, :4]))) == 24
    store(private / f"{model}-{c}-{seed}.pkl", a)
    for pr in [0, 1]:
        q = a[a[:, 1] == pr]
        print(
            model,
            c,
            seed,
            pr,
            len(q),
            np.sum(q[:, 7] > 1),
            np.sum(q[:, 6]),
            round(100 * np.mean(q[:, 8] / q[:, 7]), 3),
            flush=True,
        )
