from __future__ import annotations
from score import *
import torch
from torch import nn

EVENTS = 128
EMBED = 128
SCALE, MARGIN = 30.0, 0.35
LR = 0.001
BATCH = 512
EPOCHS = 25
MIN_STEPS = 5
HZ = 60
MAX_STEPS = 96


class Fcn(nn.Module):
    """Official SapiMouse FCN (util/fcn.py), re-written in PyTorch."""

    def __init__(self, classes: int, filters: int = 128) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(2, filters, 8, padding="same"),
            nn.BatchNorm1d(filters),
            nn.ReLU(),
            nn.Conv1d(filters, 2 * filters, 5, padding="same"),
            nn.BatchNorm1d(2 * filters),
            nn.ReLU(),
            nn.Conv1d(2 * filters, filters, 3, padding="same"),
            nn.BatchNorm1d(filters),
            nn.ReLU(),
        )
        self.head = nn.Linear(filters, classes)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x).mean(dim=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def event_blocks(parts: list[np.ndarray]) -> np.ndarray:
    """Concatenate |dx|,|dy| streams and cut into z-scored blocks of EVENTS (shape n, 2, EVENTS)."""
    if not parts:
        return np.empty((0, 2, EVENTS), dtype=np.float32)
    stream = np.concatenate(parts)
    n = len(stream) // EVENTS
    if n == 0:
        return np.empty((0, 2, EVENTS), dtype=np.float32)
    blocks = (
        stream[: n * EVENTS].reshape(n, EVENTS, 2).transpose(0, 2, 1).astype(np.float32)
    )
    flat = blocks.reshape(n, -1)
    sd = flat.std(axis=1, keepdims=True)
    sd[sd == 0] = 1e-4
    return ((flat - flat.mean(axis=1, keepdims=True)) / sd).reshape(n, 2, EVENTS)


class Encoder(nn.Module):
    def __init__(
        self, channels: int = 6, hidden: int = 128, embed: int = EMBED
    ) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(channels, 64, 5, padding=2),
            nn.GELU(),
            nn.BatchNorm1d(64),
            nn.Conv1d(64, hidden, 5, padding=2),
            nn.GELU(),
            nn.BatchNorm1d(hidden),
        )
        self.gru = nn.GRU(hidden, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(
            nn.Linear(4 * hidden + 1, 256), nn.GELU(), nn.Linear(256, embed)
        )

    def forward(self, x: torch.Tensor, length: torch.Tensor) -> torch.Tensor:
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        h, _ = self.gru(h)
        mask = (
            torch.arange(h.shape[1], device=h.device)[None, :] < length[:, None]
        ).unsqueeze(-1)
        mean = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
        peak = h.masked_fill(~mask, -1e4).max(1).values
        duration = torch.log(length.float().clamp(min=1)).unsqueeze(1) / 5
        return nn.functional.normalize(
            self.head(torch.cat([mean, peak, duration], 1)), dim=1
        )


class CosFace(nn.Module):
    def __init__(self, classes: int, embed: int = EMBED) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(classes, embed) * 0.01)

    def forward(self, z: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        logits = z @ nn.functional.normalize(self.weight, dim=1).T
        logits = logits - MARGIN * nn.functional.one_hot(label, logits.shape[1])
        return nn.functional.cross_entropy(SCALE * logits, label)


def train(
    x: np.ndarray, length: np.ndarray, labels: np.ndarray, device: str, seed: int
) -> Encoder:
    torch.manual_seed(seed)
    classes, y = np.unique(labels, return_inverse=True)
    model, loss_fn = Encoder().to(device), CosFace(len(classes)).to(device)
    params = [*model.parameters(), *loss_fn.parameters()]
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=1e-4)
    steps = EPOCHS * int(np.ceil(len(y) / BATCH))
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LR, total_steps=steps
    )
    xt, lt, yt = torch.from_numpy(x), torch.from_numpy(length), torch.from_numpy(y)
    rng = np.random.default_rng(seed)
    for epoch in range(EPOCHS):
        model.train()
        order = rng.permutation(len(y))
        total = 0.0
        for start in range(0, len(order), BATCH):
            index = torch.from_numpy(order[start : start + BATCH])
            z = model(xt[index].to(device), lt[index].to(device))
            loss = loss_fn(z, yt[index].to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.item() * len(index)
        if epoch % 5 == 4 or epoch == EPOCHS - 1:
            print(f"  epoch {epoch + 1}: loss {total / len(y):.3f}", flush=True)
    return model


def encode(t: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray | None:
    t, x, y = resample(t, x, y, HZ)
    if len(t) < MIN_STEPS:
        return None
    dx, dy = x[-1] - x[0], y[-1] - y[0]
    distance = float(np.hypot(dx, dy))
    if distance <= 0:
        return None
    c, s = dx / distance, dy / distance
    rel = np.stack([x - x[0], y - y[0]], axis=1) / distance
    along, lateral = rel @ np.array([c, s]), rel @ np.array([-s, c])
    v_along = np.diff(along, prepend=along[0]) * HZ
    v_lateral = np.diff(lateral, prepend=lateral[0]) * HZ
    steps = np.stack(
        [
            v_along,
            v_lateral,
            along,
            lateral,
            np.full_like(along, s),
            np.full_like(along, c),
        ],
        axis=1,
    )
    return steps[:MAX_STEPS]


device = os.environ.get("DEVICE", "cpu")
torch.set_num_threads(3)


def fit(d, groups, seed, path):
    torch.manual_seed(seed)
    users, _ = split(seed)
    model = Fcn(len(users)).to(device)
    if path.exists():
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        return model.eval()
    xs = []
    ys = []
    start = time.time()
    for label, u in enumerate(users):
        for t in sorted(range(4), key=tasks.__getitem__):
            for b in range(2):
                ix = groups.get((u, t, b), [])
                bl = event_blocks([d[i] for i in ix])
                xs.append(bl)
                ys.append(np.full(len(bl), label))
    X, y = np.concatenate(xs), np.concatenate(ys)
    order = np.random.default_rng(seed).permutation(len(y))
    s = int(0.8 * len(y))
    tr, va = order[:s], order[s:]
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, factor=0.5, patience=5, min_lr=0.0001
    )
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y).long()
    best = np.inf
    best_state = None
    print("Training", path.name, len(y), device, time.ctime(), flush=True)
    for ep in range(30):
        model.train()
        for i in range(0, len(tr), 64):
            idx = torch.from_numpy(tr[i : i + 64])
            loss = nn.functional.cross_entropy(
                model(Xt[idx].to(device)), yt[idx].to(device)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = np.mean(
                [
                    nn.functional.cross_entropy(
                        model(Xt[torch.from_numpy(va[i : i + 1024])].to(device)),
                        yt[torch.from_numpy(va[i : i + 1024])].to(device),
                    ).item()
                    for i in range(0, len(va), 1024)
                ]
            )
        sched.step(vl)
        if vl < best:
            best = vl
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(
            path.name, ep + 1, round(vl, 5), round(time.time() - start, 1), flush=True
        )
    model.load_state_dict(best_state)
    torch.save(model.cpu().state_dict(), path.with_suffix(".partial"))
    path.with_suffix(".partial").replace(path)
    return model.to(device).eval()


def norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


@torch.no_grad()
def embedsets(model, lists, d):
    parts = [event_blocks([d[i] for i in ix]) for ix in lists]
    X = np.concatenate(parts)
    z = norm(
        np.concatenate(
            [
                model.features(torch.from_numpy(X[i : i + 512]).to(device))
                .cpu()
                .numpy()
                for i in range(0, len(X), 512)
            ]
        )
    )
    return np.split(z, np.cumsum([len(b) for b in parts])[:-1])


def evaluate_fcn(model, d, groups, order, seed, c):
    # Equal per-block weighting across enrollment sessions; no block crosses a gallery session boundary.
    _, ev = split(seed)
    gkeys = [k for k in groups if k[0] in ev]
    z = dict(zip(gkeys, embedsets(model, [groups[k] for k in gkeys], d)))
    rows = []
    for proto, task, gal, keys, draws in design(groups, order, seed):
        gs = []
        for u in gal:
            a = [
                z[u, t, b]
                for t in sorted(range(4), key=tasks.__getitem__)
                for b in (0, 1)
                if (u, t, b) in z
                and ((t == task and b == 0) if proto == "within" else t != task)
            ]
            v = np.concatenate(a)
            gs.append(norm(v.mean(0)) if len(v) else np.zeros(128))
        G = np.stack(gs)
        for r, draw in enumerate(draws):
            probes = embedsets(model, draw, d)
            scores = [
                G @ norm(p.mean(0)) if len(p) else np.zeros(len(G)) for p in probes
            ]
            rows.append(
                collect(
                    scores,
                    list(gal),
                    keys,
                    r,
                    proto,
                    task,
                    [len(p) == 0 for p in probes],
                    seed,
                    c,
                )
            )
    save_result("fcn", c, seed, rows)


def encoder_data(moves, c):
    x = np.zeros((len(moves), 96, 6), np.float32)
    l = np.zeros(len(x), np.int64)
    for i, m in enumerate(moves):
        steps = encode(*transform(m, c))
        if steps is not None:
            x[i, : len(steps)] = np.clip(steps, -60, 60)
            l[i] = len(steps)
    return x, l


def neural_eval(x, l, meta, order, c, seed):
    train_users, test = split(seed)
    use = (l > 0) & np.isin(meta[:, 0], train_users)
    path = private / f"neural-{c}-{seed}.pt"
    if path.exists():
        model = Encoder().to(device)
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    else:
        with zipfile.ZipFile(archive) as z:
            uids = sorted(
                set(
                    m[1]
                    for fn in z.namelist()
                    if (
                        m := re.search(
                            r"UserId=(\d+)_ExperimentId=\d+_DeviceType=DESKTOP_", fn
                        )
                    )
                )
            )
        assert len(uids) == 414
        numeric = np.array(list(map(int, uids)))[meta[:, 0]]
        use = np.flatnonzero(use)[np.argsort(numeric[use], kind="stable")]
        print("Neural", c, seed, len(use), time.ctime(), flush=True)
        model = train(x[use], l[use], meta[use, 0], device, seed)
        torch.save(model.cpu().state_dict(), path.with_suffix(".partial"))
        path.with_suffix(".partial").replace(path)
        model.to(device)
    model.eval()
    z = np.zeros((len(l), 128), np.float32)
    ix = np.flatnonzero((l > 0) & np.isin(meta[:, 0], test))
    with torch.no_grad():
        for j in range(0, len(ix), 256):
            k = ix[j : j + 256]
            z[k] = (
                model(
                    torch.from_numpy(x[k]).to(device), torch.from_numpy(l[k]).to(device)
                )
                .cpu()
                .numpy()
            )
    rows = []
    for proto, task, gal, keys, draws in design(
        parts(meta, l > 0), order, seed, merged=False, continuous=True
    ):
        G = norm(np.stack([z[np.concatenate(v)].mean(0) for v in gal.values()]))
        for r, draw in enumerate(draws):
            scores = [G @ norm(z[v].mean(0)) for v in draw]
            rows.append(
                collect(
                    scores,
                    list(gal),
                    keys,
                    r,
                    proto,
                    task,
                    np.zeros(len(keys)),
                    seed,
                    c,
                )
            )
    save_result("neural", c, seed, rows)


if __name__ == "__main__":
    meta, order, moves, _ = load(private / "source.pkl")
    groups = parts(meta)
    print(torch.__version__, device, time.ctime())
    family = sys.argv[1]
    for c in sys.argv[2:] or (
        conditions
        if family == "fcn"
        else [
            "raw",
            "down4",
            "k2",
            "down1",
            "uniform",
            "original",
            "count",
            "long_gaps",
        ]
    ):
        seeds = [
            s
            for s in range(1, int(os.environ.get("LAST_SEED", 5)) + 1)
            if not (private / f"{family}-{c}-{s}.pkl").exists()
        ]
        if not seeds:
            continue
        if family == "fcn":
            d, _ = fcn_data(c, moves)
            for seed in seeds:
                model = fit(d, groups, seed, private / f"fcn-{c}-{seed}.pt")
                evaluate_fcn(model, d, groups, order, seed, c)
            del d
        else:
            x, l = encoder_data(moves, c)
            for seed in seeds:
                neural_eval(x, l, meta, order, c, seed)
            del x, l
