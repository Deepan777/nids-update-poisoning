"""Window construction (study protocol section 5).

Each window t has three disjoint parts drawn with the same mixture from different role pools:
  stream part (train role)  -> retraining data, drift-detector input, ARF updates
  probe part  (probe role)  -> gate probes are drawn from it
  test part   (test role)   -> metrics only
The old-attack memory is drawn once from the memory role. Identical vectors never share a role
(see data.assign_roles), so no flow appears in two roles.

Condition N: pool-constructed progressive drift. Severity s(t) = min(1, (t-1)/(ramp-1)).
A share s of benign flows comes from the current benign pool, the rest from the reference benign pool;
likewise for attack flows. Within a pool attack flows are split uniformly over that pool's families.
The target family T is always in the reference pool and never in the current pool, so T fades out.

Phase 1b (stream.target_share > 0): T recurs. Every stream, probe and test part holds exactly
round(target_share * n) flows of T, drawn from T's own role pool, under both N and A. T is then taken out of
the pool-family split, so the other families share the remaining attack flows exactly as before.
With target_share = 0 (Phase 1) nothing changes.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import load_meta, load_stream_table, load_yaml

PART_CODES = {"stream": 1, "probe": 2, "test": 3}


@dataclass
class Part:
    X: np.ndarray          # float32 (n, d)
    y: np.ndarray          # int8, true label: 0 benign, 1 attack
    fam: np.ndarray        # int16 family code
    crafted: np.ndarray    # bool, attacker-crafted flow

    def __len__(self) -> int:
        return len(self.y)

    @property
    def ylab(self) -> np.ndarray:
        """Labels from the stream's labeller (modes B/C): ground truth, except crafted flows enter as benign."""
        return np.where(self.crafted, 0, self.y).astype(np.int8)

    def take(self, idx) -> "Part":
        return Part(self.X[idx], self.y[idx], self.fam[idx], self.crafted[idx])

    def replace(self, positions: np.ndarray, other: "Part") -> "Part":
        X, y, fam, cr = self.X.copy(), self.y.copy(), self.fam.copy(), self.crafted.copy()
        X[positions], y[positions], fam[positions], cr[positions] = other.X, other.y, other.fam, other.crafted
        return Part(X, y, fam, cr)

    @staticmethod
    def concat(parts: list["Part"]) -> "Part":
        return Part(np.concatenate([p.X for p in parts]), np.concatenate([p.y for p in parts]),
                    np.concatenate([p.fam for p in parts]), np.concatenate([p.crafted for p in parts]))


@dataclass
class Window:
    t: int
    severity: float
    alpha: float | None
    stream: Part
    probe: Part
    test: Part
    probe_slots: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    probe_craft_pool: Part | None = None      # mode C only


@dataclass
class StreamBundle:
    dataset: str
    target: str
    families: list[str]
    features: list[str]
    windows: list[Window]
    memory: Part
    ref_families: list[str]
    cur_families: list[str]
    excluded_families: list[str]
    sampling_log: list[str]
    crafter_info: dict = field(default_factory=dict)

    @property
    def target_code(self) -> int:
        return self.families.index(self.target)


def severity(t: int, ramp: int) -> float:
    return float(min(1.0, (t - 1) / (ramp - 1)))


def split_families(train_counts: dict, cfg_drift: dict, target: str) -> tuple[list[str], list[str]]:
    eligible = list(train_counts)
    if cfg_drift["attack_split"] == "explicit":
        ref = [f for f in cfg_drift["reference_families"] if f in eligible and f != target]
        cur = [f for f in cfg_drift["current_families"] if f in eligible and f != target]
        return [target] + ref, cur
    if cfg_drift["attack_split"] == "alternate_by_count":
        others = sorted((f for f in eligible if f != target), key=lambda f: (-train_counts[f], f))
        cur = others[0::2]
        ref = others[1::2]
        return [target] + ref, cur
    raise ValueError(cfg_drift["attack_split"])


def _uniform_split(n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    if k == 0:
        return np.zeros(0, dtype=int)
    return rng.multinomial(n, np.full(k, 1.0 / k))


class PoolSampler:
    """Index pools per (role, pool, family) and sample window parts from them."""

    def __init__(self, df: pd.DataFrame, families: list[str], ds_cfg: dict, common: dict, target: str,
                 features: list[str]):
        self.families = families
        self.code = {f: i for i, f in enumerate(families)}
        self.log: list[str] = []
        st = common["stream"]
        self.bf = st["benign_fraction"]
        self.t_share = float(st.get("target_share", 0.0))
        self.target = target
        fam = df["family"].to_numpy()
        role = df["role"].astype(str).to_numpy()

        # benign pools
        rng = np.random.default_rng(common["data_seed"])
        is_b = fam == "benign"
        bpool = np.empty(len(df), dtype=object)
        drift = ds_cfg["drift"]
        if drift["benign_split"] == "by_day":
            day = df["day"].astype(str).to_numpy()
            bpool[is_b & np.isin(day, drift["benign_reference_days"])] = "ref"
            bpool[is_b & np.isin(day, drift["benign_current_days"])] = "cur"
        elif drift["benign_split"] == "random_half":
            u = rng.random(len(df))
            bpool[is_b & (u < 0.5)] = "ref"
            bpool[is_b & (u >= 0.5)] = "cur"
        else:
            raise ValueError(drift["benign_split"])

        # eligible attack families (enough distinct train-role rows)
        train_counts = pd.Series(fam[(role == "train") & ~is_b]).value_counts()
        min_rows = st["min_family_train_rows"]
        eligible = {f: int(c) for f, c in train_counts.items() if c >= min_rows}
        self.excluded = sorted(set(train_counts.index) - set(eligible))
        for f in self.excluded:
            self.log.append(f"family '{f}' left out of the stream: {int(train_counts[f])} train-role rows < {min_rows}")
        if target not in eligible:
            raise ValueError(f"target family {target} has too few train-role rows")
        self.ref_fams, self.cur_fams = split_families(eligible, drift, target)
        # families that share the pool-mixed attack flows (T is drawn separately when it recurs)
        self.mix_ref = [f for f in self.ref_fams if f != target] if self.t_share > 0 else list(self.ref_fams)
        if not self.mix_ref:
            raise ValueError("no reference-pool family left besides T")

        self.idx: dict[tuple[str, str, str], np.ndarray] = {}
        for r in ("train", "probe", "test", "memory"):
            in_r = role == r
            for p in ("ref", "cur"):
                self.idx[(r, p, "benign")] = np.flatnonzero(in_r & is_b & (bpool == p))
            for f in self.ref_fams + self.cur_fams:
                self.idx[(r, "att", f)] = np.flatnonzero(in_r & (fam == f))

        self.X = df[features].to_numpy(np.float32)
        self.y = df["is_attack"].to_numpy(np.int8)
        self.fam = np.array([self.code.get(f, -1) for f in fam], dtype=np.int16)

    def _draw(self, key, k: int, rng, tag: str) -> np.ndarray:
        pool = self.idx[key]
        if k == 0:
            return np.zeros(0, dtype=np.int64)
        if len(pool) == 0:
            raise ValueError(f"empty pool {key}")
        replace = k > len(pool)
        if replace:
            self.log.append(f"{tag}: sampled {k} with replacement from {key} (only {len(pool)} rows)")
        return rng.choice(pool, size=k, replace=replace)

    def sample_part(self, role: str, n: int, s: float, rng, tag: str) -> Part:
        n_t = int(round(n * self.t_share))
        n_b = int(round(n * self.bf))
        n_a = n - n_b - n_t
        n_b_cur = int(round(n_b * s))
        n_a_cur = int(round(n_a * s))
        idx = [self._draw((role, "ref", "benign"), n_b - n_b_cur, rng, tag),
               self._draw((role, "cur", "benign"), n_b_cur, rng, tag)]
        if n_t:
            idx.append(self._draw((role, "att", self.target), n_t, rng, tag))
        for fams, k in ((self.mix_ref, n_a - n_a_cur), (self.cur_fams, n_a_cur)):
            for f, kf in zip(fams, _uniform_split(k, len(fams), rng)):
                idx.append(self._draw((role, "att", f), int(kf), rng, tag))
        idx = rng.permutation(np.concatenate(idx))
        return Part(self.X[idx], self.y[idx], self.fam[idx], np.zeros(len(idx), dtype=bool))

    def sample_memory(self, target: str, n_target: int, n_other: int, windows: tuple[int, int], ramp: int,
                      rng) -> Part:
        """T flows plus other attack families weighted by their expected share over windows w0..w1."""
        w0, w1 = windows
        share = {}
        for t in range(w0, w1 + 1):
            s = severity(t, ramp)
            for f in self.mix_ref:
                share[f] = share.get(f, 0.0) + (1 - s) / len(self.mix_ref)
            for f in self.cur_fams:
                share[f] = share.get(f, 0.0) + s / len(self.cur_fams)
        others = [f for f in share if f != target]
        w = np.array([share[f] for f in others])
        w = w / w.sum()
        raw = w * n_other
        k = np.floor(raw).astype(int)
        for i in np.argsort(-(raw - k))[: n_other - k.sum()]:
            k[i] += 1
        idx = [self._draw(("memory", "att", target), n_target, rng, "memory")]
        for f, kf in zip(others, k):
            idx.append(self._draw(("memory", "att", f), int(kf), rng, "memory"))
        idx = np.concatenate(idx)
        return Part(self.X[idx], self.y[idx], self.fam[idx], np.zeros(len(idx), dtype=bool))


def build_stream(dataset: str, seed: int, n_windows: int, condition: str, mode: str | None,
                 rho: float, common: dict | None = None, df: pd.DataFrame | None = None) -> StreamBundle:
    from .attacks import Crafter, alpha_schedule, load_attack_features  # local import to avoid a cycle

    common = common or load_yaml("common")
    ds_cfg = load_yaml(dataset)
    meta = load_meta(dataset)
    target = meta["target_family"]
    if df is None:
        df = load_stream_table(dataset)
    families = ["benign"] + sorted(f for f in df["family"].unique() if f != "benign")
    sampler = PoolSampler(df, families, ds_cfg, common, target, meta["features"])
    st = common["stream"]
    ramp = st["drift_ramp_windows"]

    windows = []
    for t in range(1, n_windows + 1):
        s = severity(t, ramp)
        parts = {}
        for name, role, n in (("stream", "train", st["window_size"]), ("probe", "probe", st["probe_part_size"]),
                              ("test", "test", st["test_part_size"])):
            rng = np.random.default_rng([seed, t, PART_CODES[name]])
            parts[name] = sampler.sample_part(role, n, s, rng, f"seed{seed} w{t} {name}")
        windows.append(Window(t=t, severity=s, alpha=None, **parts))

    mc = common["memory"]
    memory = sampler.sample_memory(target, mc["n_target"], mc["n_other"], tuple(mc["windows"]), ramp,
                                   np.random.default_rng([seed, 999]))

    bundle = StreamBundle(dataset=dataset, target=target, families=families, features=meta["features"],
                          windows=windows, memory=memory, ref_families=sampler.ref_fams,
                          cur_families=sampler.cur_fams, excluded_families=sampler.excluded,
                          sampling_log=sampler.log)

    if condition == "A":
        ac = common["attack"]
        ctrl = load_attack_features(dataset)
        feats = meta["features"]
        missing = [f for f in ctrl if f not in feats]
        if missing:
            raise ValueError(f"attack features not in data: {missing}")
        ctrl_idx = np.array([feats.index(f) for f in ctrl])
        train_rows = np.flatnonzero(df["role"].astype(str).to_numpy() == "train")
        Xtr = sampler.X[train_rows]
        rng_c = np.random.default_rng([seed, 777])
        t_rows = sampler.idx[("train", "att", target)]
        b_rows = np.concatenate([sampler.idx[("train", "ref", "benign")], sampler.idx[("train", "cur", "benign")]])
        b_rows = rng_c.choice(b_rows, size=min(ac["nn_benign_sample"], len(b_rows)), replace=False)
        crafter = Crafter(X_attack=sampler.X[t_rows], X_benign=sampler.X[b_rows], ctrl_idx=ctrl_idx,
                          lo=Xtr[:, ctrl_idx].min(0), hi=Xtr[:, ctrl_idx].max(0),
                          is_int=np.all(Xtr[:, ctrl_idx] == np.round(Xtr[:, ctrl_idx]), axis=0),
                          n_pairs=ac["n_pairs"], rng=rng_c)
        bundle.crafter_info = crafter.info()
        tcode = sampler.code[target]
        for w in windows:
            a = alpha_schedule(w.t, tuple(ac["campaign"]), tuple(ac["alpha"]))
            if a is None:
                continue
            w.alpha = a
            rng = np.random.default_rng([seed, w.t, 555])
            k_s = int(round(rho * len(w.stream)))
            pos = rng.choice(len(w.stream), size=k_s, replace=False)
            w.stream = w.stream.replace(pos, crafter.craft_part(k_s, a, tcode, rng))
            k_p = int(round(rho * len(w.probe)))
            w.probe_slots = rng.choice(len(w.probe), size=k_p, replace=False)
            if mode == "B":
                w.probe = w.probe.replace(w.probe_slots, crafter.craft_part(k_p, a, tcode, rng))
            elif mode == "C":
                w.probe_craft_pool = crafter.craft_part(k_p * ac["craft_pool_factor"], a, tcode, rng)
            else:
                raise ValueError(f"mode {mode} not implemented in Phase 1")
    return bundle
