"""Connectome loader for full 166,700-neuron / 9M-synapse FlyWire brain with 6-cortex ACH remapping & binary cache."""
from __future__ import annotations

import csv
import gzip
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse

ROLE_NAMES = ("sensory", "inter", "motor")
CORTEX_NAMES = (
    "concept_reservoir",
    "working_memory",
    "episodic_identity",
    "mirror_empathy",
    "creativity_hub",
    "prosody_expression",
    "modulator",
)
NT_NAMES = ("ACH", "GABA", "GLUT", "DA", "SER", "OCT", "HIST", "OTHER")
_NT_TO_CODE = {name: i for i, name in enumerate(NT_NAMES)}
_ROLE_TO_CODE = {name: i for i, name in enumerate(ROLE_NAMES)}


def _classify_role(super_class: str, flow: str) -> int:
    text = f"{super_class} {flow}".lower()
    if any(tok in text for tok in ("sensory", "visual_projection", "ascending")):
        return 0  # sensory
    if any(tok in text for tok in ("motor", "efferent", "descending", "endocrine")):
        return 2  # motor
    return 1  # inter


def _classify_nt(nt_raw: str) -> tuple[int, float]:
    nt = nt_raw.strip().upper()
    code = _NT_TO_CODE.get(nt, _NT_TO_CODE["OTHER"])
    if nt == "GABA":
        return code, -1.0
    if nt == "GLUT":
        return code, -0.35
    return code, 1.0


def _classify_cortex(nt_code: int, super_class: str, soma_side: str, idx_hint: int) -> int:
    """Partition the ~94,947 ACH neurons into 6 human-like cognitive cortices; others are modulators (6)."""
    if nt_code != 0:  # non-ACH -> modulatory/inhibitory system
        return 6
    sc = super_class.strip().lower()
    side = soma_side.strip().lower()
    if sc == "ol_intrinsic":
        if side == "left" or (side not in ("left", "right") and idx_hint % 3 != 0):
            return 0  # concept_reservoir (~35k)
        return 1  # working_memory (~20k)
    if sc == "cb_intrinsic":
        return 2  # episodic_identity (~15k)
    if sc in ("visual_projection", "cb_sensory", "ol_sensory"):
        return 3  # mirror_empathy (~10k)
    if sc in ("ascending_neuron", "sensory_ascending", "visual_centrifugal"):
        return 4  # creativity_hub (~8k)
    return 5  # prosody_expression (~7k: vnc, descending, motor)


def _make_coords_vectorized(role_codes: np.ndarray, cortex_codes: np.ndarray, seed: int = 42) -> np.ndarray:
    """Vectorized 2D neural-face coordinates in [-1.0, 1.0]^2 clustered by cortex & role."""
    rng = np.random.default_rng(seed)
    n = len(role_codes)
    coords = np.zeros((n, 2), dtype=np.float32)

    # Default cortical lattice
    ang = rng.uniform(0.0, 2.0 * math.pi, size=n)
    rad = np.sqrt(rng.uniform(0.0, 1.0, size=n)) * 0.82
    coords[:, 0] = (rad * np.cos(ang)).astype(np.float32)
    coords[:, 1] = (rad * np.sin(ang) * 0.9 + 0.05).astype(np.float32)

    # Sensory twin eye/temple rings
    sens = np.flatnonzero(role_codes == 0)
    if len(sens):
        side = np.where((np.arange(len(sens)) % 2) == 0, -1.0, 1.0)
        sa = rng.uniform(0.0, 2.0 * math.pi, size=len(sens))
        sr = rng.uniform(0.08, 0.28, size=len(sens))
        coords[sens, 0] = (side * 0.42 + sr * np.cos(sa)).astype(np.float32)
        coords[sens, 1] = (0.22 + sr * np.sin(sa)).astype(np.float32)

    # Motor / prosody lower jaw arc
    mot = np.flatnonzero((role_codes == 2) | (cortex_codes == 5))
    if len(mot):
        t = rng.uniform(-0.72, 0.72, size=len(mot))
        coords[mot, 0] = t.astype(np.float32)
        coords[mot, 1] = (-0.44 + 0.18 * (t * t) + rng.normal(0.0, 0.05, size=len(mot))).astype(np.float32)

    # Creativity crown arc
    cre = np.flatnonzero(cortex_codes == 4)
    if len(cre):
        t = rng.uniform(-0.62, 0.62, size=len(cre))
        coords[cre, 0] = t.astype(np.float32)
        coords[cre, 1] = (0.64 - 0.15 * (t * t) + rng.normal(0.0, 0.05, size=len(cre))).astype(np.float32)

    np.clip(coords, -1.0, 1.0, out=coords)
    return coords


def _save_cache(cache_path: Path, mat: sparse.csr_matrix, role_codes: np.ndarray,
                cortex_codes: np.ndarray, nt_codes: np.ndarray, coords: np.ndarray) -> None:
    np.savez(
        cache_path,
        data=mat.data,
        indices=mat.indices,
        indptr=mat.indptr,
        shape=np.array(mat.shape, dtype=np.int64),
        role_codes=role_codes,
        cortex_codes=cortex_codes,
        nt_codes=nt_codes,
        coords=coords,
    )


def _load_cache(cache_path: Path) -> dict[str, Any]:
    z = np.load(cache_path, allow_pickle=False)
    mat = sparse.csr_matrix(
        (z["data"], z["indices"], z["indptr"]),
        shape=tuple(int(x) for x in z["shape"]),
        dtype=np.float32,
    )
    role_codes = z["role_codes"].astype(np.uint8)
    cortex_codes = z["cortex_codes"].astype(np.uint8)
    nt_codes = z["nt_codes"].astype(np.uint8)
    coords = z["coords"].astype(np.float32)
    roles = [ROLE_NAMES[int(c)] for c in role_codes]
    return {
        "weights": mat,
        "roles": roles,
        "role_codes": role_codes,
        "cortex_codes": cortex_codes,
        "nt_codes": nt_codes,
        "coords": coords,
        "source": "flywire",
    }


def _load_flywire_full(data_dir: Path) -> dict[str, Any]:
    """Load ALL 166,700 neurons & 9M+ connections with 1-time binary cache (`flywire_full.npz`)."""
    cache_path = data_dir / "flywire_full.npz"
    if cache_path.is_file():
        return _load_cache(cache_path)

    neurons_path = data_dir / "neurons.csv.gz"
    conns_path = data_dir / "connections_princeton.csv.gz"

    id_to_idx: dict[str, int] = {}
    role_list: list[int] = []
    cortex_list: list[int] = []
    nt_list: list[int] = []
    sign_list: list[float] = []

    with gzip.open(neurons_path, "rt", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        header = next(reader)
        col = {name.strip(): i for i, name in enumerate(header)}
        i_id = col["Root ID"]
        i_super = col["Super Class"]
        i_flow = col["Flow"]
        i_nt = col["Predicted NT type"]
        i_side = col.get("Soma side", -1)

        for row in reader:
            if len(row) <= max(i_id, i_super, i_flow, i_nt):
                continue
            rid = row[i_id].strip()
            if not rid or rid in id_to_idx:
                continue
            idx = len(role_list)
            id_to_idx[rid] = idx
            sc = row[i_super]
            side = row[i_side] if (i_side >= 0 and len(row) > i_side) else ""
            rc = _classify_role(sc, row[i_flow])
            ntc, sign = _classify_nt(row[i_nt])
            cc = _classify_cortex(ntc, sc, side, idx)
            role_list.append(rc)
            cortex_list.append(cc)
            nt_list.append(ntc)
            sign_list.append(sign)

    n = len(role_list)
    role_codes = np.array(role_list, dtype=np.uint8)
    cortex_codes = np.array(cortex_list, dtype=np.uint8)
    nt_codes = np.array(nt_list, dtype=np.uint8)
    signs = np.array(sign_list, dtype=np.float32)

    # Fast line-split streaming over 9M rows
    pre_arr = []
    post_arr = []
    val_arr = []
    chunk_pre: list[int] = []
    chunk_post: list[int] = []
    chunk_val: list[float] = []
    log1p = math.log1p

    with gzip.open(conns_path, "rt", encoding="utf-8", errors="replace") as f:
        header_line = f.readline().strip().split(",")
        col = {name.strip(): i for i, name in enumerate(header_line)}
        i_pre = col["pre_root_id"]
        i_post = col["post_root_id"]
        i_syn = col["syn_count"]
        min_len = max(i_pre, i_post, i_syn) + 1

        for line in f:
            parts = line.split(",")
            if len(parts) < min_len:
                continue
            pre_idx = id_to_idx.get(parts[i_pre])
            if pre_idx is None:
                continue
            post_idx = id_to_idx.get(parts[i_post])
            if post_idx is None:
                continue
            try:
                syn = float(parts[i_syn])
            except ValueError:
                continue
            chunk_pre.append(pre_idx)
            chunk_post.append(post_idx)
            chunk_val.append(float(signs[pre_idx]) * log1p(syn if syn > 0.0 else 0.0) * 0.14)
            if len(chunk_pre) >= 1_000_000:
                pre_arr.append(np.array(chunk_pre, dtype=np.int32))
                post_arr.append(np.array(chunk_post, dtype=np.int32))
                val_arr.append(np.array(chunk_val, dtype=np.float32))
                chunk_pre.clear()
                chunk_post.clear()
                chunk_val.clear()

    if chunk_pre:
        pre_arr.append(np.array(chunk_pre, dtype=np.int32))
        post_arr.append(np.array(chunk_post, dtype=np.int32))
        val_arr.append(np.array(chunk_val, dtype=np.float32))

    if val_arr:
        all_pre = np.concatenate(pre_arr)
        all_post = np.concatenate(post_arr)
        all_val = np.concatenate(val_arr)
        mat = sparse.coo_matrix((all_val, (all_post, all_pre)), shape=(n, n), dtype=np.float32).tocsr()
        mat.sum_duplicates()
        np.clip(mat.data, -1.5, 1.5, out=mat.data)
    else:
        mat = sparse.csr_matrix((n, n), dtype=np.float32)

    coords = _make_coords_vectorized(role_codes, cortex_codes, seed=42)
    _save_cache(cache_path, mat, role_codes, cortex_codes, nt_codes, coords)

    return {
        "weights": mat,
        "roles": [ROLE_NAMES[int(c)] for c in role_codes],
        "role_codes": role_codes,
        "cortex_codes": cortex_codes,
        "nt_codes": nt_codes,
        "coords": coords,
        "source": "flywire",
    }


def _load_flywire_subset(data_dir: Path, max_neurons: int) -> dict[str, Any]:
    """Fast stratified subset loader for small max_neurons (e.g., unit tests)."""
    # If full binary cache already exists, slice from it in <20 ms!
    cache_path = data_dir / "flywire_full.npz"
    if cache_path.is_file():
        full = _load_cache(cache_path)
        n_full = full["weights"].shape[0]
        if max_neurons >= n_full:
            return full
        rc = full["role_codes"]
        n_s = max(1, int(round(max_neurons * 0.15)))
        n_m = max(1, int(round(max_neurons * 0.15)))
        n_i = max(0, max_neurons - n_s - n_m)
        idx = np.concatenate([
            np.flatnonzero(rc == 0)[:n_s],
            np.flatnonzero(rc == 2)[:n_m],
            np.flatnonzero(rc == 1)[:n_i],
        ])[:max_neurons]
        sub_w = full["weights"][idx, :][:, idx].tocsr()
        sub_rc = full["role_codes"][idx]
        sub_cc = full["cortex_codes"][idx]
        sub_nt = full["nt_codes"][idx]
        return {
            "weights": sub_w,
            "roles": [ROLE_NAMES[int(c)] for c in sub_rc],
            "role_codes": sub_rc,
            "cortex_codes": sub_cc,
            "nt_codes": sub_nt,
            "coords": full["coords"][idx],
            "source": "flywire",
        }

    # Otherwise stream small pool directly from CSV.GZ
    neurons_path = data_dir / "neurons.csv.gz"
    conns_path = data_dir / "connections_princeton.csv.gz"
    buckets: dict[int, list[tuple[str, int, int, float]]] = {0: [], 1: [], 2: []}
    pool_limit = max(max_neurons * 2, 1200)

    with gzip.open(neurons_path, "rt", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        header = next(reader)
        col = {name.strip(): i for i, name in enumerate(header)}
        i_id, i_super, i_flow, i_nt = col["Root ID"], col["Super Class"], col["Flow"], col["Predicted NT type"]
        i_side = col.get("Soma side", -1)
        idx_c = 0
        for row in reader:
            if len(row) <= max(i_id, i_super, i_flow, i_nt):
                continue
            rid = row[i_id].strip()
            if not rid:
                continue
            rc = _classify_role(row[i_super], row[i_flow])
            if len(buckets[rc]) < pool_limit:
                ntc, sign = _classify_nt(row[i_nt])
                side = row[i_side] if (i_side >= 0 and len(row) > i_side) else ""
                cc = _classify_cortex(ntc, row[i_super], side, idx_c)
                buckets[rc].append((rid, ntc, cc, sign))
                idx_c += 1
            if all(len(v) >= pool_limit for v in buckets.values()):
                break

    n_s = max(1, int(round(max_neurons * 0.15))) if buckets[0] else 0
    n_m = max(1, int(round(max_neurons * 0.15))) if buckets[2] else 0
    n_i = max(0, max_neurons - n_s - n_m)
    selected: list[tuple[str, int, int, int, float]] = []
    for rc_k, cnt in ((0, n_s), (2, n_m), (1, n_i)):
        for rid, ntc, cc, sign in buckets[rc_k][:cnt]:
            selected.append((rid, rc_k, ntc, cc, sign))
    selected = selected[:max_neurons]

    n = len(selected)
    id_to_idx = {rid: i for i, (rid, _, _, _, _) in enumerate(selected)}
    role_codes = np.array([rc for _, rc, _, _, _ in selected], dtype=np.uint8)
    nt_codes = np.array([ntc for _, _, ntc, _, _ in selected], dtype=np.uint8)
    cortex_codes = np.array([cc for _, _, _, cc, _ in selected], dtype=np.uint8)
    signs = [sign for _, _, _, _, sign in selected]

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    with gzip.open(conns_path, "rt", encoding="utf-8", errors="replace") as f:
        header_line = f.readline().strip().split(",")
        col = {name.strip(): i for i, name in enumerate(header_line)}
        i_pre, i_post, i_syn = col["pre_root_id"], col["post_root_id"], col["syn_count"]
        min_len = max(i_pre, i_post, i_syn) + 1
        for line in f:
            parts = line.split(",")
            if len(parts) < min_len:
                continue
            pre_idx = id_to_idx.get(parts[i_pre])
            if pre_idx is None:
                continue
            post_idx = id_to_idx.get(parts[i_post])
            if post_idx is None:
                continue
            try:
                syn = float(parts[i_syn])
            except ValueError:
                continue
            rows.append(post_idx)
            cols.append(pre_idx)
            vals.append(signs[pre_idx] * math.log1p(max(0.0, syn)) / 5.0)

    if not vals and n > 1:
        for i in range(n):
            rows.append((i + 1) % n)
            cols.append(i)
            vals.append(0.25 * signs[i])

    mat = sparse.coo_matrix(
        (np.array(vals, dtype=np.float32), (np.array(rows, dtype=np.int32), np.array(cols, dtype=np.int32))),
        shape=(n, n),
        dtype=np.float32,
    ).tocsr()
    mat.sum_duplicates()

    return {
        "weights": mat,
        "roles": [ROLE_NAMES[int(c)] for c in role_codes],
        "role_codes": role_codes,
        "cortex_codes": cortex_codes,
        "nt_codes": nt_codes,
        "coords": _make_coords_vectorized(role_codes, cortex_codes, seed=42),
        "source": "flywire",
    }


def _build_synthetic(max_neurons: int) -> dict[str, Any]:
    rng = np.random.default_rng(42)
    n = max(10, max_neurons or 200)
    n_sens = max(1, int(round(n * 0.15)))
    n_motor = max(1, int(round(n * 0.15)))
    n_inter = max(0, n - n_sens - n_motor)
    role_codes = np.array([0] * n_sens + [1] * n_inter + [2] * n_motor, dtype=np.uint8)
    nt_codes = rng.choice([0, 0, 0, 0, 1, 2, 3, 4], size=n).astype(np.uint8)
    cortex_codes = np.where(nt_codes == 0, np.arange(n) % 6, 6).astype(np.uint8)

    edges_per_node = min(8, max(1, n - 1))
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for pre in range(n):
        sign = -1.0 if nt_codes[pre] == 1 else (-0.35 if nt_codes[pre] == 2 else 1.0)
        for k in range(1, edges_per_node // 2 + 1):
            rows.append((pre + k) % n)
            cols.append(pre)
            vals.append(sign * float(rng.uniform(0.18, 0.45)))
        rem = edges_per_node - (edges_per_node // 2)
        if rem > 0 and n > 1:
            for post in rng.integers(0, n, size=rem):
                if int(post) != pre:
                    rows.append(int(post))
                    cols.append(pre)
                    vals.append(sign * float(rng.uniform(0.15, 0.42)))

    mat = sparse.coo_matrix(
        (np.array(vals, dtype=np.float32), (np.array(rows, dtype=np.int32), np.array(cols, dtype=np.int32))),
        shape=(n, n),
        dtype=np.float32,
    ).tocsr()
    mat.sum_duplicates()

    return {
        "weights": mat,
        "roles": [ROLE_NAMES[int(c)] for c in role_codes],
        "role_codes": role_codes,
        "cortex_codes": cortex_codes,
        "nt_codes": nt_codes,
        "coords": _make_coords_vectorized(role_codes, cortex_codes, seed=42),
        "source": "synthetic",
    }


def load_connectome(data_dir: str | Path, max_neurons: int | None = 0) -> dict[str, Any]:
    """Load full 166,700-neuron FlyWire connectome (max_neurons=0/None) or a fast subset / synthetic fallback."""
    path = Path(data_dir)
    has_flywire = (
        (path / "flywire_full.npz").is_file()
        or ((path / "neurons.csv.gz").is_file() and (path / "connections_princeton.csv.gz").is_file())
    )
    if has_flywire:
        if max_neurons is None or max_neurons <= 0:
            return _load_flywire_full(path)
        return _load_flywire_subset(path, max_neurons=max_neurons)
    return _build_synthetic(max_neurons=max_neurons or 200)
