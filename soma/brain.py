"""Full-brain vectorized LIF engine with 6 repurposed ACH cortices, bidirectional engram recall & dopamine-gated STDP."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse

from soma.connectome import CORTEX_NAMES, ROLE_NAMES
from soma.schemas import ActiveNode, BrainConfig, NeuralTelemetry

_SENSORY_KEYS = ("valence", "arousal", "novelty", "silence", "warmth")


class SomaBrain:
    """Vectorized 166,700-neuron spiking network with 6 cognitive cortices, bidirectional engrams & STDP."""

    def __init__(self, connectome: dict[str, Any], config: BrainConfig | None = None) -> None:
        self.config = config or BrainConfig()
        self.weights: sparse.csr_matrix = connectome["weights"].tocsr().astype(np.float32).copy()
        self.roles: list[str] = list(connectome["roles"])
        self.coords: np.ndarray = np.asarray(connectome["coords"], dtype=np.float32)
        self.n: int = self.weights.shape[0]

        if "role_codes" in connectome:
            self.role_codes = np.asarray(connectome["role_codes"], dtype=np.uint8)
        else:
            rmap = {name: i for i, name in enumerate(ROLE_NAMES)}
            self.role_codes = np.array([rmap.get(r, 1) for r in self.roles], dtype=np.uint8)

        self.cortex_codes = np.asarray(
            connectome.get("cortex_codes", np.arange(self.n, dtype=np.uint8) % 6),
            dtype=np.uint8,
        )
        self.nt_codes = np.asarray(
            connectome.get("nt_codes", np.zeros(self.n, dtype=np.uint8)),
            dtype=np.uint8,
        )

        self._sensory_idx = np.flatnonzero(self.role_codes == 0)
        self._inter_idx = np.flatnonzero(self.role_codes == 1)
        self._motor_idx = np.flatnonzero(self.role_codes == 2)
        self._sensory_mod = np.arange(len(self._sensory_idx), dtype=np.int32) % len(_SENSORY_KEYS)

        # Precompute index arrays for all 6 ACH cortices and key neurotransmitter pools
        self._cortex_idx = {
            CORTEX_NAMES[i]: np.flatnonzero(self.cortex_codes == i) for i in range(6)
        }
        self._nt_idx = {
            "acetylcholine": np.flatnonzero(self.nt_codes == 0),
            "gaba": np.flatnonzero(self.nt_codes == 1),
            "dopamine": np.flatnonzero(self.nt_codes == 3),
            "serotonin": np.flatnonzero(self.nt_codes == 4),
            "octopamine": np.flatnonzero(self.nt_codes == 5),
        }

        self.v = np.zeros(self.n, dtype=np.float32)
        self.spikes = np.zeros(self.n, dtype=np.float32)
        self.prev_spikes = np.zeros(self.n, dtype=np.float32)
        self.tick: int = 0
        self.fly_retention: float = 1.0
        self._rng = np.random.default_rng(7)
        self._last_dopamine: float = 0.25
        # Bidirectional concept engram index: token -> neuron indices in concept_reservoir
        self._engram_index: dict[str, np.ndarray] = {}

    @property
    def fly_decay_pct(self) -> float:
        return float(round((1.0 - self.fly_retention) * 100.0, 3))

    def _build_sensory_current(self, sensory_input: dict[str, float]) -> np.ndarray:
        currents = np.zeros(self.n, dtype=np.float32)
        vec = np.array(
            [float(np.clip(sensory_input.get(k, 0.0), -2.0, 2.5)) for k in _SENSORY_KEYS],
            dtype=np.float32,
        )
        if len(self._sensory_idx):
            currents[self._sensory_idx] = vec[self._sensory_mod]

        # Targeted cortical stimulation (6 repurposed ACH cortices)
        valence, arousal, novelty, silence, warmth = vec
        tts_on = float(sensory_input.get("tts_enabled", 1.0))
        depth = float(np.clip(sensory_input.get("depth", 0.2), 0.0, 1.5))
        if len(self._cortex_idx["concept_reservoir"]):
            currents[self._cortex_idx["concept_reservoir"]] += np.float32(
                max(0.12, max(0.0, novelty) * 0.55 + depth * 0.45 + (1.0 - silence) * 0.22)
            )
        if len(self._cortex_idx["working_memory"]):
            currents[self._cortex_idx["working_memory"]] += np.float32(
                max(0.10, max(0.0, arousal) * 0.42 + depth * 0.28 + (1.0 - silence) * 0.18)
            )
        if len(self._cortex_idx["episodic_identity"]):
            currents[self._cortex_idx["episodic_identity"]] += np.float32(max(0.0, warmth + abs(valence) * 0.4) * 0.32)
        if len(self._cortex_idx["mirror_empathy"]):
            currents[self._cortex_idx["mirror_empathy"]] += np.float32((warmth * 0.4 + abs(valence) * 0.35))
        if len(self._cortex_idx["creativity_hub"]):
            # Moderate spontaneous spark so creativity_hub doesn't saturate concept_reservoir
            cre_idx = self._cortex_idx["creativity_hub"]
            spark_drive = np.float32(0.10 + max(0.0, silence) * 0.22 + max(0.0, novelty) * 0.18)
            currents[cre_idx] += spark_drive
            if len(cre_idx) > 8:
                sample = self._rng.choice(cre_idx, size=min(64, len(cre_idx) // 4 + 1), replace=False)
                currents[sample] += np.float32(0.28)
        if len(self._cortex_idx["prosody_expression"]):
            # TTS-aware 6th cortex: active only when TTS voice output is enabled
            pros_drive = (
                np.float32(max(0.08, (1.0 - silence) * 0.30 + warmth * 0.25 + abs(valence) * 0.20))
                if tts_on > 0.5
                else np.float32(0.04)
            )
            currents[self._cortex_idx["prosody_expression"]] += pros_drive
        return currents

    def _compute_concept_indices(self, token: str) -> np.ndarray | None:
        import hashlib

        concept_pool = self._cortex_idx.get("concept_reservoir")
        if concept_pool is None or len(concept_pool) == 0:
            return None
        h = int(hashlib.blake2b(token.encode("utf-8"), digest_size=8).hexdigest(), 16)
        count = min(96, len(concept_pool))
        stride = max(1, len(concept_pool) // count)
        offset = h % len(concept_pool)
        return concept_pool[(offset + np.arange(0, count) * stride) % len(concept_pool)]

    def stimulate_concepts(self, text: str) -> list[str]:
        """Project Turkish concept tokens into sparse neural assemblies (engrams) & index them for recall."""
        import hashlib
        import re

        stop = {"bir", "veya", "ama", "için", "gibi", "daha", "çok", "olan", "ben", "sen", "bu", "şu", "ne", "mi", "mı", "mu", "mü"}
        words = [w for w in re.findall(r"[a-zçğıöşü]{3,}", (text or "").lower()) if w not in stop]
        uniq = list(dict.fromkeys(words))[:6]
        if not uniq:
            return []

        episodic_pool = self._cortex_idx.get("episodic_identity")
        for token in uniq:
            idxs = self._compute_concept_indices(token)
            if idxs is not None and len(idxs) > 0:
                self.v[idxs] = np.clip(self.v[idxs] + np.float32(0.85), -2.5, 3.0)
                if token in self._engram_index:
                    self._engram_index.pop(token, None)
                self._engram_index[token] = idxs
                if len(self._engram_index) > 128:
                    oldest = next(iter(self._engram_index))
                    self._engram_index.pop(oldest, None)
            if episodic_pool is not None and len(episodic_pool) > 0:
                h = int(hashlib.blake2b(token.encode("utf-8"), digest_size=8).hexdigest(), 16)
                stride_e = max(1, len(episodic_pool) // 48)
                offset_e = (h >> 12) % len(episodic_pool)
                idxs_e = episodic_pool[(offset_e + np.arange(0, 48) * stride_e) % len(episodic_pool)]
                self.v[idxs_e] = np.clip(self.v[idxs_e] + np.float32(0.65), -2.5, 3.0)
        return uniq

    def recall_associations(self, exclude: list[str] | None = None, top_k: int = 3, min_activity: float = 0.08) -> list[str]:
        """Bidirectional readout: read back previously stored concept engrams co-activated via synaptic spread."""
        if not self._engram_index or self.n == 0:
            return []
        excluded = {w.lower() for w in (exclude or [])}
        activity = self.spikes * 1.2 + self.prev_spikes * 0.6 + np.maximum(0.0, self.v) * 0.35
        scored: list[tuple[float, str]] = []
        for token, idxs in self._engram_index.items():
            if token in excluded or len(idxs) == 0:
                continue
            score = float(np.mean(activity[idxs]))
            if score >= min_activity:
                scored.append((score, token))
        scored.sort(key=lambda x: -x[0])
        return [tok for _sc, tok in scored[: max(1, int(top_k))]]

    def _pool_activity(self, idx: np.ndarray, new_spikes: np.ndarray) -> float:
        if len(idx) == 0:
            return 0.0
        act = float(np.mean(np.abs(self.v[idx]) * 0.5 + new_spikes[idx]))
        return round(float(np.clip(act, 0.0, 1.0)), 4)

    def step(self, sensory_input: dict[str, float]) -> NeuralTelemetry:
        """Advance one vectorized LIF tick across the entire connectome."""
        self.tick += 1
        currents = self._build_sensory_current(sensory_input)

        synaptic = self.weights @ self.spikes
        self.v = self.config.leak * self.v + synaptic + currents
        np.clip(self.v, -2.5, 3.0, out=self.v)

        fired_mask = self.v >= self.config.threshold
        new_spikes = fired_mask.astype(np.float32)
        self.v[fired_mask] = 0.0

        self.prev_spikes = self.spikes
        self.spikes = new_spikes

        score = new_spikes * 2.0 + np.abs(self.v)
        top_k = min(48, self.n)
        top_idx = np.argpartition(score, -top_k)[-top_k:] if top_k < self.n else np.arange(self.n)
        top_idx = top_idx[np.argsort(score[top_idx])[::-1]]

        active_nodes = [
            ActiveNode(
                id=int(i),
                x=float(self.coords[i, 0]),
                y=float(self.coords[i, 1]),
                role=self.roles[int(i)],
                v=float(round(float(self.v[i]), 4)),
                fired=bool(new_spikes[i] > 0.0),
            )
            for i in top_idx
        ]

        cortex_activity = {
            name: self._pool_activity(idx, new_spikes)
            for name, idx in self._cortex_idx.items()
        }
        neurotransmitters = {
            name: self._pool_activity(idx, new_spikes)
            for name, idx in self._nt_idx.items()
        }
        self._last_dopamine = max(0.15, neurotransmitters.get("dopamine", 0.25))

        return NeuralTelemetry(
            tick=self.tick,
            firing_rate=float(np.mean(new_spikes)) if self.n > 0 else 0.0,
            sensory_activity=self._pool_activity(self._sensory_idx, new_spikes),
            inter_activity=self._pool_activity(self._inter_idx, new_spikes),
            motor_activity=self._pool_activity(self._motor_idx, new_spikes),
            fly_decay_pct=self.fly_decay_pct,
            active_nodes=active_nodes,
            cortex_activity=cortex_activity,
            neurotransmitters=neurotransmitters,
        )

    def adapt(self, reward: float, decay: float = 0.002) -> float:
        """Apply vectorized dopamine-gated 3-factor STDP plasticity + biological weight decay."""
        d = float(np.clip(decay, 0.0, 0.5))
        if self.weights.nnz > 0:
            self.weights.data *= np.float32(1.0 - d)
        self.fly_retention = max(0.0, self.fly_retention * (1.0 - d))

        if self.weights.nnz > 0 and reward != 0.0:
            # Vectorized CSR 3-factor dopamine-gated STDP across active post-neurons
            da_gate = 0.5 + self._last_dopamine
            delta = np.float32(self.config.stdp_rate * float(np.clip(reward, -1.0, 1.0)) * da_gate)
            active_post = np.flatnonzero((self.spikes > 0.0) | (self.prev_spikes > 0.0))
            if len(active_post) > 1200:
                active_post = self._rng.choice(active_post, size=1200, replace=False)

            if len(active_post) > 0:
                post_mask = np.zeros(self.n, dtype=bool)
                post_mask[active_post] = True
                row_counts = np.diff(self.weights.indptr)
                edge_post_mask = np.repeat(post_mask, row_counts)
                active_pre = self.prev_spikes > 0.0
                edge_pre_mask = active_pre[self.weights.indices]
                update_mask = edge_post_mask & edge_pre_mask
                if np.any(update_mask):
                    self.weights.data[update_mask] += delta

            np.nan_to_num(self.weights.data, copy=False, nan=0.0, posinf=1.5, neginf=-1.5)
            np.clip(self.weights.data, -1.5, 1.5, out=self.weights.data)

        return self.fly_decay_pct

    def save_plasticity(self, path: str | Path) -> None:
        """Persist fly_retention, learned synaptic weights, and stored concept engram keys."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            p,
            fly_retention=np.array([self.fly_retention], dtype=np.float64),
            nnz=np.array([self.weights.nnz], dtype=np.int64),
            weights_data=self.weights.data,
        )
        try:
            engram_path = p.with_suffix(".engrams.json")
            engram_path.write_text(
                json.dumps(list(self._engram_index.keys()), ensure_ascii=False),
                encoding="utf-8",
            )
        except OSError:
            pass

    def load_plasticity(self, path: str | Path) -> bool:
        """Restore persisted synaptic weights & concept engram index if shape/nnz matches."""
        p = Path(path)
        if not p.is_file():
            return False
        try:
            with np.load(p) as data:
                saved_nnz = int(data["nnz"][0])
                if saved_nnz != self.weights.nnz:
                    return False
                w_data = np.asarray(data["weights_data"], dtype=np.float32)
                if w_data.shape != self.weights.data.shape:
                    return False
                self.weights.data[:] = np.clip(np.nan_to_num(w_data, nan=0.0), -1.5, 1.5)
                self.fly_retention = float(np.clip(data["fly_retention"][0], 0.0, 1.0))
            engram_path = p.with_suffix(".engrams.json")
            if engram_path.is_file():
                tokens = json.loads(engram_path.read_text(encoding="utf-8"))
                if isinstance(tokens, list):
                    for tok in tokens[-128:]:
                        if isinstance(tok, str) and tok.strip():
                            idxs = self._compute_concept_indices(tok.strip())
                            if idxs is not None:
                                self._engram_index[tok.strip()] = idxs
            return True
        except Exception:
            return False
