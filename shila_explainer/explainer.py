"""
SHILA Explainer — Bug-Fixed, Theory-Aligned Single-File Implementation
======================================================================
Implements the SHILA methodology for tabular and image modalities:
- Stage 1: Hard-label conflict detection (Delta_ik, D(x), D_max(L, C),
  D_tilde(x), gating C, global D_bar, global pairwise Delta_ik^global).
- Stage 2: Dual-channel Banzhaf attribution (psi+, psi-, M, psi_net) via
  exact enumeration or unbiased Monte Carlo coalition sampling.
- Sampling: Interventional and conditional Gaussian for v_x(S).
- Validation: R_inst(x) and R_med(x) relative to D_tilde(x), returning
  None / N/A when C_eval is empty.
- Plots: Single-frame tabular summary, 4-panel image conflict heatmap,
  red-highlighted conflict patches per instance, and universal conflict view.
"""

from __future__ import annotations

import itertools
import math
import os
import time
from typing import Callable, Dict, List, Literal, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


class SHILAExplainer:
    def __init__(
        self,
        models: Dict[str, Callable[[np.ndarray], np.ndarray]],
        background_data: np.ndarray,
        modality: Literal["tabular", "image"] = "tabular",
        sampling_strategy: Literal["interventional", "conditional_gaussian"] = "interventional",
        n_bg_samples: int = 10,
        tau_conf: float = 0.0,
        method: Literal["auto", "exact", "monte_carlo"] = "auto",
        n_classes: int = 2,
        exact_threshold_d: Optional[int] = 6,
        n_coalitions: Optional[int] = 200,
        feature_names: Optional[List[str]] = None,
        patch_grid: Tuple[int, int] = (4, 4),
        gaussian_reg: float = 1e-6,
        image_clip_range: Optional[Tuple[float, float]] = None,
        neutral_atol: float = 1e-6,
        random_state: Optional[int] = 42,
    ):
        if len(models) < 2:
            raise ValueError("At least 2 models (L >= 2) are required.")
        if n_classes < 2:
            raise ValueError("At least 2 classes (C >= 2) are required.")
        if not (0.0 <= tau_conf < 1.0):
            raise ValueError("tau_conf must be in [0, 1).")
        if modality not in ("tabular", "image"):
            raise ValueError("modality must be 'tabular' or 'image'.")
        if sampling_strategy not in ("interventional", "conditional_gaussian"):
            raise ValueError("sampling_strategy must be 'interventional' or 'conditional_gaussian'.")
        if method not in ("auto", "exact", "monte_carlo"):
            raise ValueError("method must be 'auto', 'exact', or 'monte_carlo'.")
        if method == "auto" and exact_threshold_d is None:
            raise ValueError("exact_threshold_d must be provided when method='auto'.")
        if method in ("monte_carlo", "auto") and (n_coalitions is None or n_coalitions < 1):
            raise ValueError("n_coalitions must be >= 1 when method is 'monte_carlo' or 'auto'.")
        if background_data is None or len(background_data) == 0:
            raise ValueError("background_data must be a non-empty array.")
        if n_bg_samples < 1:
            raise ValueError("n_bg_samples must be >= 1.")

        self.model_names = list(models.keys())
        self.models = list(models.values())
        self.L = len(self.models)
        self.C = int(n_classes)
        self.modality = modality
        self.sampling_strategy = sampling_strategy
        self.n_bg_samples = int(n_bg_samples)
        self.tau_conf = float(tau_conf)
        self.method = method
        self.exact_threshold_d = exact_threshold_d
        self.n_coalitions = int(n_coalitions) if n_coalitions is not None else None
        self.patch_grid = tuple(patch_grid)
        self.gaussian_reg = float(gaussian_reg)
        self.image_clip_range = image_clip_range
        self.neutral_atol = float(neutral_atol)
        self.random_state = random_state
        self.rng = np.random.default_rng(random_state)

        # Eq. (4): D_max(L, C) = 1 - q[C(q - 1) + 2r] / (L(L - 1))
        q = self.L // self.C
        r = self.L - q * self.C
        denom_pairs = self.L * (self.L - 1)
        self.d_max = 1.0 - (q * (self.C * (q - 1) + 2 * r)) / denom_pairs

        self.bg_raw = np.asarray(background_data, dtype=float)
        if self.modality == "tabular":
            if self.bg_raw.ndim != 2:
                raise ValueError("Tabular background_data must have shape (n_bg, d).")
            self.d = self.bg_raw.shape[1]
            self.feature_names = (
                list(feature_names)
                if feature_names is not None
                else [f"Feature {i}" for i in range(self.d)]
            )
            self.bg_rep = self.bg_raw
        else:
            if self.bg_raw.ndim not in (3, 4):
                raise ValueError("Image background_data must have shape (n_bg, H, W) or (n_bg, H, W, C).")
            self.grid_rows, self.grid_cols = self.patch_grid
            self.d = self.grid_rows * self.grid_cols
            self.feature_names = (
                list(feature_names)
                if feature_names is not None
                else [
                    f"Patch ({row},{col})"
                    for row in range(self.grid_rows)
                    for col in range(self.grid_cols)
                ]
            )
            self._img_has_channels = self.bg_raw.ndim == 4
            self._img_channels = self.bg_raw.shape[-1] if self._img_has_channels else 1
            H, W = self.bg_raw.shape[1], self.bg_raw.shape[2]
            self._bg_slices = self._get_patch_slices(H, W)
            self.bg_rep = self._images_to_patch_vectors(self.bg_raw, self._bg_slices)

        self._init_gaussian_params()

    def _init_gaussian_params(self) -> None:
        if self.sampling_strategy != "conditional_gaussian":
            self.mu, self.sigma = None, None
            return
        self.mu = np.mean(self.bg_rep, axis=0)
        if self.bg_rep.shape[0] > 1:
            sigma = np.atleast_2d(np.asarray(np.cov(self.bg_rep, rowvar=False), dtype=float))
        else:
            sigma = np.zeros((self.d, self.d), dtype=float)
        self.sigma = sigma + self.gaussian_reg * np.eye(self.d)

    def _get_patch_slices(self, H: int, W: int) -> List[Tuple[slice, slice]]:
        r_edges = np.linspace(0, H, self.grid_rows + 1, dtype=int)
        c_edges = np.linspace(0, W, self.grid_cols + 1, dtype=int)
        return [
            (slice(r_edges[r], r_edges[r + 1]), slice(c_edges[c], c_edges[c + 1]))
            for r in range(self.grid_rows)
            for c in range(self.grid_cols)
        ]

    def _validate_image_shape(self, img: np.ndarray, label: str = "image") -> np.ndarray:
        arr = np.asarray(img, dtype=float)
        if self._img_has_channels:
            if arr.ndim != 3 or arr.shape[-1] != self._img_channels:
                raise ValueError(
                    f"{label} must have shape (H, W, {self._img_channels}) to match background_data."
                )
        else:
            if arr.ndim != 2:
                raise ValueError(f"{label} must have shape (H, W) to match background_data.")
        return arr

    def _images_to_patch_vectors(self, imgs: np.ndarray, slices: List[Tuple[slice, slice]]) -> np.ndarray:
        vecs = np.empty((imgs.shape[0], self.d), dtype=float)
        for i in range(imgs.shape[0]):
            img = self._validate_image_shape(imgs[i], label=f"background_data[{i}]")
            for p_idx, (rs, cs) in enumerate(slices):
                vecs[i, p_idx] = float(np.mean(img[rs, cs]))
        return vecs

    def _denorm_image(
        self,
        image: np.ndarray,
        mean: Optional[Sequence[float]] = None,
        std: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        img = np.asarray(image, dtype=float)
        if mean is not None and std is not None:
            mean_arr = np.asarray(mean, dtype=float)
            std_arr = np.asarray(std, dtype=float)
            # Support channels-first (C, H, W) by transposing to (H, W, C) for display
            if img.ndim == 3 and img.shape[0] == mean_arr.shape[0] and img.shape[-1] != mean_arr.shape[0]:
                img = np.moveaxis(img, 0, -1)
            if img.ndim == 3 and mean_arr.ndim == 1:
                mean_arr = mean_arr.reshape(1, 1, -1)
                std_arr = std_arr.reshape(1, 1, -1)
            img = img * std_arr + mean_arr
        elif img.max() > 1.0:
            img = img / 255.0
        return np.clip(img, 0.0, 1.0)

    def _as_batch(self, X: np.ndarray, single_instance: bool = False) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        if self.modality == "tabular":
            if single_instance or X_arr.ndim == 1:
                return X_arr.reshape(1, -1)
            if X_arr.ndim != 2:
                raise ValueError("Tabular batch X must have shape (n, d).")
            return X_arr
        if single_instance:
            return self._validate_image_shape(X_arr, label="image")[None, ...]
        if self._img_has_channels:
            if X_arr.ndim != 4 or X_arr.shape[-1] != self._img_channels:
                raise ValueError(f"Image batch X must have shape (n, H, W, {self._img_channels}).")
        else:
            if X_arr.ndim != 3:
                raise ValueError("Image batch X must have shape (n, H, W).")
        return X_arr

    def _predict_hard_labels(self, X: np.ndarray, single_instance: bool = False) -> np.ndarray:
        X_batch = self._as_batch(X, single_instance=single_instance)
        return np.column_stack([np.asarray(m(X_batch)).astype(int).ravel() for m in self.models])

    def compute_conflict_scores(
        self, X: np.ndarray, return_matrices: bool = False, single_instance: bool = False
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        preds = self._predict_hard_labels(X, single_instance=single_instance)
        n_pairs = math.comb(self.L, 2)
        conflict_matrices = (preds[:, :, None] != preds[:, None, :]).astype(float)
        iu = np.triu_indices(self.L, k=1)
        d_raw = conflict_matrices[:, iu[0], iu[1]].sum(axis=1) / n_pairs
        d_tilde = np.clip(d_raw / self.d_max, 0.0, 1.0) if self.d_max > 0.0 else np.zeros_like(d_raw)
        return (d_tilde, conflict_matrices) if return_matrices else (d_tilde, None)

    def detect_conflicts(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        scores, _ = self.compute_conflict_scores(X)
        return np.where(scores > self.tau_conf)[0], scores

    def _sample_unobserved_vectors(
        self, x_vec: np.ndarray, coalition_mask: np.ndarray, n_samples: int, rng: Optional[np.random.Generator] = None
    ) -> np.ndarray:
        gen = self.rng if rng is None else rng
        obs_idx, unobs_idx = np.where(coalition_mask)[0], np.where(~coalition_mask)[0]
        hybrids = np.tile(x_vec, (n_samples, 1)).astype(float)
        if len(unobs_idx) == 0:
            return hybrids
        if self.sampling_strategy == "interventional":
            m = self.bg_rep.shape[0]
            for j in unobs_idx:
                hybrids[:, j] = self.bg_rep[gen.integers(0, m, size=n_samples), j]
            return hybrids
        if len(obs_idx) == 0:
            mu_cond = self.mu[unobs_idx]
            sigma_cond = self.sigma[np.ix_(unobs_idx, unobs_idx)]
        else:
            mu_s, mu_u = self.mu[obs_idx], self.mu[unobs_idx]
            sig_ss = self.sigma[np.ix_(obs_idx, obs_idx)]
            sig_uu = self.sigma[np.ix_(unobs_idx, unobs_idx)]
            sig_us = self.sigma[np.ix_(unobs_idx, obs_idx)]
            sig_ss_inv = np.linalg.pinv(sig_ss)
            mu_cond = mu_u + sig_us @ sig_ss_inv @ (x_vec[obs_idx] - mu_s)
            sigma_cond = sig_uu - sig_us @ sig_ss_inv @ sig_us.T
            sigma_cond = 0.5 * (sigma_cond + sigma_cond.T) + self.gaussian_reg * np.eye(len(unobs_idx))
        hybrids[:, unobs_idx] = gen.multivariate_normal(mu_cond, sigma_cond, size=n_samples)
        return hybrids

    def _sample_hybrids(
        self, x: np.ndarray, coalition_mask: np.ndarray, n_samples: int, rng: Optional[np.random.Generator] = None
    ) -> np.ndarray:
        gen = self.rng if rng is None else rng
        if self.modality == "tabular":
            return self._sample_unobserved_vectors(np.asarray(x, dtype=float).ravel(), coalition_mask, n_samples, rng=gen)
        img = self._validate_image_shape(x, label="image")
        H, W = img.shape[:2]
        slices = self._get_patch_slices(H, W)
        unobs_idx = np.where(~coalition_mask)[0]
        hybrids = np.repeat(img[None, ...], n_samples, axis=0).astype(float)
        if len(unobs_idx) == 0:
            return hybrids
        if self.sampling_strategy == "interventional":
            m = self.bg_raw.shape[0]
            for idx in unobs_idx:
                rs, cs = slices[idx]
                hybrids[:, rs, cs] = self.bg_raw[gen.integers(0, m, size=n_samples)][:, rs, cs]
        else:
            x_vec = self._images_to_patch_vectors(img[None, ...], slices)[0]
            sampled_vecs = self._sample_unobserved_vectors(x_vec, coalition_mask, n_samples, rng=gen)
            for s_i in range(n_samples):
                for idx in unobs_idx:
                    rs, cs = slices[idx]
                    patch = img[rs, cs]
                    hybrids[s_i, rs, cs] = patch + (float(sampled_vecs[s_i, idx]) - float(np.mean(patch)))
        if self.image_clip_range is not None:
            hybrids = np.clip(hybrids, self.image_clip_range[0], self.image_clip_range[1])
        return hybrids

    def _batched_value_function(
        self, x: np.ndarray, masks: Sequence[np.ndarray], rng: Optional[np.random.Generator] = None
    ) -> np.ndarray:
        if not masks:
            return np.array([], dtype=float)
        all_hybrids = np.concatenate([self._sample_hybrids(x, m, self.n_bg_samples, rng=rng) for m in masks], axis=0)
        scores, _ = self.compute_conflict_scores(all_hybrids)
        return scores.reshape(len(masks), self.n_bg_samples).mean(axis=1)

    def explain_instance(self, x: np.ndarray, rng: Optional[np.random.Generator] = None) -> Dict[str, object]:
        gen = self.rng if rng is None else rng
        x_arr = np.asarray(x, dtype=float).ravel() if self.modality == "tabular" else self._validate_image_shape(x, label="image")
        use_exact = (self.d <= self.exact_threshold_d) if self.method == "auto" else (self.method == "exact")
        psi_plus = np.zeros(self.d, dtype=float)
        psi_minus = np.zeros(self.d, dtype=float)

        if use_exact:
            all_bits = list(itertools.product([False, True], repeat=self.d))
            v_cache = dict(zip(all_bits, self._batched_value_function(x_arr, [np.array(b, dtype=bool) for b in all_bits], rng=gen)))
            denom = 2 ** (self.d - 1)
            for i in range(self.d):
                pos_sum = neg_sum = 0.0
                for bits in all_bits:
                    if bits[i]:
                        continue
                    b_with_i = list(bits)
                    b_with_i[i] = True
                    delta_i = v_cache[tuple(b_with_i)] - v_cache[bits]
                    pos_sum += max(0.0, delta_i)
                    neg_sum += min(0.0, delta_i)
                psi_plus[i], psi_minus[i] = pos_sum / denom, neg_sum / denom
        else:
            B = self.n_coalitions
            masks_s, masks_si = [], []
            for i in range(self.d):
                for _ in range(B):
                    ms = gen.random(self.d) < 0.5
                    ms[i] = False
                    msi = ms.copy()
                    msi[i] = True
                    masks_s.append(ms)
                    masks_si.append(msi)
            all_v = self._batched_value_function(x_arr, masks_s + masks_si, rng=gen)
            deltas = (all_v[len(masks_s):] - all_v[:len(masks_s)]).reshape(self.d, B)
            psi_plus = np.mean(np.maximum(0.0, deltas), axis=1)
            psi_minus = np.mean(np.minimum(0.0, deltas), axis=1)

        mediator_strength = -psi_minus
        psi_net = psi_plus - mediator_strength
        out: Dict[str, object] = {
            "psi_plus": psi_plus,
            "psi_minus": psi_minus,
            "mediator_strength": mediator_strength,
            "psi_net": psi_net,
            "method_used": "exact" if use_exact else "monte_carlo",
        }
        if self.modality == "image":
            out["heatmap_instigator"] = psi_plus.reshape(self.grid_rows, self.grid_cols)
            out["heatmap_mediator"] = mediator_strength.reshape(self.grid_rows, self.grid_cols)
            out["heatmap_net"] = psi_net.reshape(self.grid_rows, self.grid_cols)
        return out

    def perturbation_validation(
        self, x: np.ndarray, top_k_instigators: Sequence[int], top_k_mediators: Sequence[int], d_orig: Optional[float] = None
    ) -> Tuple[float, float]:
        x_arr = np.asarray(x, dtype=float).ravel() if self.modality == "tabular" else self._validate_image_shape(x, label="image")
        if d_orig is None:
            d_orig = float(self.compute_conflict_scores(x_arr, single_instance=True)[0][0])
        if d_orig <= 0.0:
            return 0.0, 0.0
        mask_inst = np.ones(self.d, dtype=bool)
        mask_inst[list(top_k_instigators)] = False
        mask_med = np.ones(self.d, dtype=bool)
        mask_med[list(top_k_mediators)] = False
        d_inst, d_med = self._batched_value_function(x_arr, [mask_inst, mask_med])
        return float(((d_orig - d_inst) / d_orig) * 100.0), float(((d_med - d_orig) / d_orig) * 100.0)

    def explain_dataset(self, X_test: np.ndarray, max_instances: Optional[int] = None, top_k_validate: int = 2) -> Dict[str, object]:
        t0 = time.time()
        X_arr = self._as_batch(X_test)
        scores, conflict_matrices = self.compute_conflict_scores(X_arr, return_matrices=True)
        conflict_idx = np.where(scores > self.tau_conf)[0]
        global_d = float(np.mean(scores))
        eval_idx = conflict_idx[:max_instances] if (max_instances is not None and len(conflict_idx) > max_instances) else conflict_idx

        if len(eval_idx) == 0:
            return {
                "global_d": global_d, "conflict_indices": conflict_idx, "evaluated_indices": eval_idx,
                "all_conflict_count": int(len(conflict_idx)), "total_instances": int(len(X_arr)),
                "scores": scores, "conflict_matrices": conflict_matrices,
                "global_psi_plus": None, "global_psi_minus": None, "global_mediator_strength": None,
                "local_explanations": {}, "r_inst_list": [], "r_med_list": [],
                "mean_r_inst": None, "mean_r_med": None, "runtime_sec": float(time.time() - t0),
            }

        local_exps, psi_plus_all, psi_minus_all, r_inst_list, r_med_list = {}, [], [], [], []
        k_val = min(top_k_validate, self.d)
        for idx in eval_idx:
            idx_int = int(idx)
            exp = self.explain_instance(X_arr[idx_int])
            local_exps[idx_int] = exp
            psi_plus_all.append(exp["psi_plus"])
            psi_minus_all.append(exp["psi_minus"])
            r_i, r_m = self.perturbation_validation(
                X_arr[idx_int], np.argsort(exp["psi_plus"])[-k_val:], np.argsort(exp["mediator_strength"])[-k_val:], float(scores[idx_int])
            )
            r_inst_list.append(r_i)
            r_med_list.append(r_m)

        global_psi_plus = np.mean(psi_plus_all, axis=0)
        global_psi_minus = np.mean(psi_minus_all, axis=0)
        return {
            "global_d": global_d, "conflict_indices": conflict_idx, "evaluated_indices": eval_idx,
            "all_conflict_count": int(len(conflict_idx)), "total_instances": int(len(X_arr)),
            "scores": scores, "conflict_matrices": conflict_matrices,
            "global_psi_plus": global_psi_plus, "global_psi_minus": global_psi_minus,
            "global_mediator_strength": -global_psi_minus, "local_explanations": local_exps,
            "r_inst_list": r_inst_list, "r_med_list": r_med_list,
            "mean_r_inst": float(np.mean(r_inst_list)), "mean_r_med": float(np.mean(r_med_list)),
            "runtime_sec": float(time.time() - t0),
        }

    def get_result_matrix(self, results: dict) -> pd.DataFrame:
        total = results.get("total_instances", len(results["scores"]))
        all_c = results["all_conflict_count"]
        has_eval = results["global_psi_plus"] is not None
        return pd.DataFrame({
            "Metric": [
                "Modality", "L", "C", "Sampling", "D_max(L,C)", "D_bar",
                "N", "|C|", "|C_eval|", "Conflict Rate (%)", "Mean R_inst (%)", "Mean R_med (%)", "Runtime (s)",
            ],
            "Value": [
                self.modality, self.L, self.C, self.sampling_strategy, round(self.d_max, 4),
                round(results["global_d"], 4), total, all_c, len(results["evaluated_indices"]),
                round((all_c / total * 100.0) if total > 0 else 0.0, 2),
                round(results["mean_r_inst"], 2) if has_eval else "N/A",
                round(results["mean_r_med"], 2) if has_eval else "N/A",
                round(results.get("runtime_sec", 0.0), 3),
            ],
        })

    def get_attribution_table(self, results: dict) -> pd.DataFrame:
        if results.get("global_psi_plus") is None:
            raise ValueError("Global attribution scores are N/A (C_eval is empty).")
        psi_p, med_s = results["global_psi_plus"], results["global_mediator_strength"]
        psi_net = psi_p - med_s
        roles = [
            "Neutral" if abs(p - m) <= self.neutral_atol else ("Instigator" if p > m else "Mediator")
            for p, m in zip(psi_p, med_s)
        ]
        return pd.DataFrame({
            "Feature / Patch": self.feature_names,
            "Psi_plus": np.round(psi_p, 4),
            "M": np.round(med_s, 4),
            "Psi_net": np.round(psi_net, 4),
            "Dominant_Role": roles,
        }).sort_values(by="Psi_net", ascending=False).reset_index(drop=True)

    def get_pairwise_conflict_df(self, results: dict) -> pd.DataFrame:
        mat = results.get("conflict_matrices")
        if mat is None or len(mat) == 0:
            raise ValueError("conflict_matrices is empty or unavailable.")
        return pd.DataFrame(np.round(np.asarray(mat, dtype=float).mean(axis=0), 4), index=self.model_names, columns=self.model_names)

    def compare_sampling_strategies(self, X_test: np.ndarray, max_instances: Optional[int] = None, top_k_validate: int = 2) -> pd.DataFrame:
        orig = self.sampling_strategy
        rows = []
        try:
            for strat in ("interventional", "conditional_gaussian"):
                self.sampling_strategy = strat
                self._init_gaussian_params()
                res = self.explain_dataset(X_test, max_instances=max_instances, top_k_validate=top_k_validate)
                rows.append({
                    "Sampling Strategy": strat, "D_bar": round(res["global_d"], 4), "|C_eval|": len(res["evaluated_indices"]),
                    "R_inst (%)": round(res["mean_r_inst"], 2) if res["mean_r_inst"] is not None else "N/A",
                    "R_med (%)": round(res["mean_r_med"], 2) if res["mean_r_med"] is not None else "N/A",
                    "Runtime (s)": round(res["runtime_sec"], 3),
                })
        finally:
            self.sampling_strategy = orig
            self._init_gaussian_params()
        return pd.DataFrame(rows)

    def compare_exact_vs_mc(self, x: np.ndarray, coalition_list: Sequence[int] = (30, 50, 100, 200, 500), seed: int = 42) -> pd.DataFrame:
        orig_m, orig_b = self.method, self.n_coalitions
        try:
            self.method = "exact"
            t0 = time.time()
            exact_net = self.explain_instance(x)["psi_net"]
            rows = [{"Method": "Exact", "B": 2 ** (self.d - 1), "MAE": 0.0, "Spearman": 1.0, "Runtime (s)": round(time.time() - t0, 4)}]
            self.method = "monte_carlo"
            seed_seq = np.random.SeedSequence(seed)
            child_seqs = seed_seq.spawn(len(coalition_list))
            for b, child_seq in zip(coalition_list, child_seqs):
                self.n_coalitions = int(b)
                t0 = time.time()
                mc_net = self.explain_instance(x, rng=np.random.default_rng(child_seq))["psi_net"]
                corr = float(spearmanr(exact_net, mc_net).correlation) if np.std(mc_net) > 0 else 0.0
                rows.append({"Method": "Monte Carlo", "B": int(b), "MAE": round(float(np.mean(np.abs(exact_net - mc_net))), 4), "Spearman": round(corr, 4), "Runtime (s)": round(time.time() - t0, 4)})
        finally:
            self.method, self.n_coalitions = orig_m, orig_b
        return pd.DataFrame(rows)

    def print_instance_report(self, idx: int, results: dict, top_k: int = 3) -> None:
        score = float(results["scores"][idx])
        status = "CONFLICT DETECTED" if score > self.tau_conf else "CONSENSUS / BELOW TAU"
        print(f"[Instance {idx}] D_tilde={score:.4f} | tau={self.tau_conf:.2f} | {status}")
        exp = results["local_explanations"].get(idx)
        if exp is None:
            print("  No local explanation (not in C_eval).")
            return
        psi_p, med_s = exp["psi_plus"], exp["mediator_strength"]
        top_inst = np.argsort(psi_p)[::-1][:top_k]
        top_med = np.argsort(med_s)[::-1][:top_k]
        print("  Top Conflict Patches (Red / Psi+):", ", ".join(f"{self.feature_names[i]} ({psi_p[i]:.4f})" for i in top_inst))
        print("  Top Mediator Patches (M)         :", ", ".join(f"{self.feature_names[i]} ({med_s[i]:.4f})" for i in top_med))

    def plot_image_conflict(
        self, image: np.ndarray, explanation: dict, alpha: float = 0.55,
        mean: Optional[Sequence[float]] = None, std: Optional[Sequence[float]] = None,
        save_path: Optional[str] = None, dpi: int = 300, show_plot: bool = True,
    ) -> None:
        if self.modality != "image":
            raise ValueError("plot_image_conflict is only available for modality='image'.")
        img_disp = self._denorm_image(image, mean=mean, std=std)
        H, W = img_disp.shape[:2]
        fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
        for ax, (title, hmap, cm) in zip(axes, [
            ("Original", None, None), ("Instigator (Psi+)", explanation["heatmap_instigator"], "Reds"),
            ("Mediator (M)", explanation["heatmap_mediator"], "Blues"), ("Net (Psi_net)", explanation["heatmap_net"], "coolwarm"),
        ]):
            ax.imshow(img_disp, cmap="gray" if img_disp.ndim == 2 else None)
            if hmap is not None:
                im = ax.imshow(hmap, cmap=cm, alpha=alpha, extent=(0, W, H, 0))
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            ax.set_title(title, fontweight="bold")
            ax.axis("off")
        plt.tight_layout()
        if save_path:
            os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
            fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        plt.show() if show_plot else plt.close(fig)

    def plot_image_conflict_red(
        self, image: np.ndarray, results: dict, idx: int, patch_quantile: float = 0.75,
        alpha: float = 0.60, mean: Optional[Sequence[float]] = None, std: Optional[Sequence[float]] = None,
        save_path: Optional[str] = None, dpi: int = 300, show_plot: bool = True, print_report: bool = True,
    ) -> None:
        if self.modality != "image":
            raise ValueError("plot_image_conflict_red is only for modality='image'.")
        if print_report:
            self.print_instance_report(idx, results)
        exp = results["local_explanations"].get(idx)
        if exp is None:
            print(f"Skipping red plot for instance {idx}: not in C_eval.")
            return
        h_inst = np.asarray(exp["heatmap_instigator"], dtype=float)
        score = float(results["scores"][idx])
        is_conflict = score > self.tau_conf
        thresh = np.quantile(h_inst, patch_quantile) if h_inst.max() > 0 else 0.0
        red_mask = np.where(h_inst >= thresh, h_inst, 0.0)
        red_norm = red_mask / red_mask.max() if red_mask.max() > 0 else np.zeros_like(red_mask)
        img_disp = self._denorm_image(image, mean=mean, std=std)
        H, W = img_disp.shape[:2]
        slices = self._get_patch_slices(H, W)
        cmap_img = "gray" if img_disp.ndim == 2 else None

        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5))
        axes[0].imshow(img_disp, cmap=cmap_img)
        for r_s, c_s in slices:
            axes[0].add_patch(plt.Rectangle((c_s.start, r_s.start), c_s.stop - c_s.start, r_s.stop - r_s.start, fill=False, edgecolor="white", linewidth=0.6, alpha=0.6))
        axes[0].set_title(f"Instance {idx} (D_tilde={score:.3f})", fontweight="bold")
        axes[0].axis("off")

        axes[1].imshow(img_disp, cmap=cmap_img)
        red_rgba = np.zeros((self.grid_rows, self.grid_cols, 4), dtype=float)
        red_rgba[..., 0] = 1.0
        red_rgba[..., 3] = np.clip(red_norm * alpha, 0.0, alpha)
        axes[1].imshow(red_rgba, extent=(0, W, H, 0), interpolation="nearest")
        for p_idx, (r_s, c_s) in enumerate(slices):
            r_i, c_i = divmod(p_idx, self.grid_cols)
            if red_norm[r_i, c_i] > 0:
                axes[1].add_patch(plt.Rectangle((c_s.start, r_s.start), c_s.stop - c_s.start, r_s.stop - r_s.start, fill=False, edgecolor="#ff1a1a", linewidth=2.0))
        axes[1].set_title("Conflict Patches (RED)", color="#b30000", fontweight="bold")
        axes[1].axis("off")

        axes[2].imshow(img_disp, cmap=cmap_img)
        im = axes[2].imshow(h_inst, cmap="Reds", alpha=alpha, extent=(0, W, H, 0))
        plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
        axes[2].set_title("Instigator Heatmap (Psi+)", fontweight="bold")
        axes[2].axis("off")

        banner = "STATUS: CONFLICT DETECTED" if is_conflict else "STATUS: NO CONFLICT"
        fig.suptitle(f"{banner} — {self.model_names}", fontsize=12, fontweight="bold", color="#b30000" if is_conflict else "#1f77b4")
        plt.tight_layout()
        if save_path:
            os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
            fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        plt.show() if show_plot else plt.close(fig)

    def plot_universal_conflict(
        self, results: dict, sample_image: Optional[np.ndarray] = None,
        mean: Optional[Sequence[float]] = None, std: Optional[Sequence[float]] = None,
        alpha: float = 0.60, save_path: Optional[str] = None, dpi: int = 300, show_plot: bool = True,
    ) -> None:
        if self.modality != "image":
            raise ValueError("plot_universal_conflict is only for modality='image'.")
        if results.get("global_psi_plus") is None:
            raise ValueError("C_eval is empty; universal attribution is N/A.")
        g_inst = np.asarray(results["global_psi_plus"], dtype=float).reshape(self.grid_rows, self.grid_cols)
        g_med = np.asarray(results["global_mediator_strength"], dtype=float).reshape(self.grid_rows, self.grid_cols)
        pair_df = self.get_pairwise_conflict_df(results)
        n_total, n_conf, d_bar = results["total_instances"], results["all_conflict_count"], results["global_d"]
        conflict_flag = n_conf > 0 and d_bar > self.tau_conf

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
        if sample_image is not None:
            bg_disp = self._denorm_image(sample_image, mean=mean, std=std)
            H, W = bg_disp.shape[:2]
            axes[0].imshow(bg_disp, cmap="gray" if bg_disp.ndim == 2 else None)
        else:
            H, W = self.grid_rows * 32, self.grid_cols * 32
            axes[0].imshow(np.ones((H, W, 3)))
        g_norm = g_inst / g_inst.max() if g_inst.max() > 0 else np.zeros_like(g_inst)
        red_rgba = np.zeros((self.grid_rows, self.grid_cols, 4), dtype=float)
        red_rgba[..., 0] = 1.0
        red_rgba[..., 3] = np.clip(g_norm * alpha, 0.0, alpha)
        axes[0].imshow(red_rgba, extent=(0, W, H, 0), interpolation="nearest")
        axes[0].set_title("Universal Conflict Patches (RED)", color="#b30000", fontweight="bold")
        axes[0].axis("off")

        im_med = axes[1].imshow(g_med, cmap="Blues", interpolation="nearest")
        plt.colorbar(im_med, ax=axes[1], fraction=0.046, pad=0.04)
        axes[1].set_title("Universal Mediator Strength (M)", fontweight="bold")
        axes[1].set_xticks(range(self.grid_cols))
        axes[1].set_yticks(range(self.grid_rows))

        im_pair = axes[2].imshow(pair_df.values, cmap="YlOrRd", vmin=0.0, vmax=1.0)
        axes[2].set_xticks(range(len(pair_df.columns)))
        axes[2].set_yticks(range(len(pair_df.index)))
        axes[2].set_xticklabels(pair_df.columns, rotation=25, ha="right")
        axes[2].set_yticklabels(pair_df.index)
        for r in range(pair_df.shape[0]):
            for c in range(pair_df.shape[1]):
                axes[2].text(c, r, f"{pair_df.values[r, c]:.2f}", ha="center", va="center", fontsize=9)
        plt.colorbar(im_pair, ax=axes[2], fraction=0.046, pad=0.04)
        axes[2].set_title("Global Pairwise Conflict (Delta_ik)", fontweight="bold")

        verdict = (
            f"UNIVERSAL VERDICT: CONFLICT OCCURRING ({n_conf}/{n_total} images, D_bar={d_bar:.3f})"
            if conflict_flag
            else f"UNIVERSAL VERDICT: NO SIGNIFICANT CONFLICT (D_bar={d_bar:.3f})"
        )
        fig.suptitle(verdict, fontsize=13, fontweight="bold", color="#b30000" if conflict_flag else "#2ca02c")
        plt.tight_layout()
        if save_path:
            os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
            fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        plt.show() if show_plot else plt.close(fig)

    def plot_tabular_single_frame(
        self, results: dict, mc_df: Optional[pd.DataFrame] = None, top_n_features: int = 12,
        save_path: Optional[str] = None, dpi: int = 300, show_plot: bool = True,
    ) -> None:
        if results.get("global_psi_plus") is None:
            raise ValueError("Cannot plot attribution frame: C_eval is empty (N/A).")
        attr_df = self.get_attribution_table(results).head(top_n_features)
        pair_df = self.get_pairwise_conflict_df(results)

        fig = plt.figure(figsize=(16, 8.5))
        gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1.0], height_ratios=[1.0, 1.0], wspace=0.28, hspace=0.35)

        ax_attr = fig.add_subplot(gs[:, 0])
        y = np.arange(len(attr_df))
        ax_attr.barh(y, attr_df["Psi_plus"], color="#d62728", alpha=0.82, label="Instigator (Psi_plus)")
        ax_attr.barh(y, -attr_df["M"], color="#1f77b4", alpha=0.82, label="Mediator (-M)")
        ax_attr.scatter(attr_df["Psi_net"], y, color="#111111", zorder=5, s=36, label="Net (Psi_net)")
        ax_attr.axvline(0, color="black", linewidth=0.9)
        ax_attr.set_yticks(y)
        ax_attr.set_yticklabels(attr_df["Feature / Patch"])
        ax_attr.invert_yaxis()
        ax_attr.set_xlabel("Attribution Magnitude")
        ax_attr.set_title(f"Dual-Channel Attribution (R_inst={results['mean_r_inst']:.1f}%, R_med={results['mean_r_med']:.1f}%)", fontweight="bold")
        ax_attr.legend(loc="lower right")

        ax_pair = fig.add_subplot(gs[0, 1])
        im = ax_pair.imshow(pair_df.values, cmap="YlOrRd", vmin=0.0, vmax=1.0)
        ax_pair.set_xticks(range(len(pair_df.columns)))
        ax_pair.set_yticks(range(len(pair_df.index)))
        ax_pair.set_xticklabels(pair_df.columns, rotation=30, ha="right")
        ax_pair.set_yticklabels(pair_df.index)
        for r in range(pair_df.shape[0]):
            for c in range(pair_df.shape[1]):
                ax_pair.text(c, r, f"{pair_df.values[r, c]:.2f}", ha="center", va="center", color="black", fontsize=8)
        plt.colorbar(im, ax=ax_pair, fraction=0.046, pad=0.04)
        ax_pair.set_title("Global Pairwise Conflict (Delta_ik)", fontweight="bold")

        ax_bot = fig.add_subplot(gs[1, 1])
        if mc_df is not None:
            mc_only = mc_df[mc_df["Method"] == "Monte Carlo"]
            ax_bot.plot(mc_only["B"], mc_only["Spearman"], marker="o", color="#2ca02c", label="Spearman rho")
            ax_bot.set_xlabel("Coalitions (B)")
            ax_bot.set_ylabel("Spearman vs Exact")
            ax_bot.set_ylim(-0.1, 1.05)
            ax_bot.set_title("Exact vs. MC Convergence", fontweight="bold")
            ax_bot.legend(loc="lower right")
        else:
            ax_bot.hist(results["scores"], bins=20, color="#4c72b0", alpha=0.78, edgecolor="white")
            ax_bot.axvline(self.tau_conf, color="crimson", linestyle="--", linewidth=1.5, label="tau_conf")
            ax_bot.set_xlabel("Normalized Disagreement D_tilde(x)")
            ax_bot.set_ylabel("Count")
            ax_bot.set_title(f"Conflict Gate (D_bar={results['global_d']:.3f})", fontweight="bold")
            ax_bot.legend(loc="upper right")

        fig.suptitle(f"SHILA Tabular Summary — {self.sampling_strategy} (L={self.L}, C={self.C})", fontsize=13, fontweight="bold", y=0.98)
        if save_path:
            os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
            fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        plt.show() if show_plot else plt.close(fig)
