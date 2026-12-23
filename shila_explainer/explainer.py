"""
SHILA Explainer (Theory-Aligned: Tabular & Image)
================================================
Implements the SHILA framework directly from the Methodology section:
  - Stage 1: Probability-free conflict detection D(x), D_max(K, C), D_tilde(x),
             gating C = {x : D_tilde(x) > tau_conf}, global D_bar, pairwise Delta_bar.
  - Stage 2: Dual-channel Banzhaf attribution (psi+, psi-, M, psi_net) via exact
             enumeration or Monte Carlo sampling.
  - Sampling: 'interventional' and 'conditional_gaussian' for BOTH tabular
              (features) and image (grid patches) modalities.
  - Validation: R_inst and R_med perturbation faithfulness metrics.
"""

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
    """
    Theory-aligned SHILA explainer for tabular and image modalities.

    Parameters
    ----------
    models : dict[str, callable]
        Mapping of model name -> hard-label prediction callable returning shape (n,).
    background_data : np.ndarray
        Reference/background dataset:
          - tabular: (n_bg, d)
          - image:   (n_bg, H, W) or (n_bg, H, W, C_img)
    modality : {'tabular', 'image'}
        Data modality.
    sampling_strategy : {'interventional', 'conditional_gaussian'}
        Background sampling strategy used in v_x(S) for both tabular and image.
    n_bg_samples : int
        Number of background draws used to approximate E[D_tilde(x_S, z_{N\\S})].
    tau_conf : float
        Instance-level conflict gate threshold in [0, 1).
    method : {'auto', 'exact', 'monte_carlo'}
        Banzhaf computation method.
    n_classes : int
        Total number of classes C >= 2.
    exact_threshold_d : int or None
        Use exact enumeration when d <= exact_threshold_d (for method='auto').
    n_coalitions : int or None
        Number of Monte Carlo coalitions B per attribute.
    patch_grid : tuple[int, int]
        (grid_rows, grid_cols) for image modality; d = grid_rows * grid_cols.
    gaussian_reg : float
        Diagonal regularization added to covariance matrices.
    random_state : int or None
        Seed for reproducibility.
    """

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
        random_state: Optional[int] = 42,
    ):
        if len(models) < 2:
            raise ValueError("At least 2 models (K >= 2) are required.")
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
        if method in ("monte_carlo", "auto") and n_coalitions is None:
            raise ValueError("n_coalitions must be provided when method is 'monte_carlo' or 'auto'.")
        if background_data is None or len(background_data) == 0:
            raise ValueError("background_data must be a non-empty array.")
        if n_bg_samples < 1:
            raise ValueError("n_bg_samples must be >= 1.")

        self.model_names = list(models.keys())
        self.models = list(models.values())
        self.K = len(self.models)
        self.C = int(n_classes)
        self.modality = modality
        self.sampling_strategy = sampling_strategy
        self.n_bg_samples = int(n_bg_samples)
        self.tau_conf = float(tau_conf)
        self.method = method
        self.exact_threshold_d = exact_threshold_d
        self.n_coalitions = n_coalitions
        self.patch_grid = tuple(patch_grid)
        self.gaussian_reg = float(gaussian_reg)
        self.random_state = random_state
        self.rng = np.random.default_rng(random_state)

        # Eq. (3): D_max(K, C)
        q = self.K // self.C
        r = self.K - q * self.C
        denom_pairs = self.K * (self.K - 1)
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
            if self.bg_raw.ndim < 3:
                raise ValueError("Image background_data must have shape (n_bg, H, W[, C]).")
            self.grid_rows, self.grid_cols = self.patch_grid
            self.d = self.grid_rows * self.grid_cols
            self.feature_names = (
                list(feature_names)
                if feature_names is not None
                else [
                    f"Patch ({r},{c})"
                    for r in range(self.grid_rows)
                    for c in range(self.grid_cols)
                ]
            )
            H, W = self.bg_raw.shape[1], self.bg_raw.shape[2]
            self._bg_slices = self._get_patch_slices(H, W)
            self.bg_rep = self._images_to_patch_vectors(self.bg_raw, self._bg_slices)

        self._init_gaussian_params()

    def _init_gaussian_params(self) -> None:
        if self.sampling_strategy != "conditional_gaussian":
            self.mu = None
            self.sigma = None
            return

        self.mu = np.mean(self.bg_rep, axis=0)
        if self.bg_rep.shape[0] > 1:
            sigma = np.cov(self.bg_rep, rowvar=False)
            sigma = np.atleast_2d(np.asarray(sigma, dtype=float))
        else:
            sigma = np.zeros((self.d, self.d), dtype=float)
        self.sigma = sigma + self.gaussian_reg * np.eye(self.d)

    # ------------------------------------------------------------------
    # Patch Utilities (Image Modality)
    # ------------------------------------------------------------------
    def _get_patch_slices(self, H: int, W: int) -> List[Tuple[slice, slice]]:
        r_edges = np.linspace(0, H, self.grid_rows + 1, dtype=int)
        c_edges = np.linspace(0, W, self.grid_cols + 1, dtype=int)
        return [
            (slice(r_edges[r], r_edges[r + 1]), slice(c_edges[c], c_edges[c + 1]))
            for r in range(self.grid_rows)
            for c in range(self.grid_cols)
        ]

    def _images_to_patch_vectors(
        self, imgs: np.ndarray, slices: List[Tuple[slice, slice]]
    ) -> np.ndarray:
        """Represent each image as a d-dimensional vector of patch mean intensities."""
        n = imgs.shape[0]
        vecs = np.empty((n, self.d), dtype=float)
        for i in range(n):
            img = imgs[i]
            for p_idx, (rs, cs) in enumerate(slices):
                vecs[i, p_idx] = float(np.mean(img[rs, cs]))
        return vecs

    # ------------------------------------------------------------------
    # Stage 1: Probability-Free Conflict Detection
    # ------------------------------------------------------------------
    def _predict_hard_labels(self, X: np.ndarray) -> np.ndarray:
        if self.modality == "tabular":
            X_batch = np.atleast_2d(X)
        else:
            X_arr = np.asarray(X)
            if X_arr.ndim == 2:
                X_batch = X_arr[None, ...]
            elif X_arr.ndim == 3 and X_arr.shape[-1] in (1, 3, 4):
                X_batch = X_arr[None, ...]
            else:
                X_batch = X_arr

        return np.column_stack(
            [np.asarray(m(X_batch)).astype(int).ravel() for m in self.models]
        )

    def compute_conflict_scores(
        self, X: np.ndarray, return_matrices: bool = False
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        preds = self._predict_hard_labels(X)
        n_pairs = math.comb(self.K, 2)

        # Indicator I[y_i != y_j]
        conflict_matrices = (preds[:, :, None] != preds[:, None, :]).astype(int)
        iu = np.triu_indices(self.K, k=1)
        d_raw = conflict_matrices[:, iu[0], iu[1]].sum(axis=1) / n_pairs

        if self.d_max > 0.0:
            d_tilde = np.clip(d_raw / self.d_max, 0.0, 1.0)
        else:
            d_tilde = np.zeros_like(d_raw, dtype=float)

        if return_matrices:
            return d_tilde, conflict_matrices
        return d_tilde, None

    def detect_conflicts(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        scores, _ = self.compute_conflict_scores(X)
        conflict_indices = np.where(scores > self.tau_conf)[0]
        return conflict_indices, scores

    # ------------------------------------------------------------------
    # Background Sampling (Interventional & Conditional Gaussian)
    # ------------------------------------------------------------------
    def _sample_unobserved_vectors(
        self, x_vec: np.ndarray, coalition_mask: np.ndarray, n_samples: int
    ) -> np.ndarray:
        """
        Returns array of shape (n_samples, d) where observed indices S keep x_vec[S]
        and unobserved indices N \\ S are filled via sampling_strategy.
        """
        obs_idx = np.where(coalition_mask)[0]
        unobs_idx = np.where(~coalition_mask)[0]

        hybrids = np.tile(x_vec, (n_samples, 1)).astype(float)
        if len(unobs_idx) == 0:
            return hybrids

        if self.sampling_strategy == "interventional":
            m = self.bg_rep.shape[0]
            for j in unobs_idx:
                row_idx = self.rng.integers(0, m, size=n_samples)
                hybrids[:, j] = self.bg_rep[row_idx, j]
            return hybrids

        # conditional_gaussian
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
            sigma_cond = (
                0.5 * (sigma_cond + sigma_cond.T)
                + self.gaussian_reg * np.eye(len(unobs_idx))
            )

        hybrids[:, unobs_idx] = self.rng.multivariate_normal(
            mu_cond, sigma_cond, size=n_samples
        )
        return hybrids

    def _sample_hybrids(
        self, x: np.ndarray, coalition_mask: np.ndarray, n_samples: int
    ) -> np.ndarray:
        if self.modality == "tabular":
            x_vec = np.asarray(x, dtype=float).ravel()
            return self._sample_unobserved_vectors(x_vec, coalition_mask, n_samples)

        # Image modality: replace unobserved patches using sampled background images
        img = np.asarray(x, dtype=float)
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
                bg_indices = self.rng.integers(0, m, size=n_samples)
                hybrids[:, rs, cs] = self.bg_raw[bg_indices][:, rs, cs]
            return hybrids

        # conditional_gaussian on patch representations -> scale unobserved patches
        x_vec = self._images_to_patch_vectors(img[None, ...], slices)[0]
        sampled_vecs = self._sample_unobserved_vectors(x_vec, coalition_mask, n_samples)

        for s_i in range(n_samples):
            for idx in unobs_idx:
                rs, cs = slices[idx]
                orig_patch = img[rs, cs]
                orig_mean = float(np.mean(orig_patch))
                target_mean = float(sampled_vecs[s_i, idx])
                hybrids[s_i, rs, cs] = orig_patch + (target_mean - orig_mean)
        return hybrids

    def _batched_value_function(
        self, x: np.ndarray, masks: Sequence[np.ndarray]
    ) -> np.ndarray:
        if len(masks) == 0:
            return np.array([], dtype=float)

        chunks = [self._sample_hybrids(x, m, self.n_bg_samples) for m in masks]
        all_hybrids = np.concatenate(chunks, axis=0)
        scores, _ = self.compute_conflict_scores(all_hybrids)
        return scores.reshape(len(masks), self.n_bg_samples).mean(axis=1)

    # ------------------------------------------------------------------
    # Stage 2: Dual-Channel Banzhaf Attribution
    # ------------------------------------------------------------------
    def explain_instance(self, x: np.ndarray) -> Dict[str, object]:
        x = np.asarray(x, dtype=float)
        if self.modality == "tabular":
            x = x.ravel()

        use_exact = (
            (self.d <= self.exact_threshold_d)
            if self.method == "auto"
            else (self.method == "exact")
        )

        psi_plus = np.zeros(self.d, dtype=float)
        psi_minus = np.zeros(self.d, dtype=float)

        if use_exact:
            all_bits = list(itertools.product([False, True], repeat=self.d))
            all_masks = [np.array(b, dtype=bool) for b in all_bits]
            v_vals = self._batched_value_function(x, all_masks)
            v_cache = dict(zip(all_bits, v_vals))

            denom = 2 ** (self.d - 1)
            for i in range(self.d):
                pos_sum, neg_sum = 0.0, 0.0
                for bits in all_bits:
                    if bits[i]:
                        continue
                    b_with_i = list(bits)
                    b_with_i[i] = True
                    delta_i = v_cache[tuple(b_with_i)] - v_cache[bits]
                    pos_sum += max(0.0, delta_i)
                    neg_sum += min(0.0, delta_i)
                psi_plus[i] = pos_sum / denom
                psi_minus[i] = neg_sum / denom
        else:
            masks_s, masks_si = [], []
            for i in range(self.d):
                for _ in range(self.n_coalitions):
                    ms = self.rng.random(self.d) < 0.5
                    ms[i] = False
                    msi = ms.copy()
                    msi[i] = True
                    masks_s.append(ms)
                    masks_si.append(msi)

            all_v = self._batched_value_function(x, masks_s + masks_si)
            mid = len(masks_s)
            deltas = (all_v[mid:] - all_v[:mid]).reshape(self.d, self.n_coalitions)

            psi_plus = np.mean(np.maximum(0.0, deltas), axis=1)
            psi_minus = np.mean(np.minimum(0.0, deltas), axis=1)

        mediator_strength = -psi_minus
        psi_net = psi_plus - mediator_strength  # equals psi_plus + psi_minus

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

    # ------------------------------------------------------------------
    # Global Aggregation & Perturbation Validation
    # ------------------------------------------------------------------
    def explain_dataset(
        self,
        X_test: np.ndarray,
        max_instances: Optional[int] = None,
        top_k_validate: int = 2,
    ) -> Dict[str, object]:
        t0 = time.time()
        X_test = np.asarray(X_test, dtype=float)
        scores, conflict_matrices = self.compute_conflict_scores(X_test, return_matrices=True)
        conflict_idx = np.where(scores > self.tau_conf)[0]
        global_d = float(np.mean(scores))

        eval_idx = (
            conflict_idx[:max_instances]
            if (max_instances is not None and len(conflict_idx) > max_instances)
            else conflict_idx
        )

        if len(eval_idx) == 0:
            return {
                "global_d": global_d,
                "conflict_indices": conflict_idx,
                "evaluated_indices": eval_idx,
                "all_conflict_count": int(len(conflict_idx)),
                "total_instances": int(len(X_test)),
                "scores": scores,
                "conflict_matrices": conflict_matrices,
                "global_psi_plus": np.zeros(self.d, dtype=float),
                "global_mediator_strength": np.zeros(self.d, dtype=float),
                "local_explanations": {},
                "r_inst_list": [],
                "r_med_list": [],
                "runtime_sec": float(time.time() - t0),
                "X_test": X_test,
            }

        local_exps, psi_plus_all, psi_minus_all = {}, [], []
        r_inst_list, r_med_list = [], []
        k_val = min(top_k_validate, self.d)

        for idx in eval_idx:
            idx_int = int(idx)
            exp = self.explain_instance(X_test[idx_int])
            local_exps[idx_int] = exp
            psi_plus_all.append(exp["psi_plus"])
            psi_minus_all.append(exp["psi_minus"])

            top_inst = np.argsort(exp["psi_plus"])[-k_val:]
            top_med = np.argsort(exp["mediator_strength"])[-k_val:]
            r_i, r_m = self.perturbation_validation(X_test[idx_int], top_inst, top_med)
            r_inst_list.append(r_i)
            r_med_list.append(r_m)

        return {
            "global_d": global_d,
            "conflict_indices": conflict_idx,
            "evaluated_indices": eval_idx,
            "all_conflict_count": int(len(conflict_idx)),
            "total_instances": int(len(X_test)),
            "scores": scores,
            "conflict_matrices": conflict_matrices,
            "global_psi_plus": np.mean(psi_plus_all, axis=0),
            "global_mediator_strength": -np.mean(psi_minus_all, axis=0),
            "local_explanations": local_exps,
            "r_inst_list": r_inst_list,
            "r_med_list": r_med_list,
            "runtime_sec": float(time.time() - t0),
            "X_test": X_test,
        }

    def perturbation_validation(
        self,
        x: np.ndarray,
        top_k_instigators: Sequence[int],
        top_k_mediators: Sequence[int],
    ) -> Tuple[float, float]:
        x = np.asarray(x, dtype=float)
        if self.modality == "tabular":
            x = x.ravel()
            x_single = x.reshape(1, -1)
        else:
            x_single = x[None, ...]

        d_orig = float(self.compute_conflict_scores(x_single)[0][0])
        if d_orig <= 0.0:
            return 0.0, 0.0

        # Masking out T_k+ means T_k+ is unobserved (False), N \ T_k+ is observed (True)
        mask_inst = np.ones(self.d, dtype=bool)
        mask_inst[list(top_k_instigators)] = False
        mask_med = np.ones(self.d, dtype=bool)
        mask_med[list(top_k_mediators)] = False

        e_inst, e_med = self._batched_value_function(x, [mask_inst, mask_med])
        r_inst = ((d_orig - e_inst) / d_orig) * 100.0
        r_med = ((e_med - d_orig) / d_orig) * 100.0
        return float(r_inst), float(r_med)

    # ------------------------------------------------------------------
    # Summary Tables
    # ------------------------------------------------------------------
    def get_result_matrix(self, results: dict) -> pd.DataFrame:
        total = results.get("total_instances", len(results["scores"]))
        all_c = results["all_conflict_count"]
        c_rate = (all_c / total * 100.0) if total > 0 else 0.0
        m_inst = float(np.mean(results["r_inst_list"])) if results["r_inst_list"] else 0.0
        m_med = float(np.mean(results["r_med_list"])) if results["r_med_list"] else 0.0

        return pd.DataFrame({
            "Metric": [
                "Modality",
                "Sampling Strategy",
                "Number of Classes (C)",
                "Max Pairwise Disagreement D_max(K, C)",
                "Global Disagreement Rate (D_bar)",
                "Total Test Instances",
                "Conflicted Instances (|C|)",
                "Evaluated Subset (|E|)",
                "Conflict Rate (%)",
                "Mean Instigator Faithfulness (R_inst %)",
                "Mean Mediator Faithfulness (R_med %)",
                "Total Runtime (sec)",
            ],
            "Value": [
                self.modality,
                self.sampling_strategy,
                self.C,
                round(self.d_max, 4),
                round(results["global_d"], 4),
                total,
                all_c,
                len(results["evaluated_indices"]),
                round(c_rate, 2),
                round(m_inst, 2),
                round(m_med, 2),
                round(results.get("runtime_sec", 0.0), 3),
            ],
        })

    def get_attribution_table(self, results: dict) -> pd.DataFrame:
        psi_p = results["global_psi_plus"]
        med_s = results["global_mediator_strength"]
        psi_net = psi_p - med_s

        roles = [
            "Neutral" if np.isclose(p, m) else ("Instigator" if p > m else "Mediator")
            for p, m in zip(psi_p, med_s)
        ]
        df = pd.DataFrame({
            "Feature / Patch": self.feature_names,
            "Global_Instigator (Psi+)": np.round(psi_p, 4),
            "Global_Mediator (M)": np.round(med_s, 4),
            "Net_Score (Psi_net)": np.round(psi_net, 4),
            "Dominant_Role": roles,
        })
        return df.sort_values(by="Net_Score (Psi_net)", ascending=False).reset_index(drop=True)

    def get_pairwise_conflict_df(self, results: dict) -> pd.DataFrame:
        mat = results["conflict_matrices"].mean(axis=0)
        return pd.DataFrame(np.round(mat, 4), index=self.model_names, columns=self.model_names)

    def compare_sampling_strategies(
        self,
        X_test: np.ndarray,
        max_instances: Optional[int] = None,
        top_k_validate: int = 2,
    ) -> pd.DataFrame:
        orig_strategy = self.sampling_strategy
        rows = []
        for strat in ("interventional", "conditional_gaussian"):
            self.sampling_strategy = strat
            self._init_gaussian_params()
            res = self.explain_dataset(X_test, max_instances=max_instances, top_k_validate=top_k_validate)
            rows.append({
                "Sampling Strategy": strat,
                "R_inst (%)": round(float(np.mean(res["r_inst_list"])), 2) if res["r_inst_list"] else 0.0,
                "R_med (%)": round(float(np.mean(res["r_med_list"])), 2) if res["r_med_list"] else 0.0,
                "Runtime (sec)": round(res["runtime_sec"], 3),
            })
        self.sampling_strategy = orig_strategy
        self._init_gaussian_params()
        return pd.DataFrame(rows)

    def compare_exact_vs_mc(
        self,
        x: np.ndarray,
        coalition_list: Sequence[int] = (50, 100, 200, 500),
    ) -> pd.DataFrame:
        orig_method, orig_b = self.method, self.n_coalitions

        self.method = "exact"
        t0 = time.time()
        exact_net = self.explain_instance(x)["psi_net"]
        exact_time = time.time() - t0

        rows = [{
            "Method": "Exact",
            "Coalitions (B)": 2 ** (self.d - 1),
            "MAE vs Exact": 0.0,
            "Spearman Corr": 1.0,
            "Runtime (sec)": round(exact_time, 4),
        }]

        self.method = "monte_carlo"
        for b in coalition_list:
            self.n_coalitions = b
            t0 = time.time()
            mc_net = self.explain_instance(x)["psi_net"]
            mc_time = time.time() - t0
            mae = float(np.mean(np.abs(exact_net - mc_net)))
            corr = float(spearmanr(exact_net, mc_net).correlation) if np.std(mc_net) > 0 else 0.0
            rows.append({
                "Method": "Monte Carlo",
                "Coalitions (B)": b,
                "MAE vs Exact": round(mae, 4),
                "Spearman Corr": round(corr, 4),
                "Runtime (sec)": round(mc_time, 4),
            })

        self.method, self.n_coalitions = orig_method, orig_b
        return pd.DataFrame(rows)

    def plot_image_conflict(
        self,
        image: np.ndarray,
        explanation: dict,
        alpha: float = 0.55,
        save_path: Optional[str] = None,
        dpi: int = 300,
        show_plot: bool = True,
    ) -> None:
        if self.modality != "image":
            raise ValueError("plot_image_conflict is only available for modality='image'.")

        img = np.asarray(image, dtype=float)
        img_disp = img / 255.0 if img.max() > 1.0 else img
        H, W = img_disp.shape[:2]
        cmap_img = "gray" if img_disp.ndim == 2 else None

        fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
        panels = [
            ("Original", None, None),
            ("Instigator (Psi+)", explanation["heatmap_instigator"], "Reds"),
            ("Mediator (M)", explanation["heatmap_mediator"], "Blues"),
            ("Net (Psi_net)", explanation["heatmap_net"], "coolwarm"),
        ]
        for ax, (title, hmap, cm) in zip(axes, panels):
            ax.imshow(img_disp, cmap=cmap_img)
            if hmap is not None:
                im = ax.imshow(hmap, cmap=cm, alpha=alpha, extent=(0, W, H, 0))
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            ax.set_title(title, fontweight="bold")
            ax.axis("off")

        plt.tight_layout()
        if save_path:
            os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
            fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        if show_plot:
            plt.show()
        else:
            plt.close(fig)
