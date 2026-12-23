"""
SHILA Explainer (Unified, User-Friendly: Tabular & Image)
=========================================================
SHILA (Stage 1: Probability-Free Conflict Detection, Stage 2: Dual-Channel
Banzhaf Attribution) — model-agnostic explainer for any number of black-box
binary or multiclass classifiers (C >= 2) on both Tabular and Image data.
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
    Unified SHILA Explainer supporting:
      - Tabular data: X of shape (n_samples, d)
      - Image data:   X of shape (n_samples, H, W) or (n_samples, H, W, C_img)
    """

    def __init__(
        self,
        models: Dict[str, Callable[[np.ndarray], np.ndarray]],
        background_data: Optional[np.ndarray] = None,
        modality: Literal["tabular", "image"] = "tabular",
        sampling_strategy: Literal["interventional", "conditional_gaussian"] = "interventional",
        n_bg_samples: int = 10,
        tau_conf: float = 0.0,
        tau_global: Optional[float] = None,
        method: Literal["auto", "exact", "monte_carlo"] = "auto",
        n_classes: int = 2,
        exact_threshold_d: Optional[int] = 6,
        n_coalitions: Optional[int] = 200,
        feature_names: Optional[List[str]] = None,
        patch_grid: Tuple[int, int] = (4, 4),
        image_masking: Literal["mean", "zero", "background"] = "mean",
        gaussian_reg: float = 1e-6,
        random_state: Optional[int] = 42,
    ):
        if len(models) < 2:
            raise ValueError("At least 2 models (K >= 2) are required.")
        if n_classes < 2:
            raise ValueError("At least 2 classes (C >= 2) are required.")
        if not (0.0 <= tau_conf < 1.0):
            raise ValueError("tau_conf must be in [0, 1).")
        if tau_global is not None and not (0.0 <= tau_global < 1.0):
            raise ValueError("tau_global must be in [0, 1) when provided.")
        if modality not in ("tabular", "image"):
            raise ValueError("modality must be 'tabular' or 'image'.")
        if method not in ("auto", "exact", "monte_carlo"):
            raise ValueError("method must be 'auto', 'exact', or 'monte_carlo'.")
        if method == "auto" and exact_threshold_d is None:
            raise ValueError("exact_threshold_d must be provided when method='auto'.")
        if method in ("monte_carlo", "auto") and n_coalitions is None:
            raise ValueError(
                "n_coalitions must be provided when method is 'monte_carlo' or 'auto'."
            )

        self.model_names = list(models.keys())
        self.models = list(models.values())
        self.K = len(self.models)
        self.C = int(n_classes)
        self.modality = modality

        self.sampling_strategy = sampling_strategy
        self.n_bg_samples = n_bg_samples
        self.tau_conf = tau_conf
        self.tau_global = tau_global
        self.method = method
        self.exact_threshold_d = exact_threshold_d
        self.n_coalitions = n_coalitions
        self.patch_grid = patch_grid
        self.image_masking = image_masking
        self.gaussian_reg = gaussian_reg
        self.random_state = random_state
        self.rng = np.random.default_rng(random_state)

        # Generalized closed-form D_max(K, C) for binary and multiclass (Eq. 2)
        q = self.K // self.C
        r = self.K - q * self.C
        self.d_max = 1.0 - (q * (self.C * (q - 1) + 2 * r)) / (self.K * (self.K - 1))

        # Modality-specific setup
        if self.modality == "tabular":
            if background_data is None:
                raise ValueError("background_data is required for tabular modality.")
            self.bg_data = np.asarray(background_data, dtype=float)
            self.d = self.bg_data.shape[1]
            self.feature_names = (
                feature_names
                if feature_names is not None
                else [f"Feature {i}" for i in range(self.d)]
            )
            self._init_gaussian_params()
        else:
            self.grid_rows, self.grid_cols = patch_grid
            self.d = self.grid_rows * self.grid_cols
            self.bg_data = (
                np.asarray(background_data, dtype=float)
                if background_data is not None
                else None
            )
            if self.image_masking == "background" and self.bg_data is None:
                raise ValueError(
                    "background_data must be provided when image_masking='background'."
                )
            self.feature_names = (
                feature_names
                if feature_names is not None
                else [
                    f"Patch ({r},{c})"
                    for r in range(self.grid_rows)
                    for c in range(self.grid_cols)
                ]
            )

    def _init_gaussian_params(self):
        if self.modality == "tabular" and self.sampling_strategy == "conditional_gaussian":
            self.mu = np.mean(self.bg_data, axis=0)
            self.sigma = np.cov(self.bg_data, rowvar=False)
            if self.d == 1:
                self.sigma = np.array([[float(self.sigma)]])
            self.sigma = self.sigma + self.gaussian_reg * np.eye(self.d)

    # ------------------------------------------------------------------
    # Stage 1: Probability-Free Conflict Detection (Binary & Multiclass)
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

        # Indicator I[y_i != y_j] (identical to XOR when C = 2)
        conflict_matrices = (preds[:, :, None] != preds[:, None, :]).astype(int)

        iu = np.triu_indices(self.K, k=1)
        d_raw = conflict_matrices[:, iu[0], iu[1]].sum(axis=1) / n_pairs
        d_tilde = np.clip(d_raw / self.d_max, 0.0, 1.0)

        if return_matrices:
            return d_tilde, conflict_matrices
        return d_tilde, None

    def detect_conflicts(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        scores, _ = self.compute_conflict_scores(X)
        conflict_indices = np.where(scores > self.tau_conf)[0]
        return conflict_indices, scores

    # ------------------------------------------------------------------
    # Background Sampling & Image Patch Masking
    # ------------------------------------------------------------------
    def _get_patch_slices(self, H: int, W: int) -> List[Tuple[slice, slice]]:
        r_edges = np.linspace(0, H, self.grid_rows + 1, dtype=int)
        c_edges = np.linspace(0, W, self.grid_cols + 1, dtype=int)
        return [
            (slice(r_edges[r], r_edges[r + 1]), slice(c_edges[c], c_edges[c + 1]))
            for r in range(self.grid_rows)
            for c in range(self.grid_cols)
        ]

    def _sample_image_hybrids(
        self, x: np.ndarray, coalition_mask: np.ndarray, n_samples: int
    ) -> np.ndarray:
        H, W = x.shape[:2]
        slices = self._get_patch_slices(H, W)
        unobs_idx = np.where(~coalition_mask)[0]

        if len(unobs_idx) == 0:
            return np.repeat(x[None, ...], n_samples, axis=0)

        if self.image_masking in ("mean", "zero"):
            hybrid = x.copy().astype(float)
            fill_val = 0.0 if self.image_masking == "zero" else np.mean(x, axis=(0, 1))
            for idx in unobs_idx:
                rs, cs = slices[idx]
                hybrid[rs, cs] = fill_val
            return hybrid[None, ...]

        if self.image_masking == "background":
            hybrids = np.repeat(x[None, ...], n_samples, axis=0).astype(float)
            bg_indices = self.rng.integers(0, len(self.bg_data), size=n_samples)
            for b_i, bg_idx in enumerate(bg_indices):
                bg_img = self.bg_data[bg_idx]
                for idx in unobs_idx:
                    rs, cs = slices[idx]
                    hybrids[b_i, rs, cs] = bg_img[rs, cs]
            return hybrids

        raise ValueError(f"Unknown image_masking strategy: {self.image_masking}")

    def _sample_hybrids(
        self, x: np.ndarray, coalition_mask: np.ndarray, n_samples: int
    ) -> np.ndarray:
        if self.modality == "image":
            return self._sample_image_hybrids(x, coalition_mask, n_samples)

        obs_idx = np.where(coalition_mask)[0]
        unobs_idx = np.where(~coalition_mask)[0]

        hybrids = np.tile(x, (n_samples, 1)).astype(float)
        if len(unobs_idx) == 0:
            return hybrids

        if self.sampling_strategy == "interventional":
            m = self.bg_data.shape[0]
            for j in unobs_idx:
                row_idx = self.rng.integers(0, m, size=n_samples)
                hybrids[:, j] = self.bg_data[row_idx, j]

        elif self.sampling_strategy == "conditional_gaussian":
            if len(obs_idx) == 0:
                mu_cond = self.mu[unobs_idx]
                sigma_cond = self.sigma[np.ix_(unobs_idx, unobs_idx)]
            else:
                mu_s, mu_u = self.mu[obs_idx], self.mu[unobs_idx]
                sig_ss = self.sigma[np.ix_(obs_idx, obs_idx)]
                sig_uu = self.sigma[np.ix_(unobs_idx, unobs_idx)]
                sig_us = self.sigma[np.ix_(unobs_idx, obs_idx)]
                sig_ss_inv = np.linalg.pinv(sig_ss)

                mu_cond = mu_u + sig_us @ sig_ss_inv @ (x[obs_idx] - mu_s)
                sigma_cond = sig_uu - sig_us @ sig_ss_inv @ sig_us.T
                sigma_cond = (
                    0.5 * (sigma_cond + sigma_cond.T)
                    + self.gaussian_reg * np.eye(len(unobs_idx))
                )

            hybrids[:, unobs_idx] = self.rng.multivariate_normal(
                mu_cond, sigma_cond, size=n_samples
            )
        else:
            raise ValueError(f"Unknown sampling_strategy: {self.sampling_strategy}")

        return hybrids

    def _batched_value_function(
        self, x: np.ndarray, masks: Sequence[np.ndarray]
    ) -> np.ndarray:
        if len(masks) == 0:
            return np.array([])

        effective_n = (
            1
            if (self.modality == "image" and self.image_masking in ("mean", "zero"))
            else self.n_bg_samples
        )
        chunks = [self._sample_hybrids(x, m, effective_n) for m in masks]
        all_hybrids = np.concatenate(chunks, axis=0)
        scores, _ = self.compute_conflict_scores(all_hybrids)
        return scores.reshape(len(masks), effective_n).mean(axis=1)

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

        out = {
            "psi_plus": psi_plus,
            "psi_minus": psi_minus,
            "mediator_strength": -psi_minus,
            "psi_net": psi_plus + psi_minus,
            "method_used": "exact" if use_exact else "monte_carlo",
        }
        if self.modality == "image":
            out["heatmap_instigator"] = psi_plus.reshape(self.grid_rows, self.grid_cols)
            out["heatmap_mediator"] = (-psi_minus).reshape(self.grid_rows, self.grid_cols)
            out["heatmap_net"] = (psi_plus + psi_minus).reshape(self.grid_rows, self.grid_cols)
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
        scores, conflict_matrices = self.compute_conflict_scores(
            X_test, return_matrices=True
        )
        conflict_idx = np.where(scores > self.tau_conf)[0]
        global_d = float(np.mean(scores))
        elevated_global_conflict = (
            bool(global_d > self.tau_global) if self.tau_global is not None else None
        )

        if max_instances is not None and len(conflict_idx) > max_instances:
            explain_idx = conflict_idx[:max_instances]
        else:
            explain_idx = conflict_idx

        if len(explain_idx) == 0:
            return {
                "global_d": global_d,
                "elevated_global_conflict": elevated_global_conflict,
                "conflict_indices": conflict_idx,
                "all_conflict_count": 0,
                "total_instances": len(X_test),
                "scores": scores,
                "conflict_matrices": conflict_matrices,
                "global_psi_plus": np.zeros(self.d),
                "global_mediator_strength": np.zeros(self.d),
                "local_explanations": {},
                "r_inst_list": [],
                "r_med_list": [],
                "runtime_sec": float(time.time() - t0),
                "X_test": X_test,
            }

        local_exps, psi_plus_all, psi_minus_all = {}, [], []
        r_inst_list, r_med_list = [], []
        k_val = min(top_k_validate, self.d)

        for idx in explain_idx:
            exp = self.explain_instance(X_test[idx])
            local_exps[int(idx)] = exp
            psi_plus_all.append(exp["psi_plus"])
            psi_minus_all.append(exp["psi_minus"])

            top_inst = np.argsort(exp["psi_plus"])[-k_val:]
            top_med = np.argsort(exp["mediator_strength"])[-k_val:]
            r_i, r_m = self.perturbation_validation(X_test[idx], top_inst, top_med)
            r_inst_list.append(r_i)
            r_med_list.append(r_m)

        return {
            "global_d": global_d,
            "elevated_global_conflict": elevated_global_conflict,
            "conflict_indices": explain_idx,
            "all_conflict_count": len(conflict_idx),
            "total_instances": len(X_test),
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

        mask_inst = np.ones(self.d, dtype=bool)
        mask_inst[list(top_k_instigators)] = False
        mask_med = np.ones(self.d, dtype=bool)
        mask_med[list(top_k_mediators)] = False

        e_inst, e_med = self._batched_value_function(x, [mask_inst, mask_med])
        r_inst = ((d_orig - e_inst) / d_orig) * 100.0
        r_med = ((e_med - d_orig) / d_orig) * 100.0
        return float(r_inst), float(r_med)

    # ------------------------------------------------------------------
    # Result Matrices & Summary Tables
    # ------------------------------------------------------------------
    def get_result_matrix(self, results: dict) -> pd.DataFrame:
        total = results.get("total_instances", len(results["scores"]))
        all_c = results["all_conflict_count"]
        c_rate = (all_c / total * 100.0) if total > 0 else 0.0
        m_inst = float(np.mean(results["r_inst_list"])) if results["r_inst_list"] else 0.0
        m_med = float(np.mean(results["r_med_list"])) if results["r_med_list"] else 0.0
        rt = results.get("runtime_sec", 0.0)
        global_d = results["global_d"]
        elevated = results.get("elevated_global_conflict")

        metrics = [
            "Modality",
            "Number of Classes (C)",
            "Max Pairwise Disagreement D_max(K, C)",
            "Global Disagreement Rate (D̄)",
            "Total Test Instances",
            "Conflicted Instances (|C|)",
            "Conflict Rate (%)",
            "Mean Instigator Faithfulness (R_inst %)",
            "Mean Mediator Faithfulness (R_med %)",
            "Sampling / Masking Strategy",
            "Total Runtime (sec)",
        ]
        values = [
            self.modality,
            self.C,
            round(self.d_max, 4),
            round(global_d, 4),
            total,
            all_c,
            round(c_rate, 2),
            round(m_inst, 2),
            round(m_med, 2),
            self.sampling_strategy if self.modality == "tabular" else self.image_masking,
            round(rt, 3),
        ]

        if elevated is not None:
            metrics.insert(4, f"Elevated Global Conflict (D̄ > {self.tau_global})")
            values.insert(4, elevated)

        return pd.DataFrame({"Metric": metrics, "Value": values})

    def get_attribution_table(self, results: dict) -> pd.DataFrame:
        psi_p = results["global_psi_plus"]
        med_s = results["global_mediator_strength"]
        psi_net = psi_p - med_s

        roles = []
        for p, m in zip(psi_p, med_s):
            if np.isclose(p, m):
                roles.append("Neutral")
            elif p > m:
                roles.append("Instigator")
            else:
                roles.append("Mediator")

        df = pd.DataFrame({
            "Feature / Patch": self.feature_names,
            "Global_Instigator (Ψ+)": np.round(psi_p, 4),
            "Global_Mediator (M)": np.round(med_s, 4),
            "Net_Score (Ψ_net)": np.round(psi_net, 4),
            "Dominant_Role": roles,
        })
        return df.sort_values(by="Net_Score (Ψ_net)", ascending=False).reset_index(drop=True)

    def get_pairwise_conflict_df(self, results: dict) -> pd.DataFrame:
        mat = results["conflict_matrices"].mean(axis=0)
        return pd.DataFrame(np.round(mat, 4), index=self.model_names, columns=self.model_names)

    # ------------------------------------------------------------------
    # Ablation & Comparison Helpers
    # ------------------------------------------------------------------
    def compare_sampling_strategies(
        self,
        X_test: np.ndarray,
        max_instances: Optional[int] = None,
        top_k_validate: int = 2,
    ) -> pd.DataFrame:
        if self.modality != "tabular":
            raise ValueError("compare_sampling_strategies is for tabular modality only.")
        orig_strategy = self.sampling_strategy
        rows = []
        for strat in ["interventional", "conditional_gaussian"]:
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
        exact_exp = self.explain_instance(x)
        exact_time = time.time() - t0
        exact_net = exact_exp["psi_net"]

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
            mc_exp = self.explain_instance(x)
            mc_time = time.time() - t0
            mc_net = mc_exp["psi_net"]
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

    def sensitivity_analysis_tau(
        self,
        X_test: np.ndarray,
        tau_values: Sequence[float] = (0.0, 0.2, 0.4, 0.6),
        max_instances: Optional[int] = None,
        top_k_validate: int = 2,
    ) -> pd.DataFrame:
        orig_tau = self.tau_conf
        rows = []
        for tau in tau_values:
            self.tau_conf = tau
            res = self.explain_dataset(X_test, max_instances=max_instances, top_k_validate=top_k_validate)
            c_rate = (res["all_conflict_count"] / len(X_test)) * 100.0
            rows.append({
                "tau_conf": tau,
                "Conflicts (|C|)": res["all_conflict_count"],
                "Conflict Rate (%)": round(c_rate, 2),
                "R_inst (%)": round(float(np.mean(res["r_inst_list"])), 2) if res["r_inst_list"] else 0.0,
                "R_med (%)": round(float(np.mean(res["r_med_list"])), 2) if res["r_med_list"] else 0.0,
            })
        self.tau_conf = orig_tau
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Image Visualization (Single & Batch Saving with Custom Captions)
    # ------------------------------------------------------------------
    def plot_image_conflict(
        self,
        image: np.ndarray,
        explanation: dict,
        alpha: float = 0.55,
        titles: Optional[List[str]] = None,
        caption: Optional[str] = None,
        save_path: Optional[str] = None,
        dpi: int = 300,
        show_plot: bool = True,
    ):
        """
        Overlays SHILA patch-level heatmaps (Instigator, Mediator, Net)
        on top of the original image with customizable titles and caption.
        """
        if self.modality != "image":
            raise ValueError("plot_image_conflict is only available for modality='image'.")

        img = np.asarray(image, dtype=float)
        img_disp = img / 255.0 if img.max() > 1.0 else img
        H, W = img_disp.shape[:2]
        cmap_img = "gray" if img_disp.ndim == 2 else None

        r_rep = max(1, H // self.grid_rows)
        c_rep = max(1, W // self.grid_cols)

        def _upsample(hmap):
            up = np.kron(hmap, np.ones((r_rep, c_rep)))
            return up[:H, :W]

        h_inst = _upsample(explanation["heatmap_instigator"])
        h_med = _upsample(explanation["heatmap_mediator"])
        h_net = _upsample(explanation["heatmap_net"])

        fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))
        default_titles = [
            "Original Image",
            "Instigator Patches (ψ+)",
            "Mediator Patches (M)",
            "Net Conflict Map (ψ_net)",
        ]
        plot_titles = titles if (titles is not None and len(titles) == 4) else default_titles
        maps = [None, h_inst, h_med, h_net]
        cmaps = [None, "Reds", "Blues", "coolwarm"]

        for ax, title, hmap, cm in zip(axes, plot_titles, maps, cmaps):
            ax.imshow(img_disp, cmap=cmap_img)
            if hmap is not None:
                im = ax.imshow(hmap, cmap=cm, alpha=alpha, extent=(0, W, H, 0))
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            ax.set_title(title, fontweight="bold")
            ax.axis("off")

        if caption:
            fig.suptitle(caption, fontsize=13, fontweight="bold", y=1.02)

        plt.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        if show_plot:
            plt.show()
        else:
            plt.close(fig)

    def save_all_image_conflicts(
        self,
        results: dict,
        save_dir: str = "conflict_maps",
        prefix: str = "conflict_img",
        titles: Optional[List[str]] = None,
        caption_template: str = "Sample #{idx} | Normalized Disagreement D̃ = {score:.3f}",
        alpha: float = 0.55,
        file_format: str = "png",
        dpi: int = 300,
    ) -> List[str]:
        """
        Batch-saves conflict heatmaps for ALL conflicted images in `results`.
        Returns a list of saved file paths.
        """
        if self.modality != "image":
            raise ValueError("save_all_image_conflicts is only available for modality='image'.")

        os.makedirs(save_dir, exist_ok=True)
        saved_files = []
        X_test = results["X_test"]
        scores = results["scores"]

        for idx in results["conflict_indices"]:
            idx_int = int(idx)
            exp = results["local_explanations"][idx_int]
            caption = caption_template.format(idx=idx_int, score=float(scores[idx_int]))
            out_path = os.path.join(save_dir, f"{prefix}_{idx_int}.{file_format}")
            self.plot_image_conflict(
                X_test[idx_int],
                exp,
                alpha=alpha,
                titles=titles,
                caption=caption,
                save_path=out_path,
                dpi=dpi,
                show_plot=False,
            )
            saved_files.append(out_path)

        print(f"Saved {len(saved_files)} image conflict heatmap(s) to '{save_dir}/'")
        return saved_files

    # ------------------------------------------------------------------
    # Visualization: Combined 6-Panel Dashboard (Tabular & Image)
    # ------------------------------------------------------------------
    def _apply_font_settings(
        self,
        font_family: str,
        title_fontsize: int,
        label_fontsize: int,
        tick_fontsize: int,
        legend_fontsize: int,
    ):
        plt.rcParams.update({
            "font.family": font_family,
            "axes.titlesize": title_fontsize,
            "axes.labelsize": label_fontsize,
            "xtick.labelsize": tick_fontsize,
            "ytick.labelsize": tick_fontsize,
            "legend.fontsize": legend_fontsize,
        })

    def plot_dashboard(
        self,
        results: dict,
        instance_idx: Optional[int] = None,
        save_path: Optional[str] = None,
        save_dir: Optional[str] = None,
        save_individual: bool = False,
        file_format: str = "png",
        dpi: int = 300,
        font_family: str = "sans-serif",
        title_fontsize: int = 12,
        label_fontsize: int = 10,
        tick_fontsize: int = 9,
        legend_fontsize: int = 9,
        text_fontsize: int = 8.5,
        show_plot: bool = True,
    ):
        c_idx = results["conflict_indices"]
        if len(c_idx) == 0:
            print("No conflicted instances found; no plot created.")
            return

        if instance_idx is None or instance_idx not in results["local_explanations"]:
            instance_idx = int(c_idx[0])

        self._apply_font_settings(
            font_family=font_family,
            title_fontsize=title_fontsize,
            label_fontsize=label_fontsize,
            tick_fontsize=tick_fontsize,
            legend_fontsize=legend_fontsize,
        )

        if save_dir and save_individual:
            os.makedirs(save_dir, exist_ok=True)

        def _draw_panel(ax, panel_name: str):
            K = self.K
            y = np.arange(self.d)

            if panel_name == "conflict_matrix":
                mat = results["conflict_matrices"].mean(axis=0)
                im = ax.imshow(mat, cmap="Reds", vmin=0, vmax=1)
                ax.set_xticks(range(K))
                ax.set_yticks(range(K))
                ax.set_xticklabels(self.model_names, rotation=20, ha="right")
                ax.set_yticklabels(self.model_names)
                for i in range(K):
                    for j in range(K):
                        ax.text(
                            j, i, f"{mat[i, j]:.2f}",
                            ha="center", va="center",
                            color="white" if mat[i, j] > 0.55 else "black",
                            fontsize=text_fontsize, fontweight="bold",
                        )
                label_str = "XOR Disagreement" if self.C == 2 else "Pairwise Disagreement"
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=label_str)
                ax.set_title("Average Pairwise Conflict Matrix", fontweight="bold")

            elif panel_name == "global_dual_channel":
                psi_p = results["global_psi_plus"]
                med_s = results["global_mediator_strength"]
                order = np.argsort(psi_p + med_s)
                ax.barh(y, psi_p[order], color="#d62728", alpha=0.88, label="Instigator (Ψ+)")
                ax.barh(y, -med_s[order], color="#1f77b4", alpha=0.88, label="Mediator (-M)")
                ax.axvline(0, color="black", linewidth=1)
                ax.set_yticks(y)
                ax.set_yticklabels([self.feature_names[i] for i in order])
                ax.set_xlabel("Attribution Strength")
                ax.set_title("Global Dual-Channel Attribution", fontweight="bold")
                ax.legend(loc="lower right")
                ax.grid(axis="x", linestyle="--", alpha=0.4)

            elif panel_name == "beeswarm":
                net_matrix = np.array(
                    [results["local_explanations"][int(i)]["psi_net"] for i in c_idx]
                )
                order_b = np.argsort(np.mean(np.abs(net_matrix), axis=0))
                rng = np.random.default_rng(0)
                if self.modality == "tabular":
                    X_test = results["X_test"]
                    sc = None
                    for rank, f_idx in enumerate(order_b):
                        vals = net_matrix[:, f_idx]
                        f_vals = X_test[c_idx, f_idx]
                        f_norm = (f_vals - f_vals.min()) / (np.ptp(f_vals) + 1e-8)
                        y_jit = rank + rng.uniform(-0.22, 0.22, size=len(vals))
                        sc = ax.scatter(
                            vals, y_jit, c=f_norm, cmap="coolwarm",
                            s=36, alpha=0.85, edgecolors="k", linewidths=0.3,
                        )
                    plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label="Feature Value")
                else:
                    for rank, f_idx in enumerate(order_b):
                        vals = net_matrix[:, f_idx]
                        y_jit = rank + rng.uniform(-0.22, 0.22, size=len(vals))
                        ax.scatter(
                            vals, y_jit, c=vals, cmap="coolwarm",
                            s=36, alpha=0.85, edgecolors="k", linewidths=0.3,
                        )
                ax.axvline(0, color="black", linestyle="--", linewidth=1)
                ax.set_yticks(range(self.d))
                ax.set_yticklabels([self.feature_names[i] for i in order_b])
                ax.set_xlabel("ψ_net (Right ↑ conflict, Left ↓ conflict)")
                ax.set_title("SHILA Summary (Beeswarm-style)", fontweight="bold")

            elif panel_name == "disagreement_dist":
                global_d = results["global_d"]
                ax.hist(
                    results["scores"], bins=np.linspace(0, 1, 11),
                    color="#6c757d", edgecolor="black", alpha=0.8
                )
                ax.axvline(
                    self.tau_conf, color="#d62728", linestyle="--", linewidth=2,
                    label=f"τ_conf = {self.tau_conf}"
                )
                ax.axvline(
                    global_d, color="#1f77b4", linestyle="-.", linewidth=2,
                    label=f"D̄ = {global_d:.3f}"
                )
                ax.set_xlabel("Normalized Disagreement (D̃)")
                ax.set_ylabel("Count")
                ax.set_title("Ensemble Disagreement Distribution", fontweight="bold")
                ax.legend()
                ax.grid(axis="y", linestyle="--", alpha=0.4)

            elif panel_name == "local_drivers":
                psi_net = results["local_explanations"][instance_idx]["psi_net"]
                order_l = np.argsort(np.abs(psi_net))
                colors_l = ["#d62728" if v >= 0 else "#1f77b4" for v in psi_net[order_l]]
                bars = ax.barh(y, psi_net[order_l], color=colors_l, alpha=0.9)
                for bar, val in zip(bars, psi_net[order_l]):
                    ax.text(
                        val + (0.002 if val >= 0 else -0.002),
                        bar.get_y() + bar.get_height() / 2,
                        f"{val:+.3f}", va="center",
                        ha="left" if val >= 0 else "right",
                        fontsize=text_fontsize, fontweight="bold",
                    )
                ax.axvline(0, color="black", linewidth=1)
                ax.set_yticks(y)
                ax.set_yticklabels([self.feature_names[i] for i in order_l])
                ax.set_xlabel("ψ_net = ψ+ - M")
                ax.set_title(f"Local Drivers (Instance {instance_idx})", fontweight="bold")
                ax.grid(axis="x", linestyle="--", alpha=0.4)

            elif panel_name == "perturbation_validation":
                m_inst = float(np.mean(results["r_inst_list"])) if results["r_inst_list"] else 0.0
                m_med = float(np.mean(results["r_med_list"])) if results["r_med_list"] else 0.0
                vals_v = [m_inst, m_med]
                cols_v = [
                    "#2ca02c" if m_inst > 0 else "#d62728",
                    "#1f77b4" if m_med > 0 else "#ff7f0e",
                ]
                bars_v = ax.bar(
                    ["R_inst\n(Remove Instigators)", "R_med\n(Remove Mediators)"],
                    vals_v, color=cols_v, width=0.5, edgecolor="black",
                )
                ax.axhline(0, color="black", linewidth=1)
                for bar, val in zip(bars_v, vals_v):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        val + (1.5 if val >= 0 else -1.5),
                        f"{val:.1f}%", ha="center",
                        va="bottom" if val >= 0 else "top",
                        fontsize=text_fontsize, fontweight="bold",
                    )
                ax.set_ylabel("Relative Disagreement Change (%)")
                ax.set_title("Average Perturbation Faithfulness", fontweight="bold")
                ax.grid(axis="y", linestyle="--", alpha=0.4)

        panels = [
            "conflict_matrix",
            "global_dual_channel",
            "beeswarm",
            "disagreement_dist",
            "local_drivers",
            "perturbation_validation",
        ]

        if save_individual and save_dir:
            for p_name in panels:
                fig_ind, ax_ind = plt.subplots(figsize=(6.5, 4.8))
                _draw_panel(ax_ind, p_name)
                plt.tight_layout()
                out_file = os.path.join(save_dir, f"{p_name}.{file_format}")
                fig_ind.savefig(out_file, dpi=dpi, bbox_inches="tight")
                plt.close(fig_ind)
            print(f"All 6 individual figures saved to '{save_dir}/'")

        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        for ax, p_name in zip(axes.ravel(), panels):
            _draw_panel(ax, p_name)

        plt.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        if show_plot:
            plt.show()
        else:
            plt.close(fig)
