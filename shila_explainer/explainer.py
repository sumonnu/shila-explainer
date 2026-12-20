"""
SHILA Explainer
===============
SHILA (Stage 1: XOR Conflict Detection, Stage 2: Dual-Channel Banzhaf-XOR
Attribution) — user-controlled, model-agnostic explainer for ANY number of
black-box binary classifiers.
"""

import itertools
import math
from typing import Callable, Dict, List, Literal, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np


class SHILAExplainer:
    """
    SHILA (Stage 1: XOR Conflict Detection, Stage 2: Dual-Channel Banzhaf-XOR
    Attribution). User-controlled, model-agnostic explainer for ANY number of
    black-box binary classifiers.
    """

    def __init__(
        self,
        models: Dict[str, Callable[[np.ndarray], np.ndarray]],
        background_data: np.ndarray,
        sampling_strategy: Literal["interventional", "conditional_gaussian"],
        n_bg_samples: int,
        tau_conf: float,
        method: Literal["auto", "exact", "monte_carlo"],
        exact_threshold_d: Optional[int] = None,
        n_coalitions: Optional[int] = None,
        feature_names: Optional[List[str]] = None,
        gaussian_reg: float = 1e-6,
        random_state: Optional[int] = 42,
    ):
        if len(models) < 2:
            raise ValueError("At least 2 models (K >= 2) are required.")
        if not (0.0 <= tau_conf < 1.0):
            raise ValueError("tau_conf must be in [0, 1).")

        # ইউজার-ডিফাইন্ড প্যারামিটার ভ্যালিডেশন
        if method not in ("auto", "exact", "monte_carlo"):
            raise ValueError("method must be 'auto', 'exact', or 'monte_carlo'.")
        if method == "auto" and exact_threshold_d is None:
            raise ValueError("method='auto' হলে exact_threshold_d অবশ্যই দিতে হবে।")
        if method in ("monte_carlo", "auto") and n_coalitions is None:
            raise ValueError("method='monte_carlo' বা 'auto' হলে n_coalitions অবশ্যই দিতে হবে।")

        self.model_names = list(models.keys())
        self.models = list(models.values())
        self.K = len(self.models)

        self.bg_data = np.asarray(background_data, dtype=float)
        self.d = self.bg_data.shape[1]
        self.feature_names = (
            feature_names
            if feature_names is not None
            else [f"Feature {i}" for i in range(self.d)]
        )

        self.sampling_strategy = sampling_strategy
        self.n_bg_samples = n_bg_samples
        self.tau_conf = tau_conf
        self.method = method
        self.exact_threshold_d = exact_threshold_d
        self.n_coalitions = n_coalitions
        self.gaussian_reg = gaussian_reg
        self.rng = np.random.default_rng(random_state)

        # Eq. (2): Maximum possible pairwise XOR disagreement
        n_pairs = math.comb(self.K, 2)
        self.d_max = ((self.K // 2) * math.ceil(self.K / 2)) / n_pairs

        # Conditional Gaussian parameters (Eqs. 14-16)
        if self.sampling_strategy == "conditional_gaussian":
            self.mu = np.mean(self.bg_data, axis=0)
            self.sigma = np.cov(self.bg_data, rowvar=False)
            if self.d == 1:
                self.sigma = np.array([[float(self.sigma)]])
            self.sigma = self.sigma + self.gaussian_reg * np.eye(self.d)

    # ------------------------------------------------------------------
    # Stage 1: Conflict Detection (Eqs. 1-5)
    # ------------------------------------------------------------------
    def _predict_hard_labels(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X)
        return np.column_stack(
            [np.asarray(m(X)).astype(int).ravel() for m in self.models]
        )

    def compute_conflict_scores(
        self, X: np.ndarray, return_matrices: bool = False
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        preds = self._predict_hard_labels(X)
        n_pairs = math.comb(self.K, 2)
        xor_matrices = np.bitwise_xor(preds[:, :, None], preds[:, None, :])

        iu = np.triu_indices(self.K, k=1)
        d_xor = xor_matrices[:, iu[0], iu[1]].sum(axis=1) / n_pairs
        d_tilde = d_xor / self.d_max

        if return_matrices:
            return d_tilde, xor_matrices
        return d_tilde, None

    def detect_conflicts(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        scores, _ = self.compute_conflict_scores(X)
        conflict_indices = np.where(scores > self.tau_conf)[0]
        return conflict_indices, scores

    # ------------------------------------------------------------------
    # Background Sampling (Section 1.3)
    # ------------------------------------------------------------------
    def _sample_hybrids(
        self, x: np.ndarray, coalition_mask: np.ndarray, n_samples: int
    ) -> np.ndarray:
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
        chunks = [self._sample_hybrids(x, m, self.n_bg_samples) for m in masks]
        all_hybrids = np.vstack(chunks)
        scores, _ = self.compute_conflict_scores(all_hybrids)
        return scores.reshape(len(masks), self.n_bg_samples).mean(axis=1)

    # ------------------------------------------------------------------
    # Stage 2: Dual-Channel Banzhaf-XOR Attribution
    # ------------------------------------------------------------------
    def explain_instance(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        x = np.asarray(x, dtype=float).ravel()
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

        return {
            "psi_plus": psi_plus,
            "psi_minus": psi_minus,
            "mediator_strength": -psi_minus,
            "psi_net": psi_plus + psi_minus,
            "method_used": "exact" if use_exact else "monte_carlo",
        }

    # ------------------------------------------------------------------
    # Global Aggregation & Perturbation Validation (Section 1.6)
    # ------------------------------------------------------------------
    def explain_dataset(
        self,
        X_test: np.ndarray,
        max_instances: Optional[int] = None,
        top_k_validate: int = 2,
    ) -> Dict[str, object]:
        X_test = np.asarray(X_test, dtype=float)
        scores, xor_matrices = self.compute_conflict_scores(
            X_test, return_matrices=True
        )
        conflict_idx = np.where(scores > self.tau_conf)[0]
        global_d_xor = float(np.mean(scores))

        if max_instances is not None and len(conflict_idx) > max_instances:
            explain_idx = conflict_idx[:max_instances]
        else:
            explain_idx = conflict_idx

        if len(explain_idx) == 0:
            return {
                "global_d_xor": global_d_xor,
                "conflict_indices": conflict_idx,
                "all_conflict_count": 0,
                "scores": scores,
                "xor_matrices": xor_matrices,
                "global_psi_plus": np.zeros(self.d),
                "global_mediator_strength": np.zeros(self.d),
                "local_explanations": {},
                "r_inst_list": [],
                "r_med_list": [],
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
            r_i, r_m = self.perturbation_validation(
                X_test[idx], top_inst, top_med
            )
            r_inst_list.append(r_i)
            r_med_list.append(r_m)

        return {
            "global_d_xor": global_d_xor,
            "conflict_indices": explain_idx,
            "all_conflict_count": len(conflict_idx),
            "scores": scores,
            "xor_matrices": xor_matrices,
            "global_psi_plus": np.mean(psi_plus_all, axis=0),
            "global_mediator_strength": -np.mean(psi_minus_all, axis=0),
            "local_explanations": local_exps,
            "r_inst_list": r_inst_list,
            "r_med_list": r_med_list,
            "X_test": X_test,
        }

    def perturbation_validation(
        self,
        x: np.ndarray,
        top_k_instigators: Sequence[int],
        top_k_mediators: Sequence[int],
    ) -> Tuple[float, float]:
        x = np.asarray(x, dtype=float).ravel()
        d_orig = float(self.compute_conflict_scores(x.reshape(1, -1))[0][0])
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
    # Built-in Visualization Dashboard
    # ------------------------------------------------------------------
    def plot_dashboard(
        self,
        results: dict,
        instance_idx: Optional[int] = None,
        save_path: Optional[str] = None,
    ):
        c_idx = results["conflict_indices"]
        if len(c_idx) == 0:
            print("No conflicted instances found; no plot created.")
            return

        if instance_idx is None or instance_idx not in results["local_explanations"]:
            instance_idx = int(c_idx[0])

        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        K = self.K

        # 1. Pairwise Conflict Matrix (Global Average)
        ax = axes[0, 0]
        mat = results["xor_matrices"].mean(axis=0)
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
                    fontweight="bold",
                )
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                     label="XOR Disagreement")
        ax.set_title("Average Pairwise Conflict Matrix",
                     fontsize=11, fontweight="bold")

        # 2. Global Dual-Channel Diverging Bar
        ax = axes[0, 1]
        psi_p = results["global_psi_plus"]
        med_s = results["global_mediator_strength"]
        order = np.argsort(psi_p + med_s)
        y = np.arange(self.d)
        ax.barh(y, psi_p[order], color="#d62728", alpha=0.88,
                label="Instigator (Ψ+)")
        ax.barh(y, -med_s[order], color="#1f77b4", alpha=0.88,
                label="Mediator (-M)")
        ax.axvline(0, color="black", linewidth=1)
        ax.set_yticks(y)
        ax.set_yticklabels([self.feature_names[i] for i in order])
        ax.set_xlabel("Attribution Strength")
        ax.set_title("Global Dual-Channel Attribution",
                     fontsize=11, fontweight="bold")
        ax.legend(loc="lower right", fontsize=8.5)
        ax.grid(axis="x", linestyle="--", alpha=0.4)

        # 3. Beeswarm Summary Plot
        ax = axes[0, 2]
        X_test = results["X_test"]
        net_matrix = np.array(
            [results["local_explanations"][int(i)]["psi_net"] for i in c_idx]
        )
        order_b = np.argsort(np.mean(np.abs(net_matrix), axis=0))
        rng = np.random.default_rng(0)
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
        ax.axvline(0, color="black", linestyle="--", linewidth=1)
        ax.set_yticks(range(self.d))
        ax.set_yticklabels([self.feature_names[i] for i in order_b])
        ax.set_xlabel("ψ_net (Right ↑ conflict, Left ↓ conflict)")
        ax.set_title("SHILA Summary (Beeswarm-style)",
                     fontsize=11, fontweight="bold")
        plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04,
                     label="Feature Value")

        # 4. Disagreement Distribution
        ax = axes[1, 0]
        ax.hist(results["scores"], bins=np.linspace(0, 1, 11),
                color="#6c757d", edgecolor="black", alpha=0.8)
        ax.axvline(self.tau_conf, color="#d62728",
                   linestyle="--", linewidth=2,
                   label=f"τ_conf = {self.tau_conf}")
        ax.set_xlabel("Normalized Disagreement (D̃_XOR)")
        ax.set_ylabel("Count")
        ax.set_title("Ensemble Disagreement Distribution",
                     fontsize=11, fontweight="bold")
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.4)

        # 5. Local Net Conflict Drivers (Waterfall-style)
        ax = axes[1, 1]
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
                fontsize=8.5, fontweight="bold",
            )
        ax.axvline(0, color="black", linewidth=1)
        ax.set_yticks(y)
        ax.set_yticklabels([self.feature_names[i] for i in order_l])
        ax.set_xlabel("ψ_net = ψ+ - M")
        ax.set_title(f"Local Drivers (Instance {instance_idx})",
                     fontsize=11, fontweight="bold")
        ax.grid(axis="x", linestyle="--", alpha=0.4)

        # 6. Perturbation Validation
        ax = axes[1, 2]
        m_inst = float(np.mean(results["r_inst_list"]))
        m_med = float(np.mean(results["r_med_list"]))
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
                fontweight="bold",
            )
        ax.set_ylabel("Relative Disagreement Change (%)")
        ax.set_title("Average Perturbation Faithfulness",
                     fontsize=11, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.4)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150)
        plt.show()
