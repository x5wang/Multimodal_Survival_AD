import argparse
import os
import ruamel.yaml as yaml
import numpy as np
import random
import time
import datetime
import json
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

import torch
import torch.backends.cudnn as cudnn

from models.model_pretrain3D_surface_survival import SurvivalALBEF3D

import utils
from dataset import create_dataset3d, create_sampler, create_loader, create_dataset_surfacetest, create_dataset_surface

from sksurv.metrics import cumulative_dynamic_auc, integrated_brier_score, concordance_index_censored, concordance_index_ipcw
from sksurv.util import Surv
from sksurv.nonparametric import kaplan_meier_estimator

import warnings
warnings.filterwarnings('ignore')

class SurvivalDatasetWrapper(torch.utils.data.Dataset):
    def __init__(self, base_dataset, df):
        self.base_dataset = base_dataset
        self.df = df
        self.time = pd.to_numeric(df['tau_dt'], errors='coerce').fillna(0).values.astype(np.float32)
        self.event = pd.to_numeric(df['diag_label'], errors='coerce').fillna(0).values.astype(np.float32)

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, index):
        mri, pet, _ = self.base_dataset[index]
        time = self.time[index]
        event = self.event[index]
        return mri, pet, time, event

def compute_survival_probability(risk_scores_train, y_train, risk_scores_test, times):
    train_times = y_train['Survival_in_days']
    train_events = y_train['Status']

    order = np.argsort(train_times)
    train_times = train_times[order]
    train_events = train_events[order]
    risk_scores_train = risk_scores_train[order]

    risk_exp = np.exp(risk_scores_train)

    unique_times, unique_indices = np.unique(train_times, return_index=True)

    baseline_hazard = np.zeros_like(unique_times, dtype=float)

    df = pd.DataFrame({'time': train_times, 'event': train_events, 'risk_exp': risk_exp})
    grouped = df.groupby('time').agg({'event': 'sum', 'risk_exp': 'sum'}).sort_index(ascending=False)
    grouped['risk_set_sum'] = grouped['risk_exp'].cumsum()
    grouped['hazard_inc'] = grouped['event'] / grouped['risk_set_sum']
    grouped = grouped.sort_index(ascending=True)
    grouped['H0'] = grouped['hazard_inc'].cumsum()

    baseline_times = grouped.index.values
    baseline_H0 = grouped['H0'].values

    idx = np.searchsorted(baseline_times, times, side='right') - 1
    idx = np.clip(idx, 0, len(baseline_H0) - 1)

    H0_at_times = baseline_H0[idx]
    H0_at_times[times < baseline_times[0]] = 0.0

    risk_exp_test = np.exp(risk_scores_test).reshape(-1, 1)
    H0_at_times = H0_at_times.reshape(1, -1)

    survival_probs = np.exp(-risk_exp_test * H0_at_times)

    return survival_probs

def bootstrap_survival_metrics(risk_scores_train, y_train,
                               risk_scores_test, y_test,
                               time_points, n_bootstrap=1000,
                               random_state=42, alpha=0.05):
    """
    Bootstrap the test set to obtain confidence intervals for survival metrics.

    Resamples test-set indices *with replacement* n_bootstrap times and
    recomputes C-Index (IPCW), Mean Cumulative/Dynamic AUC, and Integrated
    Brier Score on each resample.  Training data (used as the reference
    distribution for IPCW weights and Breslow baseline) is held fixed.

    Args:
        risk_scores_train: (N_train,) risk scores on the training set
        y_train:           structured array  ('Status', 'Survival_in_days')
        risk_scores_test:  (N_test,)  risk scores on the test set
        y_test:            structured array  ('Status', 'Survival_in_days')
        time_points:       (T,) evaluation time grid for AUC / IBS
        n_bootstrap:       number of bootstrap resamples (default 1000)
        random_state:      seed for reproducibility
        alpha:             significance level for CIs (default 0.05 → 95% CI)

    Returns:
        dict of {metric_name: {'point': float, 'mean': float, 'std': float,
                               'ci_lower': float, 'ci_upper': float,
                               'values': np.array}}
    """
    rng = np.random.RandomState(random_state)
    n_test = len(y_test)

    boot_c_index = []
    boot_mean_auc = []
    boot_ibs = []

    failed = {'c_index': 0, 'auc': 0, 'ibs': 0}

    print(f"\n{'='*60}")
    print(f"Bootstrap Evaluation ({n_bootstrap} resamples, {100*(1-alpha):.0f}% CI)")
    print(f"  Test set size: {n_test}")
    print(f"{'='*60}")

    for b in range(n_bootstrap):
        if (b + 1) % 100 == 0 or b == 0:
            print(f"  Bootstrap resample {b+1}/{n_bootstrap} ...")

        idx = rng.choice(n_test, size=n_test, replace=True)

        y_test_b = y_test[idx]
        risk_test_b = risk_scores_test[idx]

        # ---- Recompute time_points for this bootstrap sample ----
        # Needed because the range of event times may shift slightly
        times_conv_b = y_test_b['Survival_in_days'][y_test_b['Status'] == True]
        if len(times_conv_b) < 2:
            failed['c_index'] += 1; failed['auc'] += 1; failed['ibs'] += 1
            continue

        # C-Index IPCW
        try:
            c_idx = concordance_index_ipcw(y_train, y_test_b, risk_test_b)[0]
            if np.isfinite(c_idx):
                boot_c_index.append(c_idx)
            else:
                failed['c_index'] += 1
        except Exception:
            failed['c_index'] += 1

        # Cumulative Dynamic AUC  (use original time_points for consistency)
        # NOTE: cumulative_dynamic_auc can return nan for mean_auc WITHOUT
        # raising an exception (e.g. when a bootstrap resample has no events
        # at certain time points). We must check explicitly.
        try:
            auc_vals_b, m_auc = cumulative_dynamic_auc(y_train, y_test_b, risk_test_b, time_points)
            if np.isfinite(m_auc):
                boot_mean_auc.append(m_auc)
            else:
                failed['auc'] += 1
        except Exception:
            failed['auc'] += 1

        # Integrated Brier Score
        try:
            surv_probs_b = compute_survival_probability(
                risk_scores_train, y_train, risk_test_b, time_points)
            ibs_b = integrated_brier_score(y_train, y_test_b, surv_probs_b, time_points)
            if np.isfinite(ibs_b):
                boot_ibs.append(ibs_b)
            else:
                failed['ibs'] += 1
        except Exception:
            failed['ibs'] += 1

    # ---- Compute point estimates on the full (non-resampled) test set ----
    point = {}
    try:
        pt_val = concordance_index_ipcw(y_train, y_test, risk_scores_test)[0]
        point['c_index'] = pt_val if np.isfinite(pt_val) else None
    except Exception:
        point['c_index'] = None
    try:
        _, pt_val = cumulative_dynamic_auc(y_train, y_test, risk_scores_test, time_points)
        point['mean_auc'] = pt_val if np.isfinite(pt_val) else None
    except Exception:
        point['mean_auc'] = None
    try:
        surv_probs_full = compute_survival_probability(
            risk_scores_train, y_train, risk_scores_test, time_points)
        pt_val = integrated_brier_score(y_train, y_test, surv_probs_full, time_points)
        point['ibs'] = pt_val if np.isfinite(pt_val) else None
    except Exception:
        point['ibs'] = None

    # ---- Summarise ----
    lo_pct = 100 * (alpha / 2)
    hi_pct = 100 * (1 - alpha / 2)

    failed_lookup = {'c_index_ipcw': 'c_index', 'mean_cd_auc': 'auc', 'ibs': 'ibs'}

    results = {}
    for name, values, pt in [('c_index_ipcw', boot_c_index, point.get('c_index')),
                              ('mean_cd_auc', boot_mean_auc, point.get('mean_auc')),
                              ('ibs',         boot_ibs,       point.get('ibs'))]:
        arr = np.array(values, dtype=np.float64)
        # Belt-and-suspenders: drop any residual NaN/Inf (should not happen
        # after the per-iteration checks, but guard against edge cases)
        finite_mask = np.isfinite(arr)
        n_nan_residual = int((~finite_mask).sum())
        arr_clean = arr[finite_mask]

        n_failed = failed.get(failed_lookup.get(name, name), 0) + n_nan_residual

        if len(arr_clean) > 0:
            results[name] = {
                'point':    pt,
                'mean':     float(np.mean(arr_clean)),
                'std':      float(np.std(arr_clean, ddof=1)) if len(arr_clean) > 1 else 0.0,
                'ci_lower': float(np.percentile(arr_clean, lo_pct)),
                'ci_upper': float(np.percentile(arr_clean, hi_pct)),
                'values':   arr_clean,
                'n_ok':     len(arr_clean),
                'n_failed': n_failed,
            }
        else:
            results[name] = {
                'point': pt, 'mean': None, 'std': None,
                'ci_lower': None, 'ci_upper': None,
                'values': arr_clean, 'n_ok': 0,
                'n_failed': n_failed,
            }

    # Pretty-print summary
    print(f"\n{'='*60}")
    print(f"Bootstrap Results ({n_bootstrap} resamples, {100*(1-alpha):.0f}% CI)")
    print(f"{'='*60}")
    for name, r in results.items():
        pt_str = f"{r['point']:.4f}" if r['point'] is not None else "N/A"
        if r['mean'] is not None:
            print(f"  {name:20s}: point={pt_str}  "
                  f"mean={r['mean']:.4f} ± {r['std']:.4f}  "
                  f"95% CI=[{r['ci_lower']:.4f}, {r['ci_upper']:.4f}]  "
                  f"(n_ok={r['n_ok']}, n_fail={r['n_failed']})")
        else:
            print(f"  {name:20s}: point={pt_str}  bootstrap FAILED")
    print(f"{'='*60}\n")

    return results


def get_feat(model, data_loader, device):
    model.eval()
    mri_aligned_list = []
    pet_aligned_list = []
    fusioned_list = []
    risk_scores_list = []
    times_list = []
    events_list = []

    with torch.no_grad():
        for i, (mri, pet, time_val, event) in enumerate(data_loader):
            mri = mri.to(device, non_blocking=True)
            pet = pet.to(device, non_blocking=True)

            mri_embeds, pet_embeds, fusioned = model.feature_extract(mri, pet)

            mri_feat = mri_embeds[:, -1, :]
            pet_feat = pet_embeds[:, -1, :]

            fusion_cls = fusioned.mean(dim=1)
            risk_score = model.survival_head(fusion_cls)

            mri_aligned_list.append(mri_feat.cpu().numpy())
            pet_aligned_list.append(pet_feat.cpu().numpy())
            fusioned_list.append(fusion_cls.cpu().numpy())
            risk_scores_list.append(risk_score.cpu().numpy())
            times_list.append(time_val.cpu().numpy())
            events_list.append(event.cpu().numpy())

            if i % 10 == 0:
                print(f"Processing batch {i}")

    return (np.concatenate(mri_aligned_list, 0),
            np.concatenate(pet_aligned_list, 0),
            np.concatenate(fusioned_list, 0),
            np.concatenate(risk_scores_list, 0).flatten(),
            np.concatenate(times_list, 0),
            np.concatenate(events_list, 0))

def compute_tsne(features):
    print("Computing t-SNE...")
    tsne = TSNE(n_components=2, random_state=42, init='pca', learning_rate='auto')
    return tsne.fit_transform(features)

def plot_tsne_scatter(features_2d, labels, title, save_path, label_name='Value', cmap='inferno'):
    """Standalone scatter plot (kept for backward compat). Use subplot version for main figures."""
    print(f"Generating {title}...")
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(features_2d[:, 0], features_2d[:, 1], c=labels, cmap=cmap, alpha=0.8,
                          edgecolors='black', linewidths=0.3, s=40)
    cbar = plt.colorbar(scatter)
    cbar.set_label(label_name, fontsize=14)
    cbar.ax.tick_params(labelsize=12)
    plt.title(title, fontsize=18, fontweight='bold')
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()

def plot_tsne_colored_by_time(features_2d, times, events, title, save_path):
    """Standalone time-colored plot (kept for backward compat). Use subplot version for main figures."""
    print(f"Generating {title}...")
    plt.figure(figsize=(10, 8))

    censored = events == 0
    observed = events == 1

    # Censored: dark steel-blue markers
    plt.scatter(features_2d[censored, 0], features_2d[censored, 1],
                c='#5B7B9A', marker='x', s=30, alpha=0.55, label='Censored', linewidths=1.0)

    # Converted: gradient colormap
    sc = plt.scatter(features_2d[observed, 0], features_2d[observed, 1],
                     c=times[observed], cmap='plasma', marker='o', s=45, alpha=0.85,
                     edgecolors='black', linewidths=0.3, label='Converted')

    cbar = plt.colorbar(sc)
    cbar.set_label('Days to Conversion', fontsize=14)
    cbar.ax.tick_params(labelsize=12)
    plt.title(title, fontsize=18, fontweight='bold')
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.legend(fontsize=13, loc='best', framealpha=0.9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()

def plot_combined_2x2(mri_feat, pet_feat, fused_2d, times, events, risk_scores, save_path):
    """
    2×2 subplot figure:
        Row 1 — Colored by Risk Score:    Col 1 = Connected (MRI+PET), Col 2 = Fused
        Row 2 — Colored by Time:          Col 1 = Connected (MRI+PET), Col 2 = Fused
    Censored and converted subjects each get their own gradient colormap in the
    time-to-conversion row (Row 2).
    """
    print("Generating 2×2 combined subplot (Connected + Fused) ...")

    # --- Joint t-SNE for connected plot ---
    N = mri_feat.shape[0]
    combined = np.vstack([mri_feat, pet_feat])
    embedded = compute_tsne(combined)
    mri_emb = embedded[:N]
    pet_emb = embedded[N:]

    censored = events == 0
    observed = events == 1

    # Shared vmin/vmax so colorbars are comparable across columns
    risk_vmin, risk_vmax = risk_scores.min(), risk_scores.max()
    time_vmin_conv = times[observed].min() if observed.any() else 0
    time_vmax_conv = times[observed].max() if observed.any() else 1
    time_vmin_cens = times[censored].min() if censored.any() else 0
    time_vmax_cens = times[censored].max() if censored.any() else 1

    # Colormaps: converted → warm (plasma), censored → cool (winter)
    cmap_converted = 'plasma'
    cmap_censored  = 'winter'

    fig, axes = plt.subplots(2, 2, figsize=(22, 18))

    # =====================================================================
    # Row 1, Col 1  —  Connected plot colored by RISK
    # =====================================================================
    ax = axes[0, 0]
    for i in range(N):
        ax.plot([mri_emb[i, 0], pet_emb[i, 0]], [mri_emb[i, 1], pet_emb[i, 1]],
                color='#AAAAAA', alpha=0.15, linewidth=0.5, zorder=1)
    sc = ax.scatter(mri_emb[:, 0], mri_emb[:, 1], c=risk_scores, cmap='inferno',
                    vmin=risk_vmin, vmax=risk_vmax,
                    marker='o', s=35, alpha=0.8, edgecolors='black', linewidths=0.3,
                    label='MRI', zorder=2)
    ax.scatter(pet_emb[:, 0], pet_emb[:, 1], c=risk_scores, cmap='inferno',
               vmin=risk_vmin, vmax=risk_vmax,
               marker='^', s=35, alpha=0.8, edgecolors='black', linewidths=0.3,
               label='PET', zorder=2)
    cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Risk Score', fontsize=13)
    cbar.ax.tick_params(labelsize=11)
    ax.legend(fontsize=13, loc='best', framealpha=0.9)
    ax.set_title('Connected — Risk Score', fontsize=16, fontweight='bold')
    ax.tick_params(labelsize=11)

    # =====================================================================
    # Row 1, Col 2  —  Fused plot colored by RISK
    # =====================================================================
    ax = axes[0, 1]
    sc = ax.scatter(fused_2d[:, 0], fused_2d[:, 1], c=risk_scores, cmap='inferno',
                    vmin=risk_vmin, vmax=risk_vmax,
                    s=40, alpha=0.8, edgecolors='black', linewidths=0.3)
    cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Risk Score', fontsize=13)
    cbar.ax.tick_params(labelsize=11)
    ax.set_title('Fused — Risk Score', fontsize=16, fontweight='bold')
    ax.tick_params(labelsize=11)

    # =====================================================================
    # Row 2, Col 1  —  Connected plot colored by TIME
    # =====================================================================
    ax = axes[1, 0]
    for i in range(N):
        ax.plot([mri_emb[i, 0], pet_emb[i, 0]], [mri_emb[i, 1], pet_emb[i, 1]],
                color='#AAAAAA', alpha=0.15, linewidth=0.5, zorder=1)

    # Censored — gradient by observation time (cool colormap)
    if censored.any():
        sc_c_mri = ax.scatter(mri_emb[censored, 0], mri_emb[censored, 1],
                              c=times[censored], cmap=cmap_censored,
                              vmin=time_vmin_cens, vmax=time_vmax_cens,
                              marker='x', s=30, alpha=0.7, linewidths=1.2,
                              label='Censored (MRI)', zorder=2)
        ax.scatter(pet_emb[censored, 0], pet_emb[censored, 1],
                   c=times[censored], cmap=cmap_censored,
                   vmin=time_vmin_cens, vmax=time_vmax_cens,
                   marker='1', s=40, alpha=0.7, linewidths=1.2,
                   label='Censored (PET)', zorder=2)
        cbar_c = fig.colorbar(sc_c_mri, ax=ax, fraction=0.023, pad=0.01, location='left')
        cbar_c.set_label('Censored Obs. Time (days)', fontsize=11)
        cbar_c.ax.tick_params(labelsize=10)

    # Converted — gradient by conversion time (warm colormap)
    if observed.any():
        sc_o_mri = ax.scatter(mri_emb[observed, 0], mri_emb[observed, 1],
                              c=times[observed], cmap=cmap_converted,
                              vmin=time_vmin_conv, vmax=time_vmax_conv,
                              marker='o', s=40, alpha=0.85,
                              edgecolors='black', linewidths=0.3,
                              label='Converted (MRI)', zorder=3)
        ax.scatter(pet_emb[observed, 0], pet_emb[observed, 1],
                   c=times[observed], cmap=cmap_converted,
                   vmin=time_vmin_conv, vmax=time_vmax_conv,
                   marker='^', s=40, alpha=0.85,
                   edgecolors='black', linewidths=0.3,
                   label='Converted (PET)', zorder=3)
        cbar_o = fig.colorbar(sc_o_mri, ax=ax, fraction=0.023, pad=0.04)
        cbar_o.set_label('Conversion Time (days)', fontsize=11)
        cbar_o.ax.tick_params(labelsize=10)

    ax.legend(fontsize=11, loc='best', framealpha=0.9, ncol=2)
    ax.set_title('Connected — Time', fontsize=16, fontweight='bold')
    ax.tick_params(labelsize=11)

    # =====================================================================
    # Row 2, Col 2  —  Fused plot colored by TIME
    # =====================================================================
    ax = axes[1, 1]

    # Censored — gradient (cool)
    if censored.any():
        sc_c = ax.scatter(fused_2d[censored, 0], fused_2d[censored, 1],
                          c=times[censored], cmap=cmap_censored,
                          vmin=time_vmin_cens, vmax=time_vmax_cens,
                          marker='x', s=30, alpha=0.7, linewidths=1.2,
                          label='Censored')
        cbar_c = fig.colorbar(sc_c, ax=ax, fraction=0.023, pad=0.01, location='left')
        cbar_c.set_label('Censored Obs. Time (days)', fontsize=11)
        cbar_c.ax.tick_params(labelsize=10)

    # Converted — gradient (warm)
    if observed.any():
        sc_o = ax.scatter(fused_2d[observed, 0], fused_2d[observed, 1],
                          c=times[observed], cmap=cmap_converted,
                          vmin=time_vmin_conv, vmax=time_vmax_conv,
                          marker='o', s=45, alpha=0.85,
                          edgecolors='black', linewidths=0.3,
                          label='Converted')
        cbar_o = fig.colorbar(sc_o, ax=ax, fraction=0.023, pad=0.04)
        cbar_o.set_label('Conversion Time (days)', fontsize=11)
        cbar_o.ax.tick_params(labelsize=10)

    ax.legend(fontsize=12, loc='best', framealpha=0.9)
    ax.set_title('Fused — Time', fontsize=16, fontweight='bold')
    ax.tick_params(labelsize=11)

    # ---- Save ----
    fig.suptitle('t-SNE Embeddings: Connected (MRI + PET) vs. Fused',
                 fontsize=20, fontweight='bold', y=1.01)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved → {save_path}")


def plot_fused_1x2(fused_2d, times, events, risk_scores, save_path):
    """1×2 subplot (Fused only): Col 1 = Risk (rank-normalised turbo), Col 2 = Time."""
    from scipy.stats import rankdata

    print("Generating 1×2 Fused subplot (Risk + Time) ...")

    censored = events == 0
    observed = events == 1

    risk_ranks = rankdata(risk_scores, method='average')
    risk_norm = (risk_ranks - risk_ranks.min()) / (risk_ranks.max() - risk_ranks.min())

    time_vmin_conv = times[observed].min() if observed.any() else 0
    time_vmax_conv = times[observed].max() if observed.any() else 1
    time_vmin_cens = times[censored].min() if censored.any() else 0
    time_vmax_cens = times[censored].max() if censored.any() else 1

    fig, axes = plt.subplots(1, 2, figsize=(24, 10))

    # Col 1 — Risk (rank-normalised turbo)
    ax = axes[0]
    sc = ax.scatter(fused_2d[:, 0], fused_2d[:, 1], c=risk_norm, cmap='turbo',
                    vmin=0, vmax=1, s=50, alpha=0.85, edgecolors='black', linewidths=0.3)
    cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    n_ticks = 6
    tick_vals = np.linspace(0, 1, n_ticks)
    tick_labels = [f'{np.percentile(risk_scores, p*100):.2f}' for p in tick_vals]
    cbar.set_ticks(tick_vals)
    cbar.set_ticklabels(tick_labels)
    cbar.set_label('Risk Score', fontsize=25)
    cbar.ax.tick_params(labelsize=25)
    ax.set_title('Fused Embeddings — Risk Score', fontsize=30, fontweight='bold')
    ax.tick_params(labelsize=25)

    # Col 2 — Time (dual colormaps)
    ax = axes[1]
    if censored.any():
        sc_c = ax.scatter(fused_2d[censored, 0], fused_2d[censored, 1],
                          c=times[censored], cmap='winter',
                          vmin=time_vmin_cens, vmax=time_vmax_cens,
                          marker='x', s=35, alpha=0.7, linewidths=1.2, label='Censored')
        cbar_c = fig.colorbar(sc_c, ax=ax, fraction=0.023, pad=0.01, location='left')
        cbar_c.set_label('Censored Obs. Time (days)', fontsize=25)
        cbar_c.ax.tick_params(labelsize=25)
    if observed.any():
        sc_o = ax.scatter(fused_2d[observed, 0], fused_2d[observed, 1],
                          c=times[observed], cmap='plasma',
                          vmin=time_vmin_conv, vmax=time_vmax_conv,
                          marker='o', s=50, alpha=0.85, edgecolors='black', linewidths=0.3,
                          label='Converted')
        cbar_o = fig.colorbar(sc_o, ax=ax, fraction=0.023, pad=0.04)
        cbar_o.set_label('Conversion Time (days)', fontsize=25)
        cbar_o.ax.tick_params(labelsize=25)
    ax.legend(fontsize=25, loc='best', framealpha=0.9)
    ax.set_title('Fused Embeddings — Time', fontsize=30, fontweight='bold')
    ax.tick_params(labelsize=25)

    fig.tight_layout(w_pad=3)
    fig.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved → {save_path}")


def _draw_individual_survival_curves(ax, risk_scores_train, y_train,
                                     risk_scores_test, times_test, events_test):
    """Draw 30 individual predicted survival curves on the given axes.
    10 uniform time bins × 3 subjects per bin, preferring correctly ranked.
    """
    train_times = y_train['Survival_in_days']
    train_events = y_train['Status']
    order = np.argsort(train_times)
    train_times = train_times[order]
    train_events = train_events[order]
    risk_scores_train_s = risk_scores_train[order]
    risk_exp = np.exp(risk_scores_train_s)

    df = pd.DataFrame({'time': train_times, 'event': train_events, 'risk_exp': risk_exp})
    grouped = df.groupby('time').agg({'event': 'sum', 'risk_exp': 'sum'}).sort_index(ascending=False)
    grouped['risk_set_sum'] = grouped['risk_exp'].cumsum()
    grouped['hazard_inc'] = grouped['event'] / grouped['risk_set_sum']
    grouped = grouped.sort_index(ascending=True)
    grouped['H0'] = grouped['hazard_inc'].cumsum()

    baseline_times = grouped.index.values
    baseline_H0 = grouped['H0'].values

    MAX_DAY = 2190
    event_mask = (events_test == 1) & (times_test <= MAX_DAY) & (times_test > 1)
    event_indices = np.where(event_mask)[0]
    if len(event_indices) == 0:
        ax.text(0.5, 0.5, 'No events in range', transform=ax.transAxes,
                ha='center', fontsize=14)
        return

    event_times = times_test[event_indices]
    event_risks = risk_scores_test[event_indices]

    n_bins, per_bin = 10, 3
    n_target = n_bins * per_bin
    bin_edges = np.linspace(event_times.min(), min(event_times.max(), MAX_DAY), n_bins + 1)

    time_rank = np.argsort(np.argsort(event_times))
    risk_rank = np.argsort(np.argsort(-event_risks))
    rank_diff = np.abs(time_rank - risk_rank)

    selected, used = [], set()
    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        in_bin = np.where((event_times >= lo) & (event_times <= hi))[0]
        in_bin = [k for k in in_bin if k not in used]
        if not in_bin:
            continue
        in_bin.sort(key=lambda k: rank_diff[k])
        for k in in_bin[:per_bin]:
            selected.append(event_indices[k])
            used.add(k)

    if len(selected) < n_target:
        remaining = [event_indices[k] for k in range(len(event_indices)) if k not in used]
        rem_diffs = [rank_diff[k] for k in range(len(event_indices)) if k not in used]
        if remaining:
            for o in np.argsort(rem_diffs)[:n_target - len(selected)]:
                selected.append(remaining[o])

    sel = np.array(selected)
    sel = sel[np.argsort(times_test[sel])]

    cmap = plt.cm.tab20
    n_sel = len(sel)
    colors = [cmap(i / max(n_sel - 1, 1)) for i in range(n_sel)]

    for j, idx in enumerate(sel):
        t_true = times_test[idx]
        risk = risk_scores_test[idx]
        surv = np.exp(-baseline_H0 * np.exp(risk))
        ax.step(baseline_times, surv, where='post', color=colors[j], linewidth=1.1)
        ax.axvline(t_true, color=colors[j], linestyle='--', alpha=0.35, linewidth=0.7)

    ax.set_xlim(0, MAX_DAY)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel('Time (Days)', fontsize=14)
    ax.set_ylabel('Survival Probability', fontsize=14)
    ax.set_title('Predicted Individual Survival Curves', fontsize=16, fontweight='bold')
    ax.tick_params(labelsize=12)
    ax.grid(True, alpha=0.3)


def _log_rank_test(times, events, groups):
    """Two-sample log-rank test.  Returns chi-square statistic and p-value."""
    unique_times = np.unique(times[events == 1])
    unique_times.sort()

    O1, E1 = 0.0, 0.0
    V = 0.0

    g1 = groups == 0
    g2 = groups == 1

    for t in unique_times:
        n1 = np.sum((times >= t) & g1)
        n2 = np.sum((times >= t) & g2)
        n  = n1 + n2
        if n == 0:
            continue
        d1 = np.sum((times == t) & (events == 1) & g1)
        d2 = np.sum((times == t) & (events == 1) & g2)
        d  = d1 + d2
        e1 = d * n1 / n
        O1 += d1
        E1 += e1
        if n > 1:
            V += d * (n1 / n) * (1 - n1 / n) * (n - d) / (n - 1)

    if V == 0:
        return 0.0, 1.0
    chi2 = (O1 - E1) ** 2 / V
    from scipy.stats import chi2 as chi2_dist
    p_value = 1 - chi2_dist.cdf(chi2, df=1)
    return chi2, p_value


def _greenwood_ci(surv, n_at_risk, n_events, z=1.96):
    """Greenwood formula for pointwise CI of Kaplan-Meier curve."""
    var = np.zeros_like(surv, dtype=float)
    cum = 0.0
    for i in range(len(surv)):
        ni, di = n_at_risk[i], n_events[i]
        if ni > 0 and ni != di:
            cum += di / (ni * (ni - di))
        var[i] = cum
    se = surv * np.sqrt(var)
    lower = np.clip(surv - z * se, 0, 1)
    upper = np.clip(surv + z * se, 0, 1)
    return lower, upper


def _km(t, e, max_day=2190):
    """Kaplan-Meier estimator. Prepends (0,1.0) and appends (max_day, last_surv)
    so curves are always visible across the full x-axis."""
    order = np.argsort(t)
    t, e = t[order], e[order]
    n_total = len(t)
    ut = np.unique(t[e == 1]); ut.sort()
    surv = np.ones(len(ut)); nar = np.zeros(len(ut)); nev = np.zeros(len(ut))
    s = 1.0
    for i, ti in enumerate(ut):
        ni = np.sum(t >= ti); di = np.sum((t == ti) & (e == 1))
        s *= (1 - di / ni) if ni > 0 else 1.0
        surv[i] = s; nar[i] = ni; nev[i] = di
    # Prepend time=0
    ut   = np.concatenate([[0], ut])
    surv = np.concatenate([[1.0], surv])
    nar  = np.concatenate([[n_total], nar])
    nev  = np.concatenate([[0], nev])
    # Append max_day so flat-line groups (no events) are visible
    if ut[-1] < max_day:
        last_surv = surv[-1]
        ut   = np.concatenate([ut,   [max_day]])
        surv = np.concatenate([surv, [last_surv]])
        nar  = np.concatenate([nar,  [0]])
        nev  = np.concatenate([nev,  [0]])
    return ut, surv, nar, nev


def _compute_breslow_baseline(risk_scores_train, y_train):
    """Compute Breslow baseline cumulative hazard H0(t) from training data.

    Returns:
        baseline_times: (K,) unique event times in ascending order
        baseline_H0:    (K,) cumulative baseline hazard at each time
    """
    train_times = y_train['Survival_in_days']
    train_events = y_train['Status'].astype(float)

    order = np.argsort(train_times)
    train_times = train_times[order]
    train_events = train_events[order]
    risk_exp = np.exp(risk_scores_train[order])

    df = pd.DataFrame({'time': train_times, 'event': train_events, 'risk_exp': risk_exp})
    grouped = df.groupby('time').agg({'event': 'sum', 'risk_exp': 'sum'}).sort_index(ascending=False)
    grouped['risk_set_sum'] = grouped['risk_exp'].cumsum()
    grouped['hazard_inc'] = grouped['event'] / grouped['risk_set_sum']
    grouped = grouped.sort_index(ascending=True)
    grouped['H0'] = grouped['hazard_inc'].cumsum()

    return grouped.index.values, grouped['H0'].values


def _cox_group_survival(risk_scores_group, baseline_times, baseline_H0, eval_times):
    """Compute per-subject Cox survival curves and group summary statistics.

    Args:
        risk_scores_group: (n,) risk scores for subjects in this group
        baseline_times:    (K,) from Breslow estimator
        baseline_H0:       (K,) from Breslow estimator
        eval_times:        (T,) time grid for output curves

    Returns:
        dict with keys: 'mean', 'median', 'q25', 'q75', 'q05', 'q95', 'n'
              each value is (T,) array except 'n' which is int
    """
    # Look up H0 at eval_times
    idx = np.searchsorted(baseline_times, eval_times, side='right') - 1
    idx = np.clip(idx, 0, len(baseline_H0) - 1)
    H0_eval = baseline_H0[idx].copy()
    H0_eval[eval_times < baseline_times[0]] = 0.0

    # Individual curves: S_i(t) = exp(-H0(t) * exp(r_i))  shape (n, T)
    individual = np.exp(
        -np.exp(risk_scores_group).reshape(-1, 1) * H0_eval.reshape(1, -1)
    )

    return {
        'mean':   individual.mean(axis=0),
        'median': np.median(individual, axis=0),
        'q25':    np.percentile(individual, 25, axis=0),
        'q75':    np.percentile(individual, 75, axis=0),
        'q05':    np.percentile(individual,  5, axis=0),
        'q95':    np.percentile(individual, 95, axis=0),
        'n':      len(risk_scores_group),
    }


def _draw_pairwise_cox(ax, risk_scores_test, times_test, events_test,
                        baseline_times, baseline_H0, threshold, pct_label):
    """Draw Cox-based predicted group survival curves on *ax*.

    Same group split as _draw_pairwise_km:
      Early converters: event=1 AND time <= threshold
      Long survivors:   time > threshold
      Dropped:          censored AND time <= threshold (ambiguous)

    Draws mean predicted survival with IQR band and 5-95% band.
    Annotates Mann-Whitney and Welch t-test on risk scores.
    """
    from scipy.stats import mannwhitneyu, ttest_ind
    MAX_DAY = 2190

    early_mask = (events_test == 1) & (times_test <= threshold)
    long_mask  = times_test > threshold
    ambig_mask = (events_test == 0) & (times_test <= threshold)
    n_dropped  = int(ambig_mask.sum())
    n_early, n_long = int(early_mask.sum()), int(long_mask.sum())

    if n_early < 3 or n_long < 3:
        ax.text(0.5, 0.5, f'Insufficient data\n(early={n_early}, long={n_long})',
                transform=ax.transAxes, ha='center', va='center', fontsize=14)
        return {}

    # Evaluation time grid
    eval_times = np.linspace(0, MAX_DAY, 500)

    # Cox group curves
    early_curves = _cox_group_survival(risk_scores_test[early_mask],
                                       baseline_times, baseline_H0, eval_times)
    long_curves  = _cox_group_survival(risk_scores_test[long_mask],
                                       baseline_times, baseline_H0, eval_times)

    # --- Statistical tests on risk scores ---
    risks_early = risk_scores_test[early_mask]
    risks_long  = risk_scores_test[long_mask]
    mw_stat, mw_p = mannwhitneyu(risks_early, risks_long, alternative='two-sided')
    tt_stat, tt_p = ttest_ind(risks_early, risks_long, equal_var=False)

    # --- Predicted survival difference at the threshold time ---
    # S_early(threshold) vs S_long(threshold) — difference in predicted survival
    thresh_idx = np.searchsorted(eval_times, threshold, side='right') - 1
    thresh_idx = np.clip(thresh_idx, 0, len(eval_times) - 1)
    s_early_at_thresh = early_curves['mean'][thresh_idx]
    s_long_at_thresh  = long_curves['mean'][thresh_idx]

    print(f"  [{pct_label} Cox] threshold={threshold:.0f}d  early={n_early}  long={n_long}")
    print(f"    Risk: early={risks_early.mean():.4f}±{risks_early.std():.4f}  "
          f"long={risks_long.mean():.4f}±{risks_long.std():.4f}")
    print(f"    MW p={mw_p:.6e}  Welch t={tt_stat:.3f} p={tt_p:.6e}")
    print(f"    Predicted S(thresh): early={s_early_at_thresh:.3f}  long={s_long_at_thresh:.3f}")

    # --- Draw ---
    # Early converters (red)
    ax.plot(eval_times, early_curves['mean'], color='#C62828', linewidth=2.2,
            label=f'Converted ≤ {int(threshold)}d (n={n_early})')
    ax.fill_between(eval_times, early_curves['q25'], early_curves['q75'],
                    color='#C62828', alpha=0.20, label='IQR')
    ax.fill_between(eval_times, early_curves['q05'], early_curves['q95'],
                    color='#C62828', alpha=0.08, label='5–95%')

    # Long survivors (blue)
    ax.plot(eval_times, long_curves['mean'], color='#1565C0', linewidth=2.2,
            label=f'Survived > {int(threshold)}d (n={n_long})')
    ax.fill_between(eval_times, long_curves['q25'], long_curves['q75'],
                    color='#1565C0', alpha=0.20)
    ax.fill_between(eval_times, long_curves['q05'], long_curves['q95'],
                    color='#1565C0', alpha=0.08)

    # Annotation
    mw_str = f'Risk MW: p={mw_p:.2e}' if mw_p < 0.001 else f'Risk MW: p={mw_p:.4f}'
    tt_str = f'Welch t: p={tt_p:.2e}' if tt_p < 0.001 else f'Welch t: p={tt_p:.4f}'
    sep_str = f'ΔS({int(threshold)}d)={s_long_at_thresh - s_early_at_thresh:.3f}'
    ax.text(0.98, 0.97, f'{mw_str}\n{tt_str}\n{sep_str}',
            transform=ax.transAxes, fontsize=12, fontweight='bold',
            va='top', ha='right',
            bbox=dict(boxstyle='round,pad=0.35', facecolor='white',
                      edgecolor='gray', alpha=0.9))

    ax.set_xlim(0, MAX_DAY)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel('Time (Days)', fontsize=18)
    ax.set_ylabel('Predicted Survival Prob.', fontsize=18)
    ax.set_title(f'Predicted Survival — {pct_label} split ({int(threshold)}d)',
                 fontsize=24, fontweight='bold')
    ax.tick_params(labelsize=14)
    ax.legend(fontsize=12, loc='lower left', framealpha=0.9)
    ax.grid(True, alpha=0.3)

    return dict(threshold=threshold, pct_label=pct_label,
                mw_U=mw_stat, mw_p=mw_p, tt_t=tt_stat, tt_p=tt_p,
                n_early=n_early, n_long=n_long, n_dropped=n_dropped,
                s_early_at_thresh=s_early_at_thresh,
                s_long_at_thresh=s_long_at_thresh)


def _draw_pairwise_km(ax, risk_scores_test, times_test, events_test,
                       threshold, pct_label):
    """Single pairwise KM on *ax*.
    Early converters: event=1 AND time ≤ threshold.
    Long survivors:   time > threshold.
    Dropped:          censored AND time ≤ threshold (ambiguous)."""
    from scipy.stats import mannwhitneyu, ttest_ind
    MAX_DAY = 2190

    early_mask = (events_test == 1) & (times_test <= threshold)
    long_mask  = times_test > threshold
    ambig_mask = (events_test == 0) & (times_test <= threshold)
    n_dropped  = int(ambig_mask.sum())
    n_early, n_long = int(early_mask.sum()), int(long_mask.sum())

    if n_early < 3 or n_long < 3:
        ax.text(0.5, 0.5, f'Insufficient data\n(early={n_early}, long={n_long})',
                transform=ax.transAxes, ha='center', va='center', fontsize=14)
        return {}

    pool_mask = early_mask | long_mask
    pool_t = times_test[pool_mask]
    pool_e = events_test[pool_mask]
    pool_g = np.zeros(pool_mask.sum(), dtype=int)
    pool_g[long_mask[pool_mask]] = 1

    chi2_stat, p_val = _log_rank_test(pool_t, pool_e, pool_g)

    risks_early = risk_scores_test[early_mask]
    risks_long  = risk_scores_test[long_mask]
    mw_stat, mw_p = mannwhitneyu(risks_early, risks_long, alternative='two-sided')
    tt_stat, tt_p = ttest_ind(risks_early, risks_long, equal_var=False)

    print(f"  [{pct_label}] threshold={threshold:.0f}d  early={n_early}  "
          f"long={n_long}  dropped={n_dropped}")
    print(f"    Log-rank χ²={chi2_stat:.4f}, p={p_val:.6e}  MW p={mw_p:.6e}")

    # KM per group
    et, es, en, ed = _km(times_test[early_mask], events_test[early_mask], MAX_DAY)
    lt, ls, ln_, ld = _km(times_test[long_mask],  events_test[long_mask], MAX_DAY)
    e_lo, e_hi = _greenwood_ci(es, en, ed)
    l_lo, l_hi = _greenwood_ci(ls, ln_, ld)

    # Draw
    ax.step(et, es, where='post', color='#C62828', linewidth=2.2,
            label=f'Converted ≤ {int(threshold)}d (n={n_early})')
    ax.fill_between(et, e_lo, e_hi, step='post', color='#C62828', alpha=0.15)

    ax.step(lt, ls, where='post', color='#1565C0', linewidth=2.2,
            label=f'Survived > {int(threshold)}d (n={n_long})')
    ax.fill_between(lt, l_lo, l_hi, step='post', color='#1565C0', alpha=0.15)

    ax.axvline(threshold, color='black', linestyle='-', linewidth=3)

    # sig_str = f'Log-rank: χ²={chi2_stat:.2f}, p={p_val:.2e}' if p_val < 0.001 \
    #           else f'Log-rank: χ²={chi2_stat:.2f}, p={p_val:.4f}'
    # mw_str  = f'Risk MW: p={mw_p:.2e}' if mw_p < 0.001 else f'Risk MW: p={mw_p:.4f}'
    # ax.text(0.98, 0.97, f'{sig_str}\n{mw_str}', transform=ax.transAxes,
    #         fontsize=11, fontweight='bold', va='top', ha='right',
    #         bbox=dict(boxstyle='round,pad=0.35', facecolor='white',
    #                   edgecolor='gray', alpha=0.9))

    ax.set_xlim(0, MAX_DAY); ax.set_ylim(0, 1.05)
    ax.set_xlabel('Time (Days)', fontsize=18)
    ax.set_ylabel('Survival Probability', fontsize=18)
    ax.set_title(f'KM Survival — {pct_label} split ({int(threshold)}d)',
                 fontsize=24, fontweight='bold')
    ax.tick_params(labelsize=12)
    ax.legend(fontsize=15, loc='lower left', framealpha=0.9)
    ax.grid(True, alpha=0.3)

    return dict(threshold=threshold, pct_label=pct_label,
                chi2=chi2_stat, p_logrank=p_val,
                mw_U=mw_stat, mw_p=mw_p, tt_t=tt_stat, tt_p=tt_p,
                n_early=n_early, n_long=n_long, n_dropped=n_dropped)


def plot_pairwise_km_2x2(risk_scores_test, times_test, events_test, save_path):
    """2×2 subplot: four pairwise KM at 25th/50th/75th/100th percentiles
    of conversion time among converted subjects."""
    print("Generating 2×2 pairwise KM subplot ...")

    converted_times = times_test[events_test == 1]
    thresholds = np.percentile(converted_times, [25, 50, 75, 100])
    pct_labels = ['P25', 'P50', 'P75', 'P100']

    fig, axes = plt.subplots(2, 2, figsize=(22, 16))
    all_stats = []

    for ax, thresh, label in zip(axes.flat, thresholds, pct_labels):
        stats = _draw_pairwise_km(ax, risk_scores_test, times_test, events_test,
                                   thresh, label)
        all_stats.append(stats)

    fig.suptitle('Pairwise KM Comparisons by Conversion-Time Percentile',
                 fontsize=24, fontweight='bold', y=1.01)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved → {save_path}")
    return all_stats


def plot_pairwise_cox_1x3(risk_scores_test, times_test, events_test,
                           risk_scores_train, y_train, save_path):
    """1×3 subplot figure: Cox-based predicted group survival curves at
    P50, P75, P100 conversion-time percentile thresholds.

    Args:
        risk_scores_test:  (N_test,)  predicted risk scores for test subjects
        times_test:        (N_test,)  observed times for test subjects
        events_test:       (N_test,)  event indicators for test subjects
        risk_scores_train: (N_train,) predicted risk scores for training subjects
        y_train:           structured array with ('Status', 'Survival_in_days')
        save_path:         output file path

    Returns:
        cox_stats_list: list of 3 stat dicts
    """
    print("Generating 1×3 predicted survival subplot ...")

    converted_times = times_test[events_test == 1]
    thresholds = np.percentile(converted_times, [50, 75, 100])
    pct_labels = ['P50', 'P75', 'P100']

    # Breslow baseline from training (shared across all panels)
    baseline_times, baseline_H0 = _compute_breslow_baseline(risk_scores_train, y_train)

    fig, axes = plt.subplots(1, 3, figsize=(33, 9))
    cox_stats_list = []

    for col, (thresh, label) in enumerate(zip(thresholds, pct_labels)):
        cox_stats = _draw_pairwise_cox(
            axes[col], risk_scores_test, times_test, events_test,
            baseline_times, baseline_H0, thresh, label)
        cox_stats_list.append(cox_stats)

    fig.suptitle('Model-Predicted Survival by Conversion-Time Percentile Split',
                 fontsize=24, fontweight='bold', y=1.02)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved → {save_path}")
    return cox_stats_list

def main(args, config):
    device = torch.device(args.device)

    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    cudnn.benchmark = True

    print("Creating test dataset")
    base_dataset_test = create_dataset_surfacetest('pretrain', config)
    df_test = pd.read_csv('./data/ADNI_survival_test.csv')
    df_test = df_test[df_test['sub'] != 'sub'] 
    test_dataset = SurvivalDatasetWrapper(base_dataset_test, df_test)

    data_loader_test = create_loader(
        [test_dataset], [None], batch_size=[config['batch_size']], 
        num_workers=[4], is_trains=[False], collate_fns=[None])[0]

    print("Creating model")
    model = SurvivalALBEF3D(patch_size=config['patch_size'], config=config, class_num=3)
    model = model.to(device)

    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location='cpu')
        state_dict = checkpoint['model']
        model.load_state_dict(state_dict, strict=False)
        print('load checkpoint from %s'%args.checkpoint)

    print("Running inference on Test Set...")
    mri_aligned, pet_aligned, fusioned, risk_scores, times, events = get_feat(model, data_loader_test, device)

    print("Saving embeddings...")
    np.savez(os.path.join(args.output_dir, 'test_embeddings.npz'), 
             mri_aligned=mri_aligned, pet_aligned=pet_aligned, fusioned=fusioned,
             risk_scores=risk_scores, times=times, events=events)

    # --- Visualizations ---

    # Fused t-SNE 1×2 subplot (Risk + Time)
    fused_2d = compute_tsne(fusioned)
    plot_fused_1x2(fused_2d, times, events, risk_scores,
                   os.path.join(args.output_dir, 'tsne_fused_1x2.png'))

    # # 2×2 subplot (Connected + Fused) × (Risk + Time) — disabled
    # plot_combined_2x2(mri_aligned, pet_aligned, fused_2d, times, events, risk_scores,
    #                   os.path.join(args.output_dir, 'tsne_combined_2x2.png'))

    # --- Survival Metrics & Curves ---
    print("Calculating survival metrics...")
    train_file = config.get('train_file', 'ADNI_survival_train.csv')

    if os.path.exists(train_file):
        print(f"Loading training data from {train_file}...")
        df_train = pd.read_csv(train_file)
        df_train = df_train[df_train['sub'] != 'sub']

        base_dataset_train = create_dataset_surface('pretrain', config)
        train_dataset = SurvivalDatasetWrapper(base_dataset_train, df_train)
        data_loader_train = create_loader([train_dataset], [None], batch_size=[config['batch_size']], 
                    num_workers=[4], is_trains=[False], collate_fns=[None])[0]

        print("Extracting features and risk scores for training set...")
        _, _, _, risk_scores_train, train_times_extracted, train_events_extracted = get_feat(model, data_loader_train, device)

        y_train = np.zeros(len(train_events_extracted), dtype=[('Status', '?'), ('Survival_in_days', '<f8')])
        y_train['Status'] = train_events_extracted.astype(bool)
        y_train['Survival_in_days'] = train_times_extracted

        y_test = np.zeros(len(events), dtype=[('Status', '?'), ('Survival_in_days', '<f8')])
        y_test['Status'] = events.astype(bool)
        y_test['Survival_in_days'] = times

        times_converted = times[events == 1]

        # Pairwise Cox predicted survival 1×3 (P50 / P75 / P100 percentile splits)
        cox_stats_list = plot_pairwise_cox_1x3(
            risk_scores, times, events,
            risk_scores_train, y_train,
            os.path.join(args.output_dir, 'survival_pairwise_cox.png'))

        # # Individual curves (disabled)
        # _draw_individual_survival_curves(...)

        # ---- Point estimates (kept for quick reference) ----
        try:
            c_index = concordance_index_ipcw(y_train, y_test, risk_scores)[0]
            print(f"Concordance Index (IPCW): {c_index:.4f}")
        except Exception as e:
            print(f"Error calculating C-Index: {e}")
            c_index = 0.0

        times_min = max(times_converted.min(), train_times_extracted.min())
        times_max = min(times_converted.max(), train_times_extracted.max())
        time_points = np.linspace(times_min + 1, min(2190, times_max - 1), 20)

        try:
            auc, mean_auc = cumulative_dynamic_auc(y_train, y_test, risk_scores, time_points)
            print(f"Mean Cumulative Dynamic AUC: {mean_auc:.4f}")

            surv_probs_test = compute_survival_probability(risk_scores_train, y_train, risk_scores, time_points)
            ibs = integrated_brier_score(y_train, y_test, surv_probs_test, time_points)
            print(f"Integrated Brier Score: {ibs:.4f}")
        except Exception as e:
            print(f"Error calculating point-estimate metrics: {e}")
            mean_auc = None; ibs = None; auc = None

        # ---- Bootstrap confidence intervals ----
        boot_results = bootstrap_survival_metrics(
            risk_scores_train, y_train,
            risk_scores, y_test,
            time_points,
            n_bootstrap=args.n_bootstrap,
            random_state=args.seed,
        )

        # ---- Save all bootstrap sample values as .npz for downstream use ----
        boot_arrays = {}
        for metric_name, r in boot_results.items():
            if r['values'] is not None and len(r['values']) > 0:
                boot_arrays[metric_name] = r['values']
        np.savez(os.path.join(args.output_dir, 'bootstrap_distributions.npz'),
                 **boot_arrays)
        print(f"Saved bootstrap distributions → bootstrap_distributions.npz")

        # ---- Write comprehensive metrics report ----
        try:
            with open(os.path.join(args.output_dir, 'metrics.txt'), 'w') as f:
                f.write("="*60 + "\n")
                f.write("POINT ESTIMATES\n")
                f.write("="*60 + "\n")
                f.write(f"Concordance Index (IPCW): {c_index:.4f}\n")
                if mean_auc is not None:
                    f.write(f"Mean Cumulative Dynamic AUC: {mean_auc:.4f}\n")
                if ibs is not None:
                    f.write(f"Integrated Brier Score: {ibs:.4f}\n")
                if auc is not None:
                    f.write(f"AUC at time points: {auc}\n")
                f.write(f"Evaluation time points ({len(time_points)}): "
                        f"[{time_points[0]:.0f} ... {time_points[-1]:.0f}] days\n")

                f.write(f"\n{'='*60}\n")
                f.write(f"BOOTSTRAP CONFIDENCE INTERVALS "
                        f"({args.n_bootstrap} resamples, 95% CI)\n")
                f.write(f"{'='*60}\n")
                for metric_name, r in boot_results.items():
                    pt_str = f"{r['point']:.4f}" if r['point'] is not None else "N/A"
                    if r['mean'] is not None:
                        f.write(f"\n  {metric_name}:\n")
                        f.write(f"    Point estimate:  {pt_str}\n")
                        f.write(f"    Bootstrap mean:  {r['mean']:.4f}\n")
                        f.write(f"    Bootstrap std:   {r['std']:.4f}\n")
                        f.write(f"    95% CI:          [{r['ci_lower']:.4f}, {r['ci_upper']:.4f}]\n")
                        f.write(f"    Successful runs: {r['n_ok']}/{args.n_bootstrap}\n")
                    else:
                        f.write(f"\n  {metric_name}: FAILED (point={pt_str})\n")

                f.write(f"\n{'='*60}\n")
                f.write(f"Pairwise Cox-based predicted curves:\n")
                f.write(f"{'='*60}\n")
                for s in cox_stats_list:
                    if s:
                        f.write(f"\n  {s['pct_label']} — threshold={s['threshold']:.0f}d\n")
                        f.write(f"    Early converters: n={s['n_early']}\n")
                        f.write(f"    Long survivors:   n={s['n_long']}\n")
                        f.write(f"    Dropped (ambiguous censored): n={s['n_dropped']}\n")
                        f.write(f"    Mann-Whitney U={s['mw_U']:.1f}, p={s['mw_p']:.6e}\n")
                        f.write(f"    Welch t={s['tt_t']:.3f}, p={s['tt_p']:.6e}\n")
                        f.write(f"    Predicted S(threshold): early={s['s_early_at_thresh']:.4f}, "
                                f"long={s['s_long_at_thresh']:.4f}, "
                                f"ΔS={s['s_long_at_thresh'] - s['s_early_at_thresh']:.4f}\n")

            print(f"Metrics written → {os.path.join(args.output_dir, 'metrics.txt')}")
        except Exception as e:
            print(f"Error writing metrics file: {e}")
    else:
        print(f"Training file {train_file} not found. Skipping AUC/Brier score calculation.")

# conda activate pretrain3d
# cd ./Tau_MRI_Survival/multimodalAD-main/ALBEF
# CUDA_VISIBLE_DEVICES=1 python test_pretrain3D_surface_survival.py
# CUDA_VISIBLE_DEVICES=1 python test_pretrain3D_surface_survival.py --checkpoint ./output/Pretrain3D_surface_survival_more_cos/checkpoint_54.pth
# CUDA_VISIBLE_DEVICES=1 python test_pretrain3D_surface_survival.py --checkpoint ./output/Pretrain3D_surface_survival_no_attention/checkpoint_49.pth

# CUDA_VISIBLE_DEVICES=1 python test_pretrain3D_surface_survival.py --config ./configs/Pretrain3D_surface_survival4.yaml --checkpoint ./output/Pretrain3D_surface_survival6/checkpoint_99.pth
# CUDA_VISIBLE_DEVICES=1 python test_pretrain3D_surface_survival.py --config ./Best/Pretrain3D_surface_survival.yaml --checkpoint ./Best/checkpoint_best.pth
# CUDA_VISIBLE_DEVICES=1 python test_pretrain3D_surface_survival.py --config ./configs/Pretrain3D_surface_survival7.yaml --checkpoint ./output/Pretrain3D_surface_survival12/checkpoint_102.pth

# CUDA_VISIBLE_DEVICES=1 python test_pretrain3D_surface_survival.py --config ./configs/test_train_surface_survival.yaml --output_dir ./output/test_train_surface_survival

#CUDA_VISIBLE_DEVICES=1 python test_pretrain3D_surface_survival.py --config ./configs/Pretrain3D_surface_survival_contrastive.yaml --checkpoint ./output/Pretrain3D_surface_survival_contrastive/checkpoint_40.pth

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='./configs/Pretrain3D_surface_survival.yaml')
    parser.add_argument('--checkpoint', default='./output/Pretrain3D_surface_survival/checkpoint_42.pth') 
    parser.add_argument('--output_dir', default='./output/test_surface_survival_more_cos3')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--distributed', default=False, type=bool)
    parser.add_argument('--world_size', default=1, type=int)
    parser.add_argument('--dist_url', default='env://')
    parser.add_argument('--n_bootstrap', default=1000, type=int,
                        help='Number of bootstrap resamples for CI estimation (default: 1000)')

    args = parser.parse_args()

    config = yaml.load(open(args.config, 'r'), Loader=yaml.Loader)

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    main(args, config)