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

import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist
from torch.utils.data import Dataset

from models.model_pretrain3D_surface_survival import SurvivalALBEF3D
import utils
from dataset import create_dataset3d, create_sampler, create_loader, create_dataset_surface, create_dataset_surfacetest
from scheduler import create_scheduler
from optim import create_optimizer

from sksurv.metrics import concordance_index_censored, concordance_index_ipcw, cumulative_dynamic_auc

import warnings
warnings.filterwarnings('ignore')


class SurvivalDatasetWrapper(Dataset):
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


# ============================================================
# Prediction collection (for per-epoch survival metrics)
# ============================================================
@torch.no_grad()
def collect_predictions(model, data_loader, device):
    """
    Run inference and collect risk scores, times, and events.
    
    Uses feature_extract + survival_head (same path as the test script)
    so this is always consistent with final evaluation.
    
    Returns:
        risk_scores: (N,) numpy array of predicted log-hazard risk scores
        times: (N,) numpy array of observed times
        events: (N,) numpy array of event indicators
    """
    model.eval()
    risk_scores_list = []
    times_list = []
    events_list = []

    for mri, pet, time_val, event in data_loader:
        mri = mri.to(device, non_blocking=True)
        pet = pet.to(device, non_blocking=True)

        mri_embeds, pet_embeds, fusion_out = model.feature_extract(mri, pet)
        fusion_cls = fusion_out.mean(dim=1)
        risk_score = model.survival_head(fusion_cls)

        risk_scores_list.append(risk_score.cpu().numpy())
        times_list.append(time_val.numpy())
        events_list.append(event.numpy())

    return (np.concatenate(risk_scores_list).flatten(),
            np.concatenate(times_list),
            np.concatenate(events_list))


def compute_survival_metrics(risk_scores_train, risk_scores_test, y_train, y_test, time_points):
    """
    Compute concordance index (IPCW) and mean cumulative/dynamic AUC.
    
    Args:
        risk_scores_train: (N_train,) risk scores on training set (for IPCW weighting)
        risk_scores_test:  (N_test,)  risk scores on test set
        y_train: structured array with ('Status', 'Survival_in_days')
        y_test:  structured array with ('Status', 'Survival_in_days')
        time_points: 1-D array of evaluation time points for AUC
        
    Returns:
        dict with 'c_index_ipcw' and 'mean_auc' (or None on failure)
    """
    metrics = {}

    try:
        c_index = concordance_index_ipcw(y_train, y_test, risk_scores_test)[0]
        metrics['c_index_ipcw'] = c_index
    except Exception as e:
        print(f"  WARNING: C-Index IPCW failed: {e}")
        metrics['c_index_ipcw'] = None

    try:
        auc_values, mean_auc = cumulative_dynamic_auc(y_train, y_test, risk_scores_test, time_points)
        metrics['mean_auc'] = mean_auc
    except Exception as e:
        print(f"  WARNING: Cumulative Dynamic AUC failed: {e}")
        metrics['mean_auc'] = None

    return metrics


# ============================================================
# Stage 1: Pretrain (alignment + reconstruction only)
# ============================================================
def train_pretrain(model, data_loader, optimizer, epoch, warmup_steps, device, scheduler, config):
    """Stage 1: Only alignment + reconstruction losses. Survival head is frozen."""
    model.train()
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=50, fmt='{value:.6f}'))
    metric_logger.add_meter('loss', utils.SmoothedValue(window_size=50, fmt='{value:.4f}'))
    metric_logger.add_meter('loss_align', utils.SmoothedValue(window_size=50, fmt='{value:.4f}'))
    metric_logger.add_meter('loss_recon', utils.SmoothedValue(window_size=50, fmt='{value:.4f}'))

    header = 'Pretrain Epoch: [{}]'.format(epoch)
    print_freq = 10
    step_size = 100
    warmup_iterations = warmup_steps * step_size

    alpha = config.get('pretrain_alpha', 1.0)
    beta = config.get('pretrain_beta', 1.0)

    for i, (mri, pet, time_val, event) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        optimizer.zero_grad()

        mri = mri.to(device, non_blocking=True)
        pet = pet.to(device, non_blocking=True)
        time_val = time_val.to(device, non_blocking=True)
        event = event.to(device, non_blocking=True)

        # gamma=0, delta=0, epsilon=0: all survival losses disabled during pretraining
        loss, loss_cox, loss_conc, loss_deepsurv, loss_align, loss_recon = model(
            mri, pet, time_val, event,
            alpha=alpha, beta=beta, gamma=0.0, delta=0.0, epsilon=0.0
        )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        metric_logger.update(loss=loss.item())
        metric_logger.update(loss_align=loss_align.item())
        metric_logger.update(loss_recon=loss_recon.item())
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])
        metric_logger.update(lr_head=optimizer.param_groups[1]["lr"])

        if epoch == 0 and i % step_size == 0 and i <= warmup_iterations:
            scheduler.step(i // step_size)

    print("Averaged pretrain stats:", metric_logger.global_avg())
    return {k: "{:.6f}".format(meter.global_avg) for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def validate_pretrain(model, data_loader, device, config):
    """Stage 1 validation: alignment + reconstruction only."""
    model.eval()
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('loss', utils.SmoothedValue(window_size=50, fmt='{value:.4f}'))
    metric_logger.add_meter('loss_align', utils.SmoothedValue(window_size=50, fmt='{value:.4f}'))
    metric_logger.add_meter('loss_recon', utils.SmoothedValue(window_size=50, fmt='{value:.4f}'))

    header = 'Pretrain Test:'
    alpha = config.get('pretrain_alpha', 1.0)
    beta = config.get('pretrain_beta', 1.0)

    for i, (mri, pet, time_val, event) in enumerate(metric_logger.log_every(data_loader, 10, header)):
        mri = mri.to(device, non_blocking=True)
        pet = pet.to(device, non_blocking=True)
        time_val = time_val.to(device, non_blocking=True)
        event = event.to(device, non_blocking=True)

        loss, _, _, _, loss_align, loss_recon = model(
            mri, pet, time_val, event,
            alpha=alpha, beta=beta, gamma=0.0, delta=0.0, epsilon=0.0
        )

        metric_logger.update(loss=loss.item())
        metric_logger.update(loss_align=loss_align.item())
        metric_logger.update(loss_recon=loss_recon.item())

    print("Averaged pretrain test stats:", metric_logger.global_avg())
    return {k: "{:.6f}".format(meter.global_avg) for k, meter in metric_logger.meters.items()}


# ============================================================
# Stage 2: Finetune (survival losses, encoder LR reduced)
# ============================================================
def train_finetune(model, data_loader, optimizer, epoch, device, config):
    """Stage 2: Cox + concordance + DeepSurv losses with optional small align/recon regularization."""
    model.train()
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=50, fmt='{value:.6f}'))
    metric_logger.add_meter('loss', utils.SmoothedValue(window_size=50, fmt='{value:.4f}'))
    metric_logger.add_meter('loss_cox', utils.SmoothedValue(window_size=50, fmt='{value:.4f}'))
    metric_logger.add_meter('loss_conc', utils.SmoothedValue(window_size=50, fmt='{value:.4f}'))
    metric_logger.add_meter('loss_deepsurv', utils.SmoothedValue(window_size=50, fmt='{value:.4f}'))
    metric_logger.add_meter('loss_align', utils.SmoothedValue(window_size=50, fmt='{value:.4f}'))
    metric_logger.add_meter('loss_recon', utils.SmoothedValue(window_size=50, fmt='{value:.4f}'))

    header = 'Finetune Epoch: [{}]'.format(epoch)
    print_freq = 10

    alpha = config.get('finetune_alpha', 0.1)     # small recon regularizer
    beta = config.get('finetune_beta', 0.5)        # keep alignment alive
    gamma = config.get('finetune_gamma', 3.0)      # cox loss
    delta = config.get('finetune_delta', 2.0)      # concordance loss
    epsilon = config.get('finetune_epsilon', 1.0)  # DeepSurv (pycox) loss

    for i, (mri, pet, time_val, event) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        optimizer.zero_grad()

        mri = mri.to(device, non_blocking=True)
        pet = pet.to(device, non_blocking=True)
        time_val = time_val.to(device, non_blocking=True)
        event = event.to(device, non_blocking=True)

        loss, loss_cox, loss_conc, loss_deepsurv, loss_align, loss_recon = model(
            mri, pet, time_val, event,
            alpha=alpha, beta=beta, gamma=gamma, delta=delta, epsilon=epsilon
        )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        metric_logger.update(loss=loss.item())
        metric_logger.update(loss_cox=loss_cox.item())
        metric_logger.update(loss_conc=loss_conc.item())
        metric_logger.update(loss_deepsurv=loss_deepsurv.item())
        metric_logger.update(loss_align=loss_align.item())
        metric_logger.update(loss_recon=loss_recon.item())
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])
        metric_logger.update(lr_head=optimizer.param_groups[1]["lr"])

    print("Averaged finetune stats:", metric_logger.global_avg())
    return {k: "{:.6f}".format(meter.global_avg) for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def validate_finetune(model, data_loader, device, config):
    """Stage 2 validation."""
    model.eval()
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('loss', utils.SmoothedValue(window_size=50, fmt='{value:.4f}'))
    metric_logger.add_meter('loss_cox', utils.SmoothedValue(window_size=50, fmt='{value:.4f}'))
    metric_logger.add_meter('loss_conc', utils.SmoothedValue(window_size=50, fmt='{value:.4f}'))
    metric_logger.add_meter('loss_deepsurv', utils.SmoothedValue(window_size=50, fmt='{value:.4f}'))
    metric_logger.add_meter('loss_align', utils.SmoothedValue(window_size=50, fmt='{value:.4f}'))
    metric_logger.add_meter('loss_recon', utils.SmoothedValue(window_size=50, fmt='{value:.4f}'))

    header = 'Finetune Test:'

    alpha = config.get('finetune_alpha', 0.1)
    beta = config.get('finetune_beta', 0.5)
    gamma = config.get('finetune_gamma', 3.0)
    delta = config.get('finetune_delta', 2.0)
    epsilon = config.get('finetune_epsilon', 1.0)

    for i, (mri, pet, time_val, event) in enumerate(metric_logger.log_every(data_loader, 10, header)):
        mri = mri.to(device, non_blocking=True)
        pet = pet.to(device, non_blocking=True)
        time_val = time_val.to(device, non_blocking=True)
        event = event.to(device, non_blocking=True)

        loss, loss_cox, loss_conc, loss_deepsurv, loss_align, loss_recon = model(
            mri, pet, time_val, event,
            alpha=alpha, beta=beta, gamma=gamma, delta=delta, epsilon=epsilon
        )

        metric_logger.update(loss=loss.item())
        metric_logger.update(loss_cox=loss_cox.item())
        metric_logger.update(loss_conc=loss_conc.item())
        metric_logger.update(loss_deepsurv=loss_deepsurv.item())
        metric_logger.update(loss_align=loss_align.item())
        metric_logger.update(loss_recon=loss_recon.item())

    print("Averaged finetune test stats:", metric_logger.global_avg())
    return {k: "{:.6f}".format(meter.global_avg) for k, meter in metric_logger.meters.items()}


def create_finetune_optimizer(model, config):
    """
    Create optimizer with differential learning rates:
      - Encoders (pretrained): low LR to preserve learned representations
      - Fusion + survival head (new/random): higher LR
    """
    ft_config = config.get('finetune_optimizer', {})
    base_lr = ft_config.get('lr', 1e-4)
    encoder_lr_scale = config.get('encoder_lr_scale', 0.1)  # 10x lower for encoders
    weight_decay = ft_config.get('weight_decay', 0.05)

    encoder_params = []
    head_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if 'mri_encoder' in name or 'pet_encoder' in name or \
           'mri_proj' in name or 'pet_proj' in name or \
           'mri_decoder' in name or 'pet_decoder' in name:
            encoder_params.append(param)
        else:
            head_params.append(param)

    param_groups = [
        {'params': encoder_params, 'lr': base_lr * encoder_lr_scale, 'name': 'encoder'},
        {'params': head_params, 'lr': base_lr, 'name': 'head'},
    ]

    print(f"Finetune optimizer: encoder LR={base_lr * encoder_lr_scale:.6f}, "
          f"head LR={base_lr:.6f}, weight_decay={weight_decay}")
    print(f"  encoder params: {sum(p.numel() for p in encoder_params)}")
    print(f"  head params: {sum(p.numel() for p in head_params)}")

    optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
    return optimizer


def main(args, config):
    utils.init_distributed_mode(args)
    device = torch.device(args.device)

    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    cudnn.benchmark = True

    # ---- Datasets ----
    print("Creating train dataset...")
    base_dataset = create_dataset_surface('pretrain', config)
    train_file = config.get('train_file', 'ADNI_survival_train.csv')
    df = pd.read_csv(train_file)
    df = df[df['sub'] != 'sub']
    dataset = SurvivalDatasetWrapper(base_dataset, df)
    data_loader = create_loader([dataset], [None], batch_size=[config['batch_size']],
                    num_workers=[4], is_trains=[True], collate_fns=[None])[0]

    print("Creating test dataset...")
    base_test_dataset = create_dataset_surfacetest('test', config)
    df_test = pd.read_csv(config['test_file'])
    df_test = df_test[df_test['sub'] != 'sub']
    test_dataset = SurvivalDatasetWrapper(base_test_dataset, df_test)
    test_loader = create_loader([test_dataset], [None], batch_size=[config['batch_size']],
                    num_workers=[4], is_trains=[False], collate_fns=[None])[0]

    # Non-shuffling training loader for metric computation (no augmentation, deterministic)
    print("Creating train eval loader (no shuffle, for metric computation)...")
    train_eval_loader = create_loader([dataset], [None], batch_size=[config['batch_size']],
                    num_workers=[4], is_trains=[False], collate_fns=[None])[0]

    # ---- Structured survival arrays for sksurv metrics ----
    y_train = np.zeros(len(dataset), dtype=[('Status', '?'), ('Survival_in_days', '<f8')])
    y_train['Status'] = dataset.event.astype(bool)
    y_train['Survival_in_days'] = dataset.time.astype(np.float64)

    y_test = np.zeros(len(test_dataset), dtype=[('Status', '?'), ('Survival_in_days', '<f8')])
    y_test['Status'] = test_dataset.event.astype(bool)
    y_test['Survival_in_days'] = test_dataset.time.astype(np.float64)

    times_converted = y_test['Survival_in_days'][y_test['Status'] == 1]

    # Time points for cumulative/dynamic AUC evaluation
    times_min = max(times_converted.min(), y_train['Survival_in_days'].min())
    times_max = min(times_converted.max(), y_train['Survival_in_days'].max())
    time_points = np.linspace(times_min + 1, min(2190, times_max - 1), 20)
    print(f"Survival metric time points: {len(time_points)} points from "
          f"{time_points[0]:.0f} to {time_points[-1]:.0f} days")

    # ---- Model ----
    print("Creating model...")
    model = SurvivalALBEF3D(patch_size=config['patch_size'], config=config, class_num=3)
    model = model.to(device)

    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location='cpu')
        state_dict = checkpoint['model']
        model.load_state_dict(state_dict, strict=False)
        print('Loaded checkpoint from %s' % args.checkpoint)

    start_time = time.time()

    # ================================================================
    # STAGE 1: PRETRAIN (alignment + reconstruction)
    # ================================================================
    pretrain_epochs = config.get('pretrain_epochs', 30)
    print(f"\n{'='*60}")
    print(f"STAGE 1: PRETRAINING ({pretrain_epochs} epochs)")
    print(f"  Losses: alignment (beta={config.get('pretrain_beta', 1.0)}) + "
          f"reconstruction (alpha={config.get('pretrain_alpha', 1.0)})")
    print(f"  Survival head: FROZEN")
    print(f"{'='*60}\n")

    # Freeze survival head and fusion during pretraining
    for name, param in model.named_parameters():
        if 'survival_head' in name or 'modal_fusion' in name:
            param.requires_grad = False

    # Pretrain optimizer and scheduler
    arg_opt = utils.AttrDict(config['pretrain_optimizer'])
    pretrain_optimizer = create_optimizer(arg_opt, model)
    pretrain_sched_config = utils.AttrDict(config['pretrain_schedular'])
    pretrain_scheduler, _ = create_scheduler(pretrain_sched_config, pretrain_optimizer)

    pretrain_warmup = config['pretrain_schedular'].get('warmup_epochs', 3)
    best_pretrain_loss = float('inf')

    for epoch in range(pretrain_epochs):
        if epoch > 0:
            pretrain_scheduler.step(epoch + pretrain_warmup)

        train_stats = train_pretrain(model, data_loader, pretrain_optimizer, epoch,
                                     pretrain_warmup, device, pretrain_scheduler, config)
        test_stats = validate_pretrain(model, test_loader, device, config)

        if utils.is_main_process():
            log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                         **{f'test_{k}': v for k, v in test_stats.items()},
                         'epoch': epoch, 'stage': 'pretrain'}

            current_loss = float(test_stats['loss'])
            if current_loss < best_pretrain_loss:
                best_pretrain_loss = current_loss
                print(f"  New best pretrain model at epoch {epoch} "
                      f"(loss={best_pretrain_loss:.4f})")
                save_obj = {
                    'model': model.state_dict(),
                    'optimizer': pretrain_optimizer.state_dict(),
                    'config': config,
                    'epoch': epoch,
                    'stage': 'pretrain',
                }
                path = os.path.join(args.output_dir, 'checkpoint_pretrain_best.pth')
                tmp_path = path + '.tmp'
                torch.save(save_obj, tmp_path)
                os.replace(tmp_path, path)

            with open(os.path.join(args.output_dir, "log.txt"), "a") as f:
                f.write(json.dumps(log_stats) + "\n")

    # ================================================================
    # STAGE 2: FINETUNE (survival prediction)
    # ================================================================
    finetune_epochs = config.get('finetune_epochs', 60)
    patience = config.get('early_stop_patience', 15)

    print(f"\n{'='*60}")
    print(f"STAGE 2: FINETUNING ({finetune_epochs} epochs, patience={patience})")
    print(f"  Losses: cox (gamma={config.get('finetune_gamma', 3.0)}) + "
          f"concordance (delta={config.get('finetune_delta', 2.0)}) + "
          f"deepsurv (epsilon={config.get('finetune_epsilon', 1.0)}) + "
          f"align (beta={config.get('finetune_beta', 0.5)}) + "
          f"recon (alpha={config.get('finetune_alpha', 0.1)})")
    print(f"  Encoder LR scale: {config.get('encoder_lr_scale', 0.1)}x")
    print(f"  Survival metrics: C-Index IPCW + Mean Cumulative/Dynamic AUC per epoch")
    print(f"{'='*60}\n")

    # Load best pretrain checkpoint
    pretrain_ckpt_path = os.path.join(args.output_dir, 'checkpoint_pretrain_best.pth')
    if os.path.exists(pretrain_ckpt_path):
        try:
            print(f"Loading best pretrain checkpoint...")
            ckpt = torch.load(pretrain_ckpt_path, map_location='cpu')
            model.load_state_dict(ckpt['model'], strict=False)
            print("  Successfully loaded pretrain checkpoint")
        except Exception as e:
            print(f"  WARNING: Failed to load pretrain checkpoint: {e}")
            print(f"  Continuing with current model state (end of pretrain loop)")
    else:
        print("WARNING: No pretrain checkpoint found, finetuning from current state")

    # Unfreeze everything for finetuning
    for param in model.parameters():
        param.requires_grad = True

    # Create optimizer with differential LR
    finetune_optimizer = create_finetune_optimizer(model, config)

    # Finetune scheduler
    ft_sched_config = config.get('finetune_schedular', config.get('finetune_scheduler', {}))
    ft_sched_config = utils.AttrDict(ft_sched_config)
    finetune_scheduler, _ = create_scheduler(ft_sched_config, finetune_optimizer)

    # Sigma annealing for concordance loss
    sigma_start = config.get('sigma_start', 1.0)
    sigma_end = config.get('sigma_end', 0.1)

    best_test_cox = float('inf')
    best_c_index = 0.0
    best_mean_auc = 0.0
    epochs_without_improvement = 0

    for epoch in range(finetune_epochs):
        if epoch > 0:
            finetune_scheduler.step(epoch)
            if epoch <= 3:
                print(f"  Scheduler step {epoch}: encoder_lr={finetune_optimizer.param_groups[0]['lr']:.8f}, "f"head_lr={finetune_optimizer.param_groups[1]['lr']:.8f}")


        # Anneal concordance sigma
        progress = epoch / max(finetune_epochs - 1, 1)
        current_sigma = sigma_start * (sigma_end / sigma_start) ** progress
        model.concordance_sigma.fill_(current_sigma)

        train_stats = train_finetune(model, data_loader, finetune_optimizer, epoch, device, config)
        test_stats = validate_finetune(model, test_loader, device, config)

        # ---- Per-epoch survival metrics ----
        risk_scores_train, _, _ = collect_predictions(model, train_eval_loader, device)
        risk_scores_test, _, _ = collect_predictions(model, test_loader, device)
        surv_metrics = compute_survival_metrics(
            risk_scores_train, risk_scores_test, y_train, y_test, time_points
        )

        c_index_ipcw = surv_metrics['c_index_ipcw']
        mean_auc = surv_metrics['mean_auc']

        c_str = f"{c_index_ipcw:.4f}" if c_index_ipcw is not None else "N/A"
        auc_str = f"{mean_auc:.4f}" if mean_auc is not None else "N/A"
        print(f"  Epoch {epoch} Survival Metrics:  "
              f"C-Index(IPCW)={c_str}  Mean-AUC={auc_str}")

        if utils.is_main_process():
            log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                         **{f'test_{k}': v for k, v in test_stats.items()},
                         'epoch': pretrain_epochs + epoch,
                         'finetune_epoch': epoch,
                         'stage': 'finetune',
                         'sigma': f'{current_sigma:.4f}',
                         'test_c_index_ipcw': f"{c_index_ipcw:.6f}" if c_index_ipcw is not None else None,
                         'test_mean_auc': f"{mean_auc:.6f}" if mean_auc is not None else None}

            # current_cox = float(test_stats['loss_cox'])
            current_c_index = c_index_ipcw if c_index_ipcw is not None else 0.0

            save_obj = {
                'model': model.state_dict(),
                'optimizer': finetune_optimizer.state_dict(),
                'lr_scheduler': finetune_scheduler.state_dict(),
                'config': config,
                'epoch': pretrain_epochs + epoch,
                'finetune_epoch': epoch,
            }

            # Save every epoch
            path = os.path.join(args.output_dir, 'checkpoint_%02d.pth' % (pretrain_epochs + epoch))
            tmp_path = path + '.tmp'
            torch.save(save_obj, tmp_path)
            os.replace(tmp_path, path)

            # Track best
            if current_c_index > best_c_index:
                best_c_index = current_c_index
                epochs_without_improvement = 0
                print(f"  * New best at finetune epoch {epoch}: "
                      f"C-Index={best_c_index:.4f}, "
                      f"Mean-AUC={auc_str}, sigma={current_sigma:.4f}")
                path = os.path.join(args.output_dir, 'checkpoint_best.pth')
                tmp_path = path + '.tmp'
                torch.save(save_obj, tmp_path)
                os.replace(tmp_path, path)
            else:
                epochs_without_improvement += 1

            with open(os.path.join(args.output_dir, "log.txt"), "a") as f:
                f.write(json.dumps(log_stats) + "\n")

            # Early stopping
            if epochs_without_improvement >= patience:
                print(f"\n  Early stopping at finetune epoch {epoch} "
                      f"(no improvement for {patience} epochs)")
                print(f"  Best test Cox loss: {best_test_cox:.4f}")
                print(f"  Best C-Index (IPCW): {best_c_index:.4f}")
                print(f"  Best Mean AUC: {best_mean_auc:.4f}")
                break

    total_time = time.time() - start_time
    print(f'\nTotal training time: {str(datetime.timedelta(seconds=int(total_time)))}')
    print(f'Best test Cox loss: {best_test_cox:.4f}')
    print(f'Best C-Index (IPCW): {best_c_index:.4f}')
    print(f'Best Mean Cumulative/Dynamic AUC: {best_mean_auc:.4f}')

# cd ./Tau_MRI_Survival/multimodalAD-main/ALBEF
# conda activate pretrain3d
# CUDA_VISIBLE_DEVICES=0,3 torchrun --nproc_per_node=2 Pretrain3D_surface_survival.py --checkpoint ./output/Pretrain3D_surface_survival_more_cos/checkpoint_54.pth
# CUDA_VISIBLE_DEVICES=1,2 torchrun --nproc_per_node=2 Pretrain3D_surface_survival.py --checkpoint ./output/Pretrain3D_surface_survival_exclude_AD/checkpoint_40.pth
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='./configs/Pretrain3D_surface_survival_no_attention.yaml')
    parser.add_argument('--checkpoint', default='')
    parser.add_argument('--output_dir', default='./output/Pretrain3D_surface_survival_no_attention')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--world_size', default=1, type=int)
    parser.add_argument('--dist_url', default='env://')
    parser.add_argument('--distributed', default=False, type=bool)

    args = parser.parse_args()
    config = yaml.load(open(args.config, 'r'), Loader=yaml.Loader)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    main(args, config)
