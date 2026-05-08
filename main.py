# ============================================================
# Fashion-MNIST Classification Pipeline
# ResNet34(pretrained) + ConvNeXt-Tiny(pretrained)
# + 5-Fold CV + TTA + Stacking
# ============================================================

import os, random, gc
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

import torchvision
import torchvision.transforms as T

# ---------------- CFG ----------------
class CFG:
    mode = "FULL"  # "FAST"/"FULL"
    seed = 2025

    folds_full = 5
    folds_fast = 1

    epochs_r34_full = 22
    epochs_cnv_full = 18

    epochs_r34_fast = 1
    epochs_cnv_fast = 1

    batch_r34 = 96
    batch_cnv = 80

    lr_backbone = 1.4e-4
    lr_head_mul = 6.0
    weight_decay = 1e-3

    label_smooth = 0.02
    mixup_p = 0.15
    mixup_alpha = 0.12

    amp = True
    num_workers = 2
    pin_memory = True
    size = 112

    # OOF TTA
    oof_do_hflip = True
    oof_do_shift = True
    oof_shift_mode = "4dir"
    oof_shift_pxs = [1]
    oof_flip_shifts = False

    # TEST TTA
    test_tta_preset = "safe"   # "safe" or "heavy"
    also_run_heavy_test_tta = False

    safe_do_hflip = True
    safe_do_shift = False
    safe_shift_mode = "4dir"
    safe_shift_pxs = []
    safe_flip_shifts = False

    heavy_do_hflip = True
    heavy_do_shift = True
    heavy_shift_mode = "4dir"
    heavy_shift_pxs = [1, 2]
    heavy_flip_shifts = True

    # Post
    do_temp_alpha_logits = True
    do_stacking_logits = True
    do_stacking_prob = False

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CFG.folds = CFG.folds_fast if CFG.mode == "FAST" else CFG.folds_full
CFG.epochs_r34 = CFG.epochs_r34_fast if CFG.mode == "FAST" else CFG.epochs_r34_full
CFG.epochs_cnv = CFG.epochs_cnv_fast if CFG.mode == "FAST" else CFG.epochs_cnv_full

# ---------------- Seed ----------------
def set_seed(s=42):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

set_seed(CFG.seed)

# ---------------- AMP helper ----------------
def make_amp(enabled: bool):
    use_new = hasattr(torch, "amp") and hasattr(torch.amp, "autocast") and hasattr(torch.amp, "GradScaler")
    if use_new:
        scaler = torch.amp.GradScaler("cuda", enabled=enabled and DEVICE.type == "cuda")
        def autocast_ctx():
            return torch.amp.autocast("cuda", enabled=enabled and DEVICE.type == "cuda")
        return scaler, autocast_ctx
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=enabled and DEVICE.type == "cuda")
        def autocast_ctx():
            return torch.cuda.amp.autocast(enabled=enabled and DEVICE.type == "cuda")
        return scaler, autocast_ctx

# ---------------- DATA LOAD ----------------
def load_data():
    DATA_DIR = Path("./data")
    if not DATA_DIR.exists():
        DATA_DIR = Path(".")
    
    train_path = DATA_DIR / "train.csv"
    test_path = DATA_DIR / "test.csv"
    
    if not train_path.exists():
        print(f"Error: {train_path} not found. Please place your data in ./data/ or current directory.")
        exit(1)
        
    train_df = pd.read_csv(train_path)
    test_df  = pd.read_csv(test_path)

    pixel_cols = [c for c in train_df.columns if c.startswith("pixel")]
    X = train_df[pixel_cols].values.reshape(-1, 28, 28).astype(np.uint8)
    y = train_df["label"].values.astype(np.int64)

    X_test = test_df[pixel_cols].values.reshape(-1, 28, 28).astype(np.uint8)
    test_ids = test_df["id"].values if "id" in test_df.columns else np.arange(len(test_df))
    
    return X, y, X_test, test_ids

# ---------------- DATASET ----------------
class FashionDS(Dataset):
    def __init__(self, imgs, labels=None, transform=None):
        self.imgs = imgs
        self.labels = labels
        self.transform = transform
    def __len__(self): return len(self.imgs)
    def __getitem__(self, idx):
        img = self.imgs[idx]
        img = T.functional.to_pil_image(img)
        if self.transform:
            img = self.transform(img)
        if self.labels is None:
            return img
        return img, self.labels[idx]

# ---------------- Transforms ----------------
IMN_MEAN = [0.485, 0.456, 0.406]
IMN_STD  = [0.229, 0.224, 0.225]
SZ = int(CFG.size)

train_tf = T.Compose([
    T.RandomResizedCrop(SZ, scale=(0.80, 1.00), ratio=(0.90, 1.10), interpolation=T.InterpolationMode.BILINEAR),
    T.RandomHorizontalFlip(p=0.5),
    T.RandomAffine(degrees=10, translate=(0.06, 0.06), scale=(0.90, 1.10)),
    T.ToTensor(),
    T.Lambda(lambda x: x.repeat(3,1,1)),
    T.Normalize(mean=IMN_MEAN, std=IMN_STD),
    T.RandomErasing(p=0.10, scale=(0.02, 0.12)),
])

valid_tf = T.Compose([
    T.Resize(SZ, interpolation=T.InterpolationMode.BILINEAR),
    T.ToTensor(),
    T.Lambda(lambda x: x.repeat(3,1,1)),
    T.Normalize(mean=IMN_MEAN, std=IMN_STD),
])

# ---------------- Models ----------------
def build_resnet34(num_classes=10):
    try:
        weights = torchvision.models.ResNet34_Weights.DEFAULT
        m = torchvision.models.resnet34(weights=weights)
    except Exception:
        m = torchvision.models.resnet34(pretrained=True)
    in_features = m.fc.in_features
    m.fc = nn.Linear(in_features, num_classes)
    return m

def build_convnext_tiny(num_classes=10):
    try:
        weights = torchvision.models.ConvNeXt_Tiny_Weights.DEFAULT
        m = torchvision.models.convnext_tiny(weights=weights)
    except Exception:
        m = torchvision.models.convnext_tiny(pretrained=True)
    in_features = m.classifier[-1].in_features
    m.classifier[-1] = nn.Linear(in_features, num_classes)
    return m

# ---------------- MixUp ----------------
def apply_mixup(model, x, y, criterion, p, alpha):
    if np.random.rand() < p:
        lam = np.random.beta(alpha, alpha)
        idx = torch.randperm(x.size(0), device=x.device)
        x2 = x[idx]
        y2 = y[idx]
        x_mix = lam * x + (1 - lam) * x2
        out = model(x_mix)
        loss = lam * criterion(out, y) + (1 - lam) * criterion(out, y2)
        return loss, out
    out = model(x)
    loss = criterion(out, y)
    return loss, out

# ---------------- Utils ----------------
@torch.no_grad()
def eval_acc(model, loader):
    model.eval()
    preds, targs = [], []
    for xb, yb in loader:
        xb = xb.to(DEVICE, non_blocking=True)
        yb = yb.to(DEVICE, non_blocking=True).long()
        out = model(xb)
        preds.append(out.argmax(1).cpu().numpy())
        targs.append(yb.cpu().numpy())
    return accuracy_score(np.concatenate(targs), np.concatenate(preds))

@torch.no_grad()
def shift_tensor_xy(x, dx=0, dy=0):
    if dx == 0 and dy == 0:
        return x
    b, c, h, w = x.shape
    padx = abs(dx)
    pady = abs(dy)
    xpad = F.pad(x, (padx, padx, pady, pady), mode="reflect")
    x0 = padx + dx
    y0 = pady + dy
    return xpad[:, :, y0:y0+h, x0:x0+w]

def _shift_offsets(mode, px):
    if px <= 0: return [(0,0)]
    if mode == "4dir": return [(0,0), (px,0), (-px,0), (0,px), (0,-px)]
    return [(0,0)]

@torch.no_grad()
def predict_logits_tta(model, loader, do_hflip=True, do_shift=False, shift_mode="4dir", shift_px=1, include_flip_shifts=False):
    model.eval()
    outs = []
    for batch in loader:
        if isinstance(batch, (tuple, list)): xb = batch[0]
        else: xb = batch
        xb = xb.to(DEVICE, non_blocking=True)
        variants = [xb]
        if do_hflip: variants.append(torch.flip(xb, dims=[3]))
        if do_shift and shift_px > 0:
            offsets = _shift_offsets(shift_mode, shift_px)
            for dx, dy in offsets:
                if dx == 0 and dy == 0: continue
                xs = shift_tensor_xy(xb, dx=dx, dy=dy)
                variants.append(xs)
                if include_flip_shifts and do_hflip:
                    variants.append(torch.flip(xs, dims=[3]))
        logits_sum = 0.0
        for v in variants:
            logits_sum = logits_sum + model(v)
        logits = logits_sum / float(len(variants))
        outs.append(logits.float().cpu().numpy())
    return np.concatenate(outs, axis=0)

@torch.no_grad()
def predict_logits_tta_multi_px(model, loader, do_hflip, do_shift, shift_mode, shift_pxs, include_flip_shifts):
    if (not do_shift) or (shift_pxs is None) or (len(shift_pxs) == 0):
        return predict_logits_tta(model, loader, do_hflip=do_hflip, do_shift=False, shift_mode=shift_mode, shift_px=0, include_flip_shifts=include_flip_shifts)
    acc = None
    for px in shift_pxs:
        cur = predict_logits_tta(model, loader, do_hflip=do_hflip, do_shift=True, shift_mode=shift_mode, shift_px=int(px), include_flip_shifts=include_flip_shifts)
        acc = cur if acc is None else (acc + cur)
    return acc / float(len(shift_pxs))

def softmax_np(x):
    x = x - x.max(axis=1, keepdims=True)
    ex = np.exp(x)
    return ex / (ex.sum(axis=1, keepdims=True) + 1e-12)

# ---------------- Training Logic ----------------
def train_pretrained(model, head_module_name, train_loader, val_loader, epochs, lr_backbone, head_mul, weight_decay, name="MODEL"):
    model = model.to(DEVICE)
    head_params, backbone_params = [], []
    for n, p in model.named_parameters():
        if head_module_name in n: head_params.append(p)
        else: backbone_params.append(p)

    optimizer = optim.AdamW([
        {"params": backbone_params, "lr": lr_backbone},
        {"params": head_params, "lr": lr_backbone * head_mul},
    ], weight_decay=weight_decay)

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=CFG.label_smooth)
    scaler, autocast_ctx = make_amp(CFG.amp)

    best_acc, best_state = -1.0, None
    for ep in range(1, epochs + 1):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE, non_blocking=True), yb.to(DEVICE, non_blocking=True).long()
            optimizer.zero_grad(set_to_none=True)
            with autocast_ctx():
                loss, out = apply_mixup(model, xb, yb, criterion, CFG.mixup_p, CFG.mixup_alpha)
            if CFG.amp and DEVICE.type == "cuda":
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward(); optimizer.step()
            total_loss += float(loss.item())
            correct += (out.argmax(1) == yb).sum().item()
            total += yb.size(0)
        scheduler.step()
        va_acc = eval_acc(model, val_loader)
        if va_acc > best_acc:
            best_acc = va_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"[{name}] Ep {ep:02d}/{epochs} | va_acc={va_acc*100:.2f}% | best={best_acc*100:.2f}%")
    model.load_state_dict(best_state)
    return model, best_acc

# ---------------- MAIN ----------------
if __name__ == "__main__":
    X, y, X_test, test_ids = load_data()
    skf = StratifiedKFold(n_splits=CFG.folds, shuffle=True, random_state=CFG.seed)
    splits = list(skf.split(X, y))

    oof_logits_r34 = np.zeros((len(X), 10), dtype=np.float32)
    oof_logits_cnv = np.zeros((len(X), 10), dtype=np.float32)
    test_logits_r34_sum = np.zeros((len(X_test), 10), dtype=np.float32)
    test_logits_cnv_sum = np.zeros((len(X_test), 10), dtype=np.float32)

    for fold, (tr_idx, va_idx) in enumerate(splits, start=1):
        print(f"\n---- Fold {fold}/{CFG.folds} ----")
        train_ds = FashionDS(X[tr_idx], y[tr_idx], transform=train_tf)
        val_ds   = FashionDS(X[va_idx], y[va_idx], transform=valid_tf)
        
        # Training ResNet34
        m_r34 = build_resnet34()
        m_r34, _ = train_pretrained(m_r34, "fc", 
            DataLoader(train_ds, batch_size=CFG.batch_r34, shuffle=True, num_workers=CFG.num_workers),
            DataLoader(val_ds, batch_size=CFG.batch_r34*2, num_workers=CFG.num_workers),
            CFG.epochs_r34, CFG.lr_backbone, CFG.lr_head_mul, CFG.weight_decay, "R34")
        
        oof_logits_r34[va_idx] = predict_logits_tta_multi_px(m_r34, DataLoader(val_ds, batch_size=CFG.batch_r34*2), 
            CFG.oof_do_hflip, CFG.oof_do_shift, CFG.oof_shift_mode, CFG.oof_shift_pxs, CFG.oof_flip_shifts)
        
        test_logits_r34_sum += predict_logits_tta_multi_px(m_r34, DataLoader(FashionDS(X_test, transform=valid_tf), batch_size=CFG.batch_r34*2),
            CFG.safe_do_hflip, CFG.safe_do_shift, CFG.safe_shift_mode, [], False) / CFG.folds
        
        del m_r34; gc.collect(); torch.cuda.empty_cache()

        # Training ConvNeXt
        m_cnv = build_convnext_tiny()
        m_cnv, _ = train_pretrained(m_cnv, "classifier",
            DataLoader(train_ds, batch_size=CFG.batch_cnv, shuffle=True, num_workers=CFG.num_workers),
            DataLoader(val_ds, batch_size=CFG.batch_cnv*2, num_workers=CFG.num_workers),
            CFG.epochs_cnv, CFG.lr_backbone, CFG.lr_head_mul, CFG.weight_decay, "CNV")
        
        oof_logits_cnv[va_idx] = predict_logits_tta_multi_px(m_cnv, DataLoader(val_ds, batch_size=CFG.batch_cnv*2),
            CFG.oof_do_hflip, CFG.oof_do_shift, CFG.oof_shift_mode, CFG.oof_shift_pxs, CFG.oof_flip_shifts)
            
        test_logits_cnv_sum += predict_logits_tta_multi_px(m_cnv, DataLoader(FashionDS(X_test, transform=valid_tf), batch_size=CFG.batch_cnv*2),
            CFG.safe_do_hflip, CFG.safe_do_shift, CFG.safe_shift_mode, [], False) / CFG.folds
            
        del m_cnv; gc.collect(); torch.cuda.empty_cache()

    print("\nTraining Complete. Saving results...")
    # (Simplified Ensemble for the script)
    final_test_logits = 0.5 * test_logits_r34_sum + 0.5 * test_logits_cnv_sum
    sub = pd.DataFrame({"id": test_ids, "label": final_test_logits.argmax(1)})
    sub.to_csv("submission_best.csv", index=False)
    print("Done.")
