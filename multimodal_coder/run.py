# run.py
import argparse
import os
import torch

from .data_loader import MultiModalDataset
from .train import (
    run_cross_validation,
    run_test,
    run_train_val_test,
)

parser = argparse.ArgumentParser()

# =========================
# 1) Mode / I/O
# =========================
# mode:
#   - cv: K-fold cross-validation (recommended for reporting mean±std across folds)
#   - test: evaluation-only; load a trained checkpoint and run once on the provided dataset
#   - Train_Val_Test: one-time fixed split into train/val/test, then train and report metrics
parser.add_argument("--mode", choices=["cv", "test", "Train_Val_Test"], required=True)
parser.add_argument("--output", required=True)
parser.add_argument(
    "--model_path",
    type=str,
    default=None,
    help="Required only for test mode: path to a trained checkpoint (e.g., best_model.pt).",
)

# =========================
# 2) Data paths
# =========================
parser.add_argument("--omics", required=True)
parser.add_argument("--wsi", required=True)
parser.add_argument("--labels", required=True)
parser.add_argument(
    "--omics2",
    type=str,
    default=None,
    help="Path to the second omics feature file. Required if --use_second_omics=1.",
)

# =========================
# 3) Train / CV basics
# =========================
parser.add_argument("--epochs", type=int, default=150)
parser.add_argument("--batch_size", type=int, default=32)
parser.add_argument("--lr", type=float, default=1e-3)

# cv
parser.add_argument("--folds", type=int, default=10)

# =========================
# 4) Train_Val_Test split (only used when mode=Train_Val_Test)
# =========================
parser.add_argument("--test_size", type=float, default=0.2)
parser.add_argument("--val_size", type=float, default=0.2)
parser.add_argument("--split_seed", type=int, default=42)

# =========================
# 5) Early stopping (consumed inside train.py)
# =========================
# patience: used by Train_Val_Test (e.g., binary AUPRC-based selection in your pipeline)
# cv_patience: used by cv mode early stopping
parser.add_argument("--patience", type=int, default=15)
parser.add_argument("--cv_patience", type=int, default=30)
parser.add_argument("--min_delta", type=float, default=1e-4)

# =========================
# 6) Model hyperparameters
# =========================
parser.add_argument("--d_model", type=int, default=64)
parser.add_argument("--d_ff", type=int, default=128)
parser.add_argument("--n_heads", type=int, default=8)
parser.add_argument("--n_layers", type=int, default=2)
parser.add_argument("--dropout", type=float, default=0.1)
parser.add_argument("--gcn_hidden_dim", type=int, default=64)
parser.add_argument("--contrastive_weight", type=float, default=0.2)

# =========================
# 7) Ablation switches (0/1)
# =========================
# These switches define the "full" model vs ablation/variants.
# IMPORTANT (as enforced below):
#   - Any non-full configuration is treated as an ablation/variant.
#   - Ablations/variants are only allowed in cv mode (mode=cv).
parser.add_argument("--use_contrastive", type=int, default=1)
parser.add_argument("--use_fuser", type=int, default=1)
parser.add_argument("--use_cross_attn", type=int, default=1)
parser.add_argument(
    "--use_second_omics",
    type=int,
    default=0,
    help=(
        "0/1: enable a second omics modality. Current implementation constraint: "
        "if use_second_omics=1, then use_cross_attn must be 0, and --omics2 must be provided."
    ),
)

# Parse args
args = parser.parse_args()

# Convert 0/1 into bool
args.use_contrastive = bool(args.use_contrastive)
args.use_fuser = bool(args.use_fuser)
args.use_cross_attn = bool(args.use_cross_attn)
args.use_second_omics = bool(args.use_second_omics)

# =========================
# 8) Sanity checks / constraints
# =========================
# test mode must provide a checkpoint
if args.mode == "test":
    if not args.model_path:
        raise ValueError("In test mode, --model_path must be provided.")

# If enabling the second omics, --omics2 is required
if args.use_second_omics and (args.omics2 is None):
    raise ValueError(
        "use_second_omics=1 but --omics2 was not provided. Example:\n"
        "  --omics2 /path/to/second_omics.csv"
    )

# Current implementation constraint: tri-omics mode does not support cross-attention
# (omics + WSI + omics2) must run with use_cross_attn=0
if args.use_second_omics and args.use_cross_attn:
    raise ValueError("Constraint: if use_second_omics=1, then use_cross_attn must be 0.")

# Define what "full model" means in this codebase
# Full model = contrastive + fuser + cross-attention, and NOT using second omics
is_full_model = (
    args.use_contrastive is True
    and args.use_fuser is True
    and args.use_cross_attn is True
    and args.use_second_omics is False
)

# Enforce: ablation/variant runs are only allowed in cv mode
# Any config that is NOT the full model is treated as an ablation/variant:
#   - w/o contrastive
#   - w/o fuser
#   - w/o cross-attn
#   - tri-omics variant (use_second_omics=1)
if (not is_full_model) and (args.mode != "cv"):
    raise ValueError(
        "Ablation/variant experiments are only allowed in cv mode.\n"
        "Detected a non-full configuration but mode is not cv.\n"
        "Please switch to: --mode cv\n"
        "Full configuration is:\n"
        "  --use_contrastive 1 --use_fuser 1 --use_cross_attn 1 --use_second_omics 0"
    )

# =========================
# 9) Output directories
# =========================
os.makedirs(f"{args.output}/models", exist_ok=True)
os.makedirs(f"{args.output}/logs", exist_ok=True)
os.makedirs(f"{args.output}/weights", exist_ok=True)

# =========================
# 10) Load data
# =========================
dataset = MultiModalDataset(
    rna_path=args.omics,
    img_path=args.wsi,
    label_path=args.labels,
    omics2_path=args.omics2,
    use_second_omics=args.use_second_omics,
)

# =========================
# 11) Dispatch by mode
# =========================
if args.mode == "cv":
    run_cross_validation(dataset, args)

elif args.mode == "test":
    run_test(dataset, args)

elif args.mode == "Train_Val_Test":
    run_train_val_test(dataset, args)

# =========================
# Notes / Examples
# =========================
"""
Modes explained:

1) mode=cv
   - Stratified K-fold cross-validation (default folds=10).
   - In each fold, train on the training split and select the best checkpoint based on validation.
   - Saves per-fold results and typically reports mean±std across folds.
   - This is the ONLY mode where ablation/variant experiments are allowed (enforced above).

   Example:
     python run.py \
       --mode cv \
       --omics xxx.csv --wsi xxx.csv --labels xxx.csv \
       --epochs 150 --lr 1e-3 --batch_size 32 \
       --d_model 64 --d_ff 128 --n_heads 8 --n_layers 2 \
       --dropout 0.1 --contrastive_weight 0.2 \
       --folds 10 --gcn_hidden_dim 64 \
       --output OUTDIR

2) mode=test
   - No training. Loads --model_path and evaluates once on the provided dataset.
   - Intended for: external independent test set + a trained checkpoint.
   - Ablations are NOT allowed here by this runner (must use full config).

   Example:
     python run.py \
       --mode test \
       --omics test_omics.csv --wsi test_wsi.csv --labels test_labels.csv \
       --model_path OUTDIR/models/best_model.pt \
       --batch_size 32 \
       --output TEST_OUTDIR

3) mode=Train_Val_Test
   - One-time fixed split into Train / Val / Test.
   - Trains on Train, selects by Val, reports final on Test (single split, not K-fold).
   - Ablations are NOT allowed here by this runner (must use full config).

   Example:
     python run.py \
       --mode Train_Val_Test \
       --omics xxx.csv --wsi xxx.csv --labels xxx.csv \
       --test_size 0.2 --val_size 0.2 --split_seed 42 \
       --epochs 150 --lr 1e-3 --batch_size 32 \
       --d_model 64 --d_ff 128 --n_heads 8 --n_layers 2 \
       --dropout 0.1 --contrastive_weight 0.2 \
       --gcn_hidden_dim 64 \
       --output OUTDIR
"""

"""
Ablation / Variant settings:

This codebase defines the "Full model" as:
  --use_contrastive 1 --use_fuser 1 --use_cross_attn 1 --use_second_omics 0

Any configuration that differs from the above is treated as an ablation/variant,
and is ONLY permitted when mode=cv.

Typical ablations for the 2-modality setting (omics + WSI):

1) Full model:
   --use_contrastive 1 --use_fuser 1 --use_cross_attn 1 --use_second_omics 0

2) w/o contrastive learning:
   --use_contrastive 0 --use_fuser 1 --use_cross_attn 1 --use_second_omics 0

3) w/o fuser (remove the final fusion layer/module):
   --use_contrastive 1 --use_fuser 0 --use_cross_attn 1 --use_second_omics 0

4) w/o cross-modal attention (keep within-modality self-attention + contrastive if enabled):
   --use_contrastive 1 --use_fuser 1 --use_cross_attn 0 --use_second_omics 0

Tri-omics variant (omics + WSI + omics2):
- Current implementation constraint: cross-attention is disabled in this branch.
  --use_contrastive 1 --use_fuser 1 --use_cross_attn 0 --use_second_omics 1 \
  --omics2 /path/to/second_omics.csv
"""