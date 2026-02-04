# train.py
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import torch
import copy
import os
from sklearn.model_selection import train_test_split, StratifiedKFold
from .model import MultiModalNet
from .utils import save_loss_plot
from sklearn.metrics import roc_auc_score, average_precision_score
from collections import Counter
import pandas as pd
from .model import create_snf_affinity
import numpy as np
from torch.utils.data import DataLoader, Dataset
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from torch_geometric.utils import remove_self_loops
import torch.nn.functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def compute_loss(logits, targets, class_counts):
    """
    Compute weighted cross-entropy using inverse-frequency class weights.
    """
    class_weights = 1.0 / class_counts
    class_weights = class_weights / class_weights.sum()
    class_weights = class_weights.to(logits.device)
    return torch.nn.functional.cross_entropy(logits, targets, weight=class_weights)


def train_epoch(
    model,
    loader,
    optimizer,
    class_counts,
    sparse_adj_np,
    save_attention=False,
    contrastive_weight=0.2,
    current_epoch=0,
    total_epochs=20,
):
    """
    Run one training epoch.

    Key idea:
      - The GCN operates on a mini-batch induced subgraph extracted from the global sparse adjacency.
      - Each batch provides global node indices, which are used to slice a batch-level subgraph.

    Args:
      model: MultiModalNet
      loader: DataLoader producing either:
              - bimodal batches: (rna, img, label, global_idx)
              - trimodal batches: (rna, img, omics2, label, global_idx)
      optimizer: torch optimizer
      class_counts: tensor-like class counts for weighted CE
      sparse_adj_np: numpy ndarray [N, N], global sparse adjacency weights
      save_attention: whether to record attention matrices inside the model
      contrastive_weight: base weight for contrastive loss
      current_epoch / total_epochs: used to warm up contrastive weight
    """
    model.train()
    total_loss = 0.0

    # Reset attention buffers before the epoch
    model.attn_rna_self_batches = []
    model.attn_wsi_self_batches = []
    model.attn_rna_to_wsi_batches = []
    model.attn_wsi_to_rna_batches = []
    model.save_attention = save_attention

    for batch in loader:
        # Unpack batch depending on modality setting
        if len(batch) == 4:
            # Bimodal: (rna, img, label, global_idx)
            rna, img, label, batch_idx = batch
            omics2 = None
        else:
            # Trimodal: (rna, img, omics2, label, global_idx)
            rna, img, omics2, label, batch_idx = batch

        # Move tensors to device
        rna = rna.to(DEVICE)
        img = img.to(DEVICE)
        label = label.to(DEVICE)
        if omics2 is not None:
            omics2 = omics2.to(DEVICE)

        # batch_idx corresponds to the global row indices in the original full dataset
        batch_idx = batch_idx.cpu().numpy().tolist()

        # 1) Extract the induced subgraph for this batch from the global sparse adjacency
        sub_edge_index, sub_edge_weight = get_subgraph(batch_idx, sparse_adj_np)
        sub_edge_index = sub_edge_index.to(DEVICE)
        sub_edge_weight = sub_edge_weight.to(DEVICE)

        # 2) Normalize the batch subgraph (GCN normalization) and add self-loops
        sub_edge_index, sub_edge_weight = normalize_subgraph(
            sub_edge_index,
            sub_edge_weight,
            num_nodes=len(batch_idx),
            add_self_loops=True,
        )

        optimizer.zero_grad()

        # 3) Forward with batch-level graph inputs
        if omics2 is not None:
            logits = model(
                rna,
                img,
                edge_index=sub_edge_index,
                edge_weight=sub_edge_weight,
                omics2=omics2,
            )
        else:
            logits = model(
                rna,
                img,
                edge_index=sub_edge_index,
                edge_weight=sub_edge_weight,
            )

        # 4) Warm-up schedule for contrastive loss weight
        warmup_ratio = min(current_epoch / total_epochs, 1.0)
        dynamic_alpha = contrastive_weight * warmup_ratio

        loss_cls = compute_loss(logits, label, class_counts)
        loss = loss_cls + dynamic_alpha * model.contrastive_loss_value

        loss.backward()
        optimizer.step()

        total_loss += float(loss.item())

    return total_loss / max(len(loader), 1)


def validate_epoch(
    model,
    loader,
    class_counts,
    sparse_adj_np,
    output_dir=None,
):
    """
    Run one validation epoch (no parameter update).

    Returns:
      - average loss
      - accuracy
      - (weighted precision/recall/f1, macro precision/recall/f1)
      - preds, labels
      - y_proba (softmax probabilities)
      - AUROC/AUPRC for binary classification when applicable
    """
    model.eval()
    model.save_attention = False

    total_loss = 0.0
    preds, labels = [], []
    prob_list = []

    # Build class weights for CE
    class_counts_tensor = (
        class_counts.clone().detach().float()
        if torch.is_tensor(class_counts)
        else torch.tensor(class_counts, dtype=torch.float)
    )
    class_weights = 1.0 / (class_counts_tensor + 1e-6)
    class_weights = class_weights / class_weights.sum()

    with torch.no_grad():
        for batch in loader:
            if len(batch) == 4:
                rna, img, label, batch_idx = batch
                omics2 = None
            else:
                rna, img, omics2, label, batch_idx = batch

            rna = rna.to(DEVICE)
            img = img.to(DEVICE)
            label = label.to(DEVICE)
            if omics2 is not None:
                omics2 = omics2.to(DEVICE)

            batch_idx = batch_idx.cpu().numpy().tolist()

            # 1) Extract and normalize the batch subgraph
            sub_edge_index, sub_edge_weight = get_subgraph(batch_idx, sparse_adj_np)
            sub_edge_index = sub_edge_index.to(DEVICE)
            sub_edge_weight = sub_edge_weight.to(DEVICE)
            sub_edge_index, sub_edge_weight = normalize_subgraph(
                sub_edge_index,
                sub_edge_weight,
                num_nodes=len(batch_idx),
                add_self_loops=True,
            )

            # 2) Forward
            if omics2 is not None:
                logits = model(
                    rna,
                    img,
                    edge_index=sub_edge_index,
                    edge_weight=sub_edge_weight,
                    omics2=omics2,
                )
            else:
                logits = model(
                    rna,
                    img,
                    edge_index=sub_edge_index,
                    edge_weight=sub_edge_weight,
                )

            loss = torch.nn.functional.cross_entropy(
                logits, label, weight=class_weights.to(DEVICE)
            )
            total_loss += float(loss.item())

            # Save probabilities (multiclass softmax)
            probs = F.softmax(logits, dim=1)
            prob_list.append(probs.detach().cpu().numpy())

            preds += logits.argmax(1).cpu().tolist()
            labels += label.cpu().tolist()

    num_classes = int(class_counts_tensor.numel())
    y_proba = (
        np.concatenate(prob_list, axis=0)
        if prob_list
        else np.zeros((0, num_classes), dtype=np.float32)
    )

    acc = accuracy_score(labels, preds)
    prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(
        labels, preds, average="weighted", zero_division=0
    )
    prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(
        labels, preds, average="macro", zero_division=0
    )

    # Binary-only AUROC/AUPRC when both classes exist
    auc, auprc = np.nan, np.nan
    if num_classes == 2 and len(np.unique(labels)) > 1:
        try:
            y_score = y_proba[:, 1]  # positive-class probability
            auc = roc_auc_score(labels, y_score)
            auprc = average_precision_score(labels, y_score)
        except Exception as e:
            print(f"[WARN] AUROC/AUPRC computation failed: {e}")

    print(f"Predictions example: {preds[:30]}")

    return (
        total_loss / max(len(loader), 1),
        acc,
        (prec_w, rec_w, f1_w, prec_m, rec_m, f1_m),
        preds,
        labels,
        y_proba,
        auc,
        auprc,
    )


def collect_attention_one_pass(model, loader, sparse_adj_np):
    """
    Run a single forward-only pass using a trained model to collect attention matrices.
    No parameter updates are performed.
    """
    model.eval()

    # Reset attention buffers
    model.attn_rna_self_batches = []
    model.attn_wsi_self_batches = []
    model.attn_rna_to_wsi_batches = []
    model.attn_wsi_to_rna_batches = []
    model.save_attention = True

    with torch.no_grad():
        for batch in loader:
            if len(batch) == 4:
                rna, img, label, batch_idx = batch
                omics2 = None
            else:
                rna, img, omics2, label, batch_idx = batch

            rna = rna.to(DEVICE)
            img = img.to(DEVICE)
            if omics2 is not None:
                omics2 = omics2.to(DEVICE)

            batch_idx = batch_idx.cpu().numpy().tolist()

            # Extract + normalize subgraph (consistent with training)
            sub_edge_index, sub_edge_weight = get_subgraph(batch_idx, sparse_adj_np)
            sub_edge_index = sub_edge_index.to(DEVICE)
            sub_edge_weight = sub_edge_weight.to(DEVICE)
            sub_edge_index, sub_edge_weight = normalize_subgraph(
                sub_edge_index,
                sub_edge_weight,
                num_nodes=len(batch_idx),
                add_self_loops=True,
            )

            # Forward only to trigger attention recording
            if omics2 is not None:
                _ = model(
                    rna,
                    img,
                    edge_index=sub_edge_index,
                    edge_weight=sub_edge_weight,
                    omics2=omics2,
                )
            else:
                _ = model(
                    rna,
                    img,
                    edge_index=sub_edge_index,
                    edge_weight=sub_edge_weight,
                )

    model.save_attention = False


def run_train_val_subsets(train_subset, val_subset, args):
    """
    Train/validate on Subset objects, while building a mini-batch induced subgraph for the GCN.
    This ensures edge_index/edge_weight align with batch-local node indexing.

    Args:
      train_subset: torch.utils.data.Subset for training indices
      val_subset:   torch.utils.data.Subset for validation indices
      args:         namespace containing training hyperparameters and output path

    Requirements:
      create_snf_affinity, DatasetWithIndex, get_subgraph, train_epoch, validate_epoch, save_loss_plot
      are assumed to be defined/imported in scope.
    """
    # 1) Build a global sparse adjacency on the training-side data only (no leakage from validation/test outside this subset)
    edge_index_full, edge_weight_full, sparse_adj_np = create_snf_affinity(
        train_subset.dataset.rna,
        train_subset.dataset.img,
        K=20,
    )
    # edge_index_full / edge_weight_full are optional for debugging; training uses sparse_adj_np for slicing subgraphs

    # 2) Wrap subsets so that each sample returns its global index in the original dataset
    train_ds = DatasetWithIndex(train_subset)
    val_ds = DatasetWithIndex(val_subset)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=16,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        num_workers=16,
        pin_memory=True,
    )

    # 3) Prepare class counts for weighted loss
    all_labels = [train_subset.dataset.labels[i] for i in train_subset.indices]
    label_counter = Counter(all_labels)
    num_classes = train_subset.dataset.num_classes

    # Train_Val_Test binary setting may use AUPRC-based model selection + early stopping
    use_auprc_best = (getattr(args, "mode", "") == "Train_Val_Test" and num_classes == 2)
    patience = getattr(args, "patience", 15)
    min_delta = getattr(args, "min_delta", 1e-4)

    best_score = -np.inf if use_auprc_best else None
    bad_epochs = 0 if use_auprc_best else None

    # CV-only early stopping on validation weighted F1
    is_cv_mode = (getattr(args, "mode", "") == "cv")
    cv_patience = getattr(args, "cv_patience", 30)
    cv_best_f1w = -np.inf
    cv_bad_epochs = 0

    class_counts = torch.tensor(
        [label_counter.get(i, 1) for i in range(num_classes)],
        dtype=torch.float32,
    )

    # 4) Infer input dimensions
    base_ds = train_subset.dataset
    gene_dim = base_ds.rna.shape[1]
    img_dim = base_ds.img.shape[1]

    use_second_omics = getattr(base_ds, "use_second_omics", False)
    omics2_dim = None
    if use_second_omics and getattr(base_ds, "omics2", None) is not None:
        omics2_dim = base_ds.omics2.shape[1]

    # 5) Initialize model and optimizer
    model = MultiModalNet(
        gene_dim=gene_dim,
        wsi_dim=img_dim,
        num_classes=num_classes,
        d_model=args.d_model,
        d_ff=args.d_ff,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        dropout=args.dropout,
        gcn_hidden_dim=args.gcn_hidden_dim,
        use_contrastive=getattr(args, "use_contrastive", True),
        use_fuser=getattr(args, "use_fuser", True),
        use_cross_attn=getattr(args, "use_cross_attn", True),
        omics2_dim=omics2_dim,
        use_second_omics=use_second_omics,
    ).to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    epoch_losses = []
    best_model_state, best_loss = None, float("inf")
    best_epoch = -1
    best_acc = 0.0

    # 6) Training loop
    for epoch in range(args.epochs):
        # In this implementation, attention saving during training is disabled by default
        save_attn_flag = False

        # (a) Train
        train_loss = train_epoch(
            model,
            train_loader,
            optimizer,
            class_counts,
            sparse_adj_np=sparse_adj_np,
            save_attention=save_attn_flag,
            contrastive_weight=args.contrastive_weight,
            current_epoch=epoch,
            total_epochs=args.epochs,
        )

        # (b) Validate
        (
            val_loss,
            val_acc,
            (prec_w, rec_w, f1_w, prec_m, rec_m, f1_m),
            val_preds,
            val_labels,
            val_proba,
            val_auc,
            val_auprc,
        ) = validate_epoch(
            model,
            val_loader,
            class_counts,
            sparse_adj_np=sparse_adj_np,
            output_dir=None,
        )

        epoch_losses.append((train_loss, val_loss))
        print(
            f"Epoch {epoch+1}/{args.epochs}: "
            f"Train={train_loss:.4f}, Val={val_loss:.4f}, Acc={val_acc:.4f} "
            f"P_w={prec_w:.4f} R_w={rec_w:.4f} F1_w={f1_w:.4f} "
            f"P_m={prec_m:.4f} R_m={rec_m:.4f} F1_m={f1_m:.4f} | "
            f"AUC={val_auc:.4f} AUPRC={val_auprc:.4f}"
        )

        # ================== Best model selection + early stopping ==================
        if is_cv_mode:
            # CV: select best by validation weighted F1 (strictly greater)
            score = f1_w
            is_better = (score > cv_best_f1w)

            if is_better:
                cv_best_f1w = score
                cv_bad_epochs = 0

                best_acc = val_acc
                best_epoch = epoch + 1
                best_loss = val_loss
                best_model_state = copy.deepcopy(model.state_dict())
                best_metrics = dict(
                    prec_w=prec_w,
                    rec_w=rec_w,
                    f1_w=f1_w,
                    prec_m=prec_m,
                    rec_m=rec_m,
                    f1_m=f1_m,
                    auc=val_auc,
                    auprc=val_auprc,
                )

                logs_dir = f"{args.output}/logs"
                os.makedirs(logs_dir, exist_ok=True)
                pd.DataFrame({"TrueLabel": val_labels, "PredLabel": val_preds}).to_csv(
                    f"{logs_dir}/val_predictions.csv", index=False
                )
                pd.DataFrame(val_proba).to_csv(f"{logs_dir}/val_proba.csv", index=False)
            else:
                cv_bad_epochs += 1

            if cv_bad_epochs >= cv_patience:
                print(
                    f"[EarlyStopping-CV] stop at epoch {epoch+1}, "
                    f"best_epoch={best_epoch}, best_val_f1_w={cv_best_f1w:.4f}"
                )
                break

        else:
            # Non-CV branch:
            # - Train_Val_Test (binary): use AUPRC-best with early stopping (fallback to Acc if invalid)
            # - otherwise: select best by validation accuracy
            score = val_auprc if use_auprc_best else val_acc
            if use_auprc_best and (np.isnan(score) or np.isinf(score)):
                score = val_acc
            if (not use_auprc_best) and np.isnan(score):
                score = val_acc

            is_better = (score > best_score + min_delta) if use_auprc_best else (val_acc > best_acc)

            if is_better:
                if use_auprc_best:
                    best_score = score
                    bad_epochs = 0

                best_acc = val_acc
                best_epoch = epoch + 1
                best_loss = val_loss
                best_model_state = copy.deepcopy(model.state_dict())
                best_metrics = dict(
                    prec_w=prec_w,
                    rec_w=rec_w,
                    f1_w=f1_w,
                    prec_m=prec_m,
                    rec_m=rec_m,
                    f1_m=f1_m,
                    auc=val_auc,
                    auprc=val_auprc,
                )

                logs_dir = f"{args.output}/logs"
                os.makedirs(logs_dir, exist_ok=True)
                pd.DataFrame({"TrueLabel": val_labels, "PredLabel": val_preds}).to_csv(
                    f"{logs_dir}/val_predictions.csv", index=False
                )
                pd.DataFrame(val_proba).to_csv(f"{logs_dir}/val_proba.csv", index=False)
            else:
                if use_auprc_best:
                    bad_epochs += 1

            if use_auprc_best and bad_epochs >= patience:
                print(
                    f"[EarlyStopping] stop at epoch {epoch+1}, "
                    f"best_epoch={best_epoch}, best_auprc={best_score:.4f}"
                )
                break
        # ==========================================================================

    # Report best fold-level result
    if use_auprc_best:
        print(
            f"[Fold {args.output.split('/')[-1]}] Best epoch = {best_epoch}, "
            f"Best val_acc = {best_acc:.4f}, Best AUPRC = {best_score:.4f}"
        )
    else:
        print(
            f"[Fold {args.output.split('/')[-1]}] Best epoch = {best_epoch}, "
            f"Best val_acc = {best_acc:.4f}"
        )

    print(
        f"[Training summary] P_w={best_metrics['prec_w']:.4f}, R_w={best_metrics['rec_w']:.4f}, "
        f"F1_w={best_metrics['f1_w']:.4f}, P_m={best_metrics['prec_m']:.4f}, "
        f"R_m={best_metrics['rec_m']:.4f}, F1_m={best_metrics['f1_m']:.4f}"
    )

    # 7) Load the best checkpoint and save it
    model.load_state_dict(best_model_state)
    os.makedirs(f"{args.output}/models", exist_ok=True)
    torch.save(model.state_dict(), f"{args.output}/models/best_model.pt")

    # 8) CV mode: run one extra pass to collect attentions and save them
    if getattr(args, "mode", "") == "cv":
        attn_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=16,
            pin_memory=True,
        )
        collect_attention_one_pass(model, attn_loader, sparse_adj_np)
        model.save_all_attentions(args.output)

    # 9) Save loss curve
    save_loss_plot(epoch_losses, args.output)

    return best_epoch, best_acc, best_metrics


def run_cross_validation(dataset, args):
    """
    Stratified K-fold cross-validation driver.

    Saves per-fold results and a summary CSV containing fold metrics plus MEAN/STD rows.
    """
    kf = StratifiedKFold(
        n_splits=args.folds,
        shuffle=True,
        random_state=getattr(args, "split_seed", 42),
    )

    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(
        kf.split(X=np.arange(len(dataset)), y=dataset.labels),
        start=1,
    ):
        print(f"\nFold {fold}/{args.folds}")
        fold_output = f"{args.output}/fold_{fold}"
        os.makedirs(f"{fold_output}/models", exist_ok=True)
        os.makedirs(f"{fold_output}/logs", exist_ok=True)
        os.makedirs(f"{fold_output}/weights", exist_ok=True)

        args_fold = copy.deepcopy(args)
        args_fold.output = fold_output

        train_subset = torch.utils.data.Subset(dataset, train_idx)
        val_subset = torch.utils.data.Subset(dataset, val_idx)

        best_epoch, best_acc, best_metrics = run_train_val_subsets(train_subset, val_subset, args_fold)

        fold_results.append(
            (
                fold,
                best_epoch,
                best_acc,
                best_metrics["f1_w"],
                best_metrics["f1_m"],
                best_metrics["prec_w"],
                best_metrics["prec_m"],
                best_metrics["rec_w"],
                best_metrics["rec_m"],
            )
        )

    print("\n===== CV Summary =====")
    for fold, be, ba, f1_w, f1_m, prec_w, prec_m, rec_w, rec_m in fold_results:
        print(
            f"Fold {fold}: Best epoch = {be}, Best val_acc = {ba:.4f}, "
            f"F1_w={f1_w:.4f}, F1_m={f1_m:.4f}, "
            f"P_w={prec_w:.4f}, P_m={prec_m:.4f}, "
            f"R_w={rec_w:.4f}, R_m={rec_m:.4f}"
        )

    cols = [
        "fold",
        "best_epoch",
        "best_acc",
        "f1_w",
        "f1_m",
        "prec_w",
        "prec_m",
        "rec_w",
        "rec_m",
    ]
    df_summary = pd.DataFrame(fold_results, columns=cols)

    os.makedirs(args.output, exist_ok=True)
    df_summary.to_csv(f"{args.output}/cv_summary.csv", index=False)

    stat_cols = cols[2:]
    stats = df_summary[stat_cols].describe().loc[["mean", "std"]]
    stats = (
        stats.rename(index={"mean": "MEAN", "std": "STD"})
        .reset_index()
        .rename(columns={"index": "fold"})
    )
    df_all = pd.concat([df_summary, stats], ignore_index=True)
    df_all.to_csv(f"{args.output}/cv_summary.csv", index=False)

    metrics_mean = df_summary[stat_cols].mean()
    metrics_var = df_summary[stat_cols].var()

    print("\n===== CV Metrics Mean & Variance =====")
    for m in stat_cols:
        print(f"{m}: mean = {metrics_mean[m]:.4f}, var = {metrics_var[m]:.6f}")

    print(f"\nCV summary saved to: {args.output}/cv_summary.csv")


def run_test(dataset, args):
    """
    Evaluation-only mode:
      - Build sparse adjacency (for batch subgraph slicing).
      - Load a trained checkpoint.
      - Run validate_epoch on the full provided dataset.
      - Save predictions and probabilities under output/logs/.
    """
    _, _, sparse_adj_np = create_snf_affinity(dataset.rna, dataset.img, K=20)

    test_dataset = DatasetWithIndex(dataset)
    loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        num_workers=16,
        pin_memory=True,
    )

    gene_dim = dataset.rna.shape[1]
    img_dim = dataset.img.shape[1]
    num_classes = dataset.num_classes

    use_second_omics = getattr(dataset, "use_second_omics", False)
    omics2_dim = None
    if use_second_omics and getattr(dataset, "omics2", None) is not None:
        omics2_dim = dataset.omics2.shape[1]

    model = MultiModalNet(
        gene_dim=gene_dim,
        wsi_dim=img_dim,
        num_classes=num_classes,
        d_model=args.d_model,
        d_ff=args.d_ff,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        dropout=args.dropout,
        gcn_hidden_dim=args.gcn_hidden_dim,
        use_contrastive=getattr(args, "use_contrastive", True),
        use_fuser=getattr(args, "use_fuser", True),
        use_cross_attn=getattr(args, "use_cross_attn", True),
        omics2_dim=omics2_dim,
        use_second_omics=use_second_omics,
    ).to(DEVICE)
    model.load_state_dict(torch.load(args.model_path, map_location=DEVICE))

    all_labels = dataset.labels.cpu().numpy() if torch.is_tensor(dataset.labels) else dataset.labels
    label_counter = Counter(all_labels)
    class_counts = torch.tensor(
        [label_counter.get(i, 1) for i in range(num_classes)],
        dtype=torch.float32,
    )

    (
        test_loss,
        test_acc,
        (prec_w, rec_w, f1_w, prec_m, rec_m, f1_m),
        test_preds,
        test_labels,
        test_proba,
        test_auc,
        test_auprc,
    ) = validate_epoch(
        model,
        loader,
        class_counts=class_counts,
        sparse_adj_np=sparse_adj_np,
        output_dir=getattr(args, "output", None),
    )

    logs_dir = f"{args.output}/logs"
    os.makedirs(logs_dir, exist_ok=True)
    pd.DataFrame({"TrueLabel": test_labels, "PredLabel": test_preds}).to_csv(
        f"{logs_dir}/test_predictions.csv", index=False
    )
    pd.DataFrame(test_proba).to_csv(f"{logs_dir}/test_proba.csv", index=False)

    print(
        f"Test Loss={test_loss:.4f}, Acc={test_acc:.4f} | "
        f"P_w={prec_w:.4f}, R_w={rec_w:.4f}, F1_w={f1_w:.4f} | "
        f"P_m={prec_m:.4f}, R_m={rec_m:.4f}, F1_m={f1_m:.4f} | "
        f"AUC={test_auc:.4f}, AUPRC={test_auprc:.4f}"
    )

    return test_loss, test_acc, dict(
        prec_w=prec_w, rec_w=rec_w, f1_w=f1_w,
        prec_m=prec_m, rec_m=rec_m, f1_m=f1_m,
        auc=test_auc, auprc=test_auprc,
    )


class DatasetWithIndex(Dataset):
    """
    Wrap a dataset (or Subset) so that __getitem__ returns a global index
    corresponding to the original full dataset.

    For Subset(dataset, indices):
      - base_dataset.dataset is the original dataset
      - base_dataset.indices maps local subset positions to global row indices
    """
    def __init__(self, base_dataset):
        super().__init__()
        self.base = base_dataset

        if isinstance(base_dataset, torch.utils.data.Subset):
            self.indices_map = base_dataset.indices
        else:
            self.indices_map = list(range(len(base_dataset)))

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        sample = self.base[idx]
        global_idx = self.indices_map[idx]

        if len(sample) == 3:
            # Bimodal: (rna, img, label)
            rna, img, label = sample
            return rna, img, label, global_idx
        else:
            # Trimodal: (rna, img, omics2, label)
            rna, img, omics2, label = sample
            return rna, img, omics2, label, global_idx


def get_subgraph(batch_idx, sparse_adj_np):
    """
    Given:
      - batch_idx: list or 1D numpy array of global node indices in the batch (range [0, N-1])
      - sparse_adj_np: numpy.ndarray of shape [N, N], global sparse adjacency weight matrix

    Return:
      - sub_edge_index: torch.LongTensor of shape [2, E_sub]
      - sub_edge_weight: torch.FloatTensor of shape [E_sub]

    Logic:
      1) Select edges (i, j) where both endpoints belong to batch_idx
      2) Remap global node ids into batch-local ids [0, k-1]
    """
    batch_idx = np.array(batch_idx, dtype=np.int64)
    k = len(batch_idx)

    # Map global id -> local id
    mapping = {int(global_id): local_id for local_id, global_id in enumerate(batch_idx)}

    # Find all non-zero edges in the global sparse adjacency
    rows_all, cols_all = np.nonzero(sparse_adj_np)
    weights_all = sparse_adj_np[rows_all, cols_all]

    # Keep edges where both endpoints are inside batch_idx
    mask_i = np.isin(rows_all, batch_idx)
    mask_j = np.isin(cols_all, batch_idx)
    mask_both = mask_i & mask_j

    rows_sub = rows_all[mask_both]
    cols_sub = cols_all[mask_both]
    weights_sub = weights_all[mask_both]

    # Remap to local ids
    rows_sub_local = np.array([mapping[int(x)] for x in rows_sub], dtype=np.int64)
    cols_sub_local = np.array([mapping[int(x)] for x in cols_sub], dtype=np.int64)

    edge_index_sub = np.stack([rows_sub_local, cols_sub_local], axis=0)
    edge_weight_sub = weights_sub

    sub_edge_index = torch.tensor(edge_index_sub, dtype=torch.long)
    sub_edge_weight = torch.tensor(edge_weight_sub, dtype=torch.float32)

    return sub_edge_index, sub_edge_weight


def normalize_subgraph(edge_index, edge_weight, num_nodes, add_self_loops=True):
    """
    Normalize a subgraph using GCN normalization: D^{-1/2} (A + I) D^{-1/2}.

    Steps:
      1) Remove existing self-loops to avoid duplication
      2) Apply gcn_norm with optional self-loop addition
    """
    edge_index, edge_weight = remove_self_loops(edge_index, edge_weight)
    edge_index, edge_weight = gcn_norm(
        edge_index,
        edge_weight,
        num_nodes=num_nodes,
        add_self_loops=add_self_loops,
    )
    return edge_index, edge_weight


def run_train_val_test(dataset, args):
    """
    One-time Train/Val/Test split workflow:
      1) Split out test set (stratified)
      2) Split validation set from the remaining trainval set (stratified)
      3) Train on train subset and select best checkpoint by validation
      4) Evaluate the best checkpoint on the test set
      5) Save validation/test probabilities and predictions + summary.csv
    """
    # 0) Stratified split
    all_idx = np.arange(len(dataset))
    all_labels = (
        dataset.labels.cpu().numpy()
        if torch.is_tensor(dataset.labels)
        else np.array(dataset.labels)
    )

    split_seed = getattr(args, "split_seed", 42)

    trainval_idx, test_idx = train_test_split(
        all_idx,
        test_size=args.test_size,
        random_state=split_seed,
        stratify=all_labels,
    )

    train_idx, val_idx = train_test_split(
        trainval_idx,
        test_size=args.val_size,
        random_state=split_seed,
        stratify=all_labels[trainval_idx],
    )

    # Save split indices for reproducibility
    splits_dir = os.path.join(args.output, "splits")
    os.makedirs(splits_dir, exist_ok=True)
    np.save(os.path.join(splits_dir, "train_idx.npy"), np.array(train_idx, dtype=np.int64))
    np.save(os.path.join(splits_dir, "val_idx.npy"), np.array(val_idx, dtype=np.int64))
    np.save(os.path.join(splits_dir, "test_idx.npy"), np.array(test_idx, dtype=np.int64))
    with open(os.path.join(splits_dir, "split_seed.txt"), "w") as f:
        f.write(
            f"seed={split_seed}\n"
            f"test_size={args.test_size}\n"
            f"val_size={args.val_size}\n"
            f"n_train={len(train_idx)}\n"
            f"n_val={len(val_idx)}\n"
            f"n_test={len(test_idx)}\n"
        )

    # 1) Build a temporary trainval-only dataset to avoid SNF seeing test samples
    class SimpleDataset(torch.utils.data.Dataset):
        def __init__(self, rna, img, labels, num_classes, omics2, use_second_omics):
            self.rna = rna
            self.img = img
            self.labels = labels
            self.num_classes = num_classes
            self.omics2 = omics2
            self.use_second_omics = use_second_omics

        def __len__(self):
            return self.rna.shape[0]

        def __getitem__(self, i):
            if self.use_second_omics and self.omics2 is not None:
                return (
                    torch.tensor(self.rna[i], dtype=torch.float32),
                    torch.tensor(self.img[i], dtype=torch.float32),
                    torch.tensor(self.omics2[i], dtype=torch.float32),
                    torch.tensor(self.labels[i], dtype=torch.long),
                )
            else:
                return (
                    torch.tensor(self.rna[i], dtype=torch.float32),
                    torch.tensor(self.img[i], dtype=torch.float32),
                    torch.tensor(self.labels[i], dtype=torch.long),
                )

    rna_all = dataset.rna
    img_all = dataset.img
    labels_all = dataset.labels
    omics2_all = getattr(dataset, "omics2", None)
    use_second_omics = getattr(dataset, "use_second_omics", False)

    rna_trainval = rna_all[trainval_idx]
    img_trainval = img_all[trainval_idx]
    labels_trainval = labels_all[trainval_idx]
    omics2_trainval = omics2_all[trainval_idx] if (use_second_omics and omics2_all is not None) else None

    trainval_dataset = SimpleDataset(
        rna_trainval,
        img_trainval,
        labels_trainval,
        dataset.num_classes,
        omics2=omics2_trainval,
        use_second_omics=use_second_omics,
    )

    # Map original global indices -> local indices in the trainval-only dataset
    global_to_local = {g: i for i, g in enumerate(trainval_idx)}
    train_local_idx = [global_to_local[g] for g in train_idx]
    val_local_idx = [global_to_local[g] for g in val_idx]

    train_subset = torch.utils.data.Subset(trainval_dataset, train_local_idx)
    val_subset = torch.utils.data.Subset(trainval_dataset, val_local_idx)

    # 2) Train + select best by validation
    best_epoch, best_acc, best_metrics = run_train_val_subsets(train_subset, val_subset, args)
    best_model_path = f"{args.output}/models/best_model.pt"

    # 3) Evaluate on test set using the selected checkpoint
    rna_test = rna_all[test_idx]
    img_test = img_all[test_idx]
    labels_test = labels_all[test_idx]
    omics2_test = omics2_all[test_idx] if (use_second_omics and omics2_all is not None) else None

    test_dataset = SimpleDataset(
        rna_test,
        img_test,
        labels_test,
        dataset.num_classes,
        omics2=omics2_test,
        use_second_omics=use_second_omics,
    )

    args_test = copy.deepcopy(args)
    args_test.model_path = best_model_path
    test_loss, test_acc, test_metrics = run_test(test_dataset, args_test)

    # 4) Save a summary CSV (val + test)
    logs_dir = f"{args.output}/logs"
    os.makedirs(logs_dir, exist_ok=True)

    summary = {
        "best_epoch": best_epoch,
        "val_acc": best_acc,
        "val_prec_w": best_metrics["prec_w"],
        "val_rec_w": best_metrics["rec_w"],
        "val_f1_w": best_metrics["f1_w"],
        "val_prec_m": best_metrics["prec_m"],
        "val_rec_m": best_metrics["rec_m"],
        "val_f1_m": best_metrics["f1_m"],
        "val_auc": best_metrics.get("auc", np.nan),
        "val_auprc": best_metrics.get("auprc", np.nan),
        "test_loss": test_loss,
        "test_acc": test_acc,
        "test_prec_w": test_metrics["prec_w"],
        "test_rec_w": test_metrics["rec_w"],
        "test_f1_w": test_metrics["f1_w"],
        "test_prec_m": test_metrics["prec_m"],
        "test_rec_m": test_metrics["rec_m"],
        "test_f1_m": test_metrics["f1_m"],
        "test_auc": test_metrics.get("auc", np.nan),
        "test_auprc": test_metrics.get("auprc", np.nan),
        "n_train": len(train_idx),
        "n_val": len(val_idx),
        "n_test": len(test_idx),
    }
    pd.DataFrame([summary]).to_csv(f"{logs_dir}/summary.csv", index=False)

    # Optional: save split indices as CSV as well
    pd.DataFrame({"train_idx": train_idx}).to_csv(f"{logs_dir}/train_idx.csv", index=False)
    pd.DataFrame({"val_idx": val_idx}).to_csv(f"{logs_dir}/val_idx.csv", index=False)
    pd.DataFrame({"test_idx": test_idx}).to_csv(f"{logs_dir}/test_idx.csv", index=False)

    print(
        f"[Train_Val_Test] done. Best epoch={best_epoch}, "
        f"val_acc={best_acc:.4f}, test_acc={test_acc:.4f}"
    )
    print(f"[Train_Val_Test] logs saved in: {logs_dir}")
    print(f"[Train_Val_Test] splits saved in: {splits_dir}")
