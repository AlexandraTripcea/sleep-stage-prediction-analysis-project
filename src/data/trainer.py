import pickle
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    balanced_accuracy_score,
    recall_score,
)
from sklearn.utils.class_weight import compute_class_weight

import torch.nn.functional as F

class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance
    Formula: FL = -alpha * (1-pt)^gamma * log(pt)
    
    Args:
        alpha: Class weights (optional)
        gamma: Focusing parameter (default=2.0)
               - gamma=0 â†’ same as CrossEntropy
               - gamma=2 â†’ standard Focal Loss
               - gamma>2 â†’ more focus on hard examples
    """
    def __init__(self, alpha=None, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        
    def forward(self, inputs, targets):
        """
        inputs: (batch_size, num_classes) - raw logits
        targets: (batch_size,) - class indices
        """
        # Standard cross entropy loss
        ce_loss = F.cross_entropy(inputs, targets, weight=self.alpha, reduction='none')
        
        # Calculate pt (probability of true class)
        pt = torch.exp(-ce_loss)
        
        # Apply focal term: (1 - pt)^gamma
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        
        return focal_loss.mean()


class Trainer:
    """Handles training and evaluation of PyTorch models with  class balancing"""

    def __init__(self, config, model, scaler, device: torch.device | None = None):
        self.config = config
        self.model = model
        self.scaler = scaler
        
        # Get number of classes from model
        self.num_classes = model.num_classes

        # Extract label mapping safely
        # config.classes should be: wake: 0, nrem: 1, rem: 2
        if hasattr(config.classes, '_config'):
            # If it's a Config object, get the underlying dict
            self.label_mapping = config.classes._config
        else:
            # Try to get it as a dict
            self.label_mapping = vars(config.classes) if hasattr(config.classes, '__dict__') else dict(config.classes)
        
        # Filter out non-integer values (only keep the actual class mappings)
        self.label_mapping = {k: v for k, v in self.label_mapping.items() if isinstance(v, int)}
        self.reverse_label_mapping = {v: k for k, v in self.label_mapping.items()}

        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model.to(self.device)

    # -------------------------------------------------- #
    # Training
    # -------------------------------------------------- #

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ):
        cfg = self.config.training

        # ==================================================
        # STEP 1: CLASS-WEIGHTED LOSS (CRITICAL)
        # ==================================================
        classes = np.unique(y_train)
        weights = compute_class_weight(
            class_weight="balanced",
            classes=classes,
            y=y_train,
        )

        weights = torch.tensor(weights, dtype=torch.float32).to(self.device)
        weights = torch.sqrt(weights)

        self.model.criterion = FocalLoss(alpha=weights, gamma=2.0)

        print("\nâš–ï¸ Class weights:")
        for c, w in zip(classes, weights.cpu().numpy()):
            name = self.reverse_label_mapping.get(c, f"class_{c}")
            count = np.sum(y_train == c)
            print(f"  {name:<6} (id={c}): weight={w:.3f}, count={count}")

        # ==================================================
        # STEP 2: WEIGHTED SAMPLING (NEW)
        # ==================================================
        # Create sample weights for WeightedRandomSampler
        sample_weights = np.array([weights[y].cpu() for y in y_train])
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True
        )

        train_loader = self._make_loader_with_sampler(
            X_train, y_train, cfg.batch_size, sampler
        )
        val_loader = self._make_loader(
            X_val, y_val, cfg.batch_size, shuffle=False
        )

        # ==================================================
        # STEP 3:  OPTIMIZER (NEW)
        # ==================================================
        # Use lower learning rate with weight decay
        self.model.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=1e-4,  # Lower learning rate
            weight_decay=1e-4,  # L2 regularization
            betas=(0.9, 0.999)
        )

        model_dir = Path(self.config.model.save_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        best_ckpt = model_dir / "best_model.pt"

        # Scheduler with more patience
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.model.optimizer,
            mode="max",  # Changed to max for balanced accuracy
            factor=0.5,
            patience=8,  # More patience
            verbose=True,
        )

        best_val_bal_acc = 0.0  # Changed to balanced accuracy
        patience = 15  # Increased patience
        patience_ctr = 0

        print("\n" + "=" * 60)
        print("Starting training")
        print("=" * 60)

        for epoch in range(cfg.epochs):
            train_loss = self._train_one_epoch(train_loader)
            val_loss, val_acc, val_bal_acc = self._evaluate_epoch(val_loader)

            if not np.isfinite(val_loss):
                raise RuntimeError("Validation loss is NaN.")

            scheduler.step(val_bal_acc)  # Use balanced accuracy

            print(
                f"Epoch [{epoch+1:03d}/{cfg.epochs}] | "
                f"Train loss: {train_loss:.4f} | "
                f"Val loss: {val_loss:.4f} | "
                f"Val acc: {val_acc*100:.2f}% | "
                f"Val bal_acc: {val_bal_acc*100:.2f}%"
            )

            # Save best model based on balanced accuracy
            if val_bal_acc > best_val_bal_acc:
                best_val_bal_acc = val_bal_acc
                patience_ctr = 0
                torch.save(self.model.state_dict(), best_ckpt)
                print(f"  âœ… New best balanced accuracy: {val_bal_acc*100:.2f}%")
            else:
                patience_ctr += 1
                if patience_ctr >= patience:
                    print("\nâ„¹ï¸ Early stopping triggered")
                    break

        if best_ckpt.exists():
            self.model.load_state_dict(
                torch.load(best_ckpt, map_location=self.device, weights_only=True)
            )
            print(f"\nâœ… Best model restored (bal_acc: {best_val_bal_acc*100:.2f}%)")

    def _train_one_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        total_loss = 0.0

        for X, y in loader:
            X = X.to(self.device)
            y = y.to(self.device)

            self.model.optimizer.zero_grad()
            logits = self.model(X)
            loss = self.model.criterion(logits, y)

            if torch.isnan(loss):
                raise RuntimeError("NaN loss detected during training")

            loss.backward()
            
            # *** FIX 2: Gradient clipping to prevent exploding gradients ***
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.model.optimizer.step()

            total_loss += loss.item() * X.size(0)

        return total_loss / len(loader.dataset)

    def _evaluate_epoch(self, loader: DataLoader):
        self.model.eval()
        total_loss = 0.0
        all_preds = []
        all_targets = []

        with torch.no_grad():
            for X, y in loader:
                X = X.to(self.device)
                y = y.to(self.device)

                logits = self.model(X)
                loss = self.model.criterion(logits, y)

                total_loss += loss.item() * X.size(0)
                preds = torch.argmax(logits, dim=1)
                
                all_preds.append(preds.cpu().numpy())
                all_targets.append(y.cpu().numpy())

        y_pred = np.concatenate(all_preds)
        y_true = np.concatenate(all_targets)
        
        acc = (y_pred == y_true).mean()
        bal_acc = balanced_accuracy_score(y_true, y_pred)

        return total_loss / len(loader.dataset), acc, bal_acc

    # -------------------------------------------------- #
    # Evaluation (TEST SET ONLY)
    # -------------------------------------------------- #

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray):
        loader = self._make_loader(X_test, y_test, batch_size=256, shuffle=False)

        self.model.eval()
        all_preds, all_targets = [], []

        with torch.no_grad():
            for X, y in loader:
                X = X.to(self.device)
                logits = self.model(X)
                preds = torch.argmax(logits, dim=1)

                all_preds.append(preds.cpu().numpy())
                all_targets.append(y.numpy())

        y_pred = np.concatenate(all_preds)
        y_true = np.concatenate(all_targets)

        acc = (y_pred == y_true).mean()
        bal_acc = balanced_accuracy_score(y_true, y_pred)

        print("\nðŸ“Š TEST RESULTS")
        print("=" * 60)
        print(f"Accuracy          : {acc*100:.2f}%")
        print(f"Balanced Accuracy : {bal_acc*100:.2f}%")

        print("\nConfusion Matrix:")
        cm = confusion_matrix(y_true, y_pred)
        print(cm)
        
        # Show prediction distribution
        print("\nPrediction distribution:")
        unique, counts = np.unique(y_pred, return_counts=True)
        for cls, cnt in zip(unique, counts):
            name = self.reverse_label_mapping.get(cls, f"class_{cls}")
            print(f"  {name:<6}: {cnt:5d} ({cnt/len(y_pred)*100:.1f}%)")

        print("\nPer-Class Recall:")
        # Get class names dynamically from config (3 classes: wake, nrem, rem)
        class_names = [self.reverse_label_mapping.get(i, f"class_{i}") for i in range(self.num_classes)]
        recalls = recall_score(y_true, y_pred, average=None, zero_division=0, labels=list(range(self.num_classes)))

        for cls, r in zip(class_names, recalls):
            print(f"  {cls:<6}: {r*100:6.2f}%")

        print("\nClassification Report:")
        print(
            classification_report(
                y_true,
                y_pred,
                target_names=class_names,
                digits=3,
                zero_division=0,
            )
        )

        return acc, bal_acc

    # -------------------------------------------------- #
    # Utils
    # -------------------------------------------------- #

    @staticmethod
    def _make_loader(X, y, batch_size: int, shuffle: bool) -> DataLoader:
        dataset = TensorDataset(
            torch.tensor(X, dtype=torch.float32),
            torch.tensor(y, dtype=torch.long),
        )
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

    @staticmethod
    def _make_loader_with_sampler(X, y, batch_size: int, sampler) -> DataLoader:
        """Create loader with weighted sampler for balanced batches"""
        dataset = TensorDataset(
            torch.tensor(X, dtype=torch.float32),
            torch.tensor(y, dtype=torch.long),
        )
        return DataLoader(dataset, batch_size=batch_size, sampler=sampler)

    # -------------------------------------------------- #
    # Save / Load
    # -------------------------------------------------- #

    def save_model(self, model_name: str):
        model_dir = Path(self.config.model.save_dir)
        model_dir.mkdir(parents=True, exist_ok=True)

        model_path = model_dir / f"{model_name}.pt"
        scaler_path = model_dir / f"{model_name}_scaler.pkl"

        torch.save(self.model.state_dict(), model_path)

        with open(scaler_path, "wb") as f:
            pickle.dump(self.scaler, f)

        print(f"\nâœ… Saved model: {model_path}")
        print(f"âœ… Saved scaler: {scaler_path}")