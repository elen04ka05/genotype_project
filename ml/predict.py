
from pathlib import Path

import torch
import pandas as pd

from sklearn.metrics import roc_curve, auc
import numpy as np

from ml.model import GenomicTransformerEncoder, AscochytaClassifier


class AscochytaPredictor:
    CLASS_NAMES = {0: "1", 1: "3", 2: "5", 3: "7"}
    LABEL_MAPPING = {
        1: 0,
        3: 1,
        5: 2,
        7: 3,
    }

    def __init__(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        base_path = Path(__file__).parent

        model_path = (
                base_path
                / "weights"
                / "ascochyta_transformer.pt"
        )

        phenotype_path = (
                base_path.parent
                / "data"
                / "pheno_ascoh.csv"
        )

        if not model_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {model_path}"
            )

        if not phenotype_path.exists():
            raise FileNotFoundError(
                f"Phenotype CSV not found: {phenotype_path}"
            )

        phenotypes_df = pd.read_csv(
            phenotype_path,
            encoding="utf-8-sig"
        )

        required_columns = {"SNP_ID", "Ascochytosis"}

        if not required_columns.issubset(phenotypes_df.columns):
            raise ValueError(
                "Phenotype CSV must contain SNP_ID and Ascochytosis"
            )

        phenotypes_df["SNP_ID"] = (
            phenotypes_df["SNP_ID"].astype(str).str.strip()
        )

        phenotypes_df["Ascochytosis"] = pd.to_numeric(
            phenotypes_df["Ascochytosis"],
            errors="raise"
        )

        self.snp_ids = phenotypes_df["SNP_ID"].tolist()

        raw_labels = phenotypes_df["Ascochytosis"].tolist()

        self.true_labels = []

        for i, label in enumerate(raw_labels):
            label = int(label)

            if label not in self.LABEL_MAPPING:
                raise ValueError(
                    f"Unknown phenotype {label} "
                    f"for SNP_ID {self.snp_ids[i]}"
                )

            self.true_labels.append(
                self.LABEL_MAPPING[label]
            )

        checkpoint = torch.load(
            model_path,
            map_location=self.device,
            weights_only=True,
        )

        config = checkpoint["config"]

        print("CONFIG МОДЕЛИ:")
        print(config)
        print("vocab_size:", config.get("vocab_size"))
        print("pad_id:", config.get("pad_id"))

        self.max_seq_len = int(config["max_seq_len"])
        self.vocab_size = int(config["vocab_size"])
        self.pad_id = int(config["pad_id"])

        num_classes = int(config.get("num_classes", 4))

        if num_classes != 4:
            raise ValueError(
                f"Expected 4 classes, checkpoint has {num_classes}"
            )

        self.encoder = GenomicTransformerEncoder(
            vocab_size=config["vocab_size"],
            max_seq_len=config["max_seq_len"],
            d_model=config["d_model"],
            n_heads=config["n_heads"],
            d_ff=config["d_ff"],
            num_layers=config["num_layers"],
            proj_dim=config["proj_dim"],
            dropout=0.1,
            pad_id=config["pad_id"],
            use_positional_encoding=False,
        )

        self.classifier = AscochytaClassifier(
            input_dim=config["proj_dim"],
            hidden_dim=128,
            num_classes=num_classes,
            dropout=0.1,
        )

        self.encoder.load_state_dict(
            checkpoint["encoder_state_dict"]
        )

        self.classifier.load_state_dict(
            checkpoint["classifier_state_dict"]
        )

        self.encoder.to(self.device).eval()
        self.classifier.to(self.device).eval()

        print("Ascochyta model loaded successfully")
        print(f"Loaded phenotypes: {len(self.true_labels)}")

    @torch.inference_mode()
    def predict(self, sequences):

        if not sequences:
            raise ValueError("No sequences provided")

        if len(sequences) > len(self.true_labels):
            raise ValueError(
                f"Received {len(sequences)} sequences, "
                f"but phenotype CSV contains only "
                f"{len(self.true_labels)} labels. "
                "Cannot match sequences with phenotypes by row order."
            )

        prepared_sequences = []

        for seq in sequences:

            if len(seq) > self.max_seq_len:
                seq = seq[:self.max_seq_len]

            seq = list(seq)

            pad_len = self.max_seq_len - len(seq)

            if pad_len > 0:
                seq.extend([self.pad_id] * pad_len)

            prepared_sequences.append(seq)

        x = torch.tensor(
            prepared_sequences,
            dtype=torch.long,
            device=self.device,
        )

        embeddings = self.encoder(x)

        logits = self.classifier(embeddings)

        probabilities = torch.softmax(logits, dim=1)

        predictions = probabilities.argmax(dim=1)

        results = []

        for i in range(len(sequences)):

            results.append({
                "SNP_ID": self.snp_ids[i],

                "true_class": self.true_labels[i],

                "predicted_class": int(
                    predictions[i].item()
                ),

                "probabilities": [
                    round(float(p), 4)
                    for p in probabilities[i].cpu().tolist()
                ],

                "logits": logits[i].cpu().tolist(),
                "probs_raw": probabilities[i].cpu().tolist(),
            })

        return results

    def compute_metrics(self, results, class_weights=None):
        if not results:
            raise ValueError("No results to compute metrics")

        y_true = torch.tensor(
            [r["true_class"] for r in results],
            dtype=torch.long,
        )
        logits = torch.tensor(
            [r["logits"] for r in results],
            dtype=torch.float32,
        )

        weight = None
        if class_weights is not None:
            weight = torch.as_tensor(class_weights, dtype=torch.float32)

        loss_fn = torch.nn.CrossEntropyLoss(weight=weight)
        loss = loss_fn(logits, y_true).item()

        preds = logits.argmax(dim=1)
        accuracy = (preds == y_true).float().mean().item()

        num_classes = logits.shape[1]
        conf = torch.zeros(num_classes, num_classes, dtype=torch.long)
        for t, p in zip(y_true.tolist(), preds.tolist()):
            conf[t, p] += 1

        per_class_acc = {}
        for k in range(num_classes):
            support = conf[k].sum().item()
            if support == 0:
                per_class_acc[str(k)] = float("nan")
            else:
                per_class_acc[str(k)] = conf[k, k].item() / support

        return {
            "loss": float(loss),
            "accuracy": float(accuracy),
            "per_class_accuracy": per_class_acc,
            "confusion_matrix": conf.tolist(),
            "n_samples": len(results),
        }
    def compute_roc_auc(self, results, positive_class=None):
        if not results:
            raise ValueError("No results to compute ROC/AUC")

        y_true = np.array([r["true_class"] for r in results], dtype=int)
        y_score = np.array([r["probabilities"] for r in results], dtype=float)

        n_classes = y_score.shape[1]
        classes = list(range(n_classes))

        if positive_class is not None:
            if positive_class not in classes:
                raise ValueError(f"positive_class must be in {classes}")
            classes = [positive_class]

        per_class = {}
        auc_values = []

        for k in classes:
            y_bin = (y_true == k).astype(int)

            if y_bin.sum() == 0 or y_bin.sum() == len(y_bin):
                per_class[str(k)] = {
                    "fpr": [], "tpr": [], "auc": float("nan"),
                    "support": int(y_bin.sum()),
                    "skipped": True,
                }
                continue

            fpr, tpr, _ = roc_curve(y_bin, y_score[:, k])
            roc_auc = auc(fpr, tpr)

            per_class[str(k)] = {
                "fpr": fpr.tolist(),
                "tpr": tpr.tolist(),
                "auc": float(roc_auc),
                "support": int(y_bin.sum()),
                "skipped": False,
            }
            auc_values.append(roc_auc)

        out = {"per_class": per_class}

        if positive_class is None and auc_values:
            out["macro_auc"] = float(np.mean(auc_values))

        return out