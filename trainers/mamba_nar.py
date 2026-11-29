# SPDX-License-Identifier: Apache-2.0
from core.ocr_manager import OCRManager
from torch.nn import CrossEntropyLoss
import torch
from core.ocr_utils import LM_ind_to_str
from torch.cuda.amp import autocast
import time

class MambaNARManager(OCRManager):

    def __init__(self, params):
        super(MambaNARManager, self).__init__(params)

    def extract_features(self, x):
        """ Extract visual features from the encoder and flatten for sequence processing """
        with autocast(enabled=self.params["training_params"]["use_amp"]):
            raw_features = self.models["encoder"](x)  # Shape (B, C, H, W)
            pos_features = self.models["decoder"].features_updater.get_pos_features(raw_features)
            b, c, h, w = pos_features.size()
            # Max pool along height dimension to get a sequence along the width
            features = raw_features.max(dim=2)[0]  # (B, C, W)
            features = features.permute(0, 2, 1)  # (B, W, C)
            return features, (h, w)

    def train_batch(self, batch_data, metric_names):
        loss_func = CrossEntropyLoss(ignore_index=self.dataset.tokens["pad"])

        x = batch_data["imgs"].to(self.device)
        y = batch_data["labels"].to(self.device)  # (B, L_gt)
        y_len = batch_data["labels_len"]

        features, _ = self.extract_features(x)  # (B, Sv, D)

        with autocast(enabled=self.params["training_params"]["use_amp"]):
            # Non-AR: one-shot logits for L slots (B, L, V)
            logits = self.models["decoder"](features)

            # Align labels to fixed L (truncate or pad already done in your dataset)
            L = logits.size(1)
            y_target = y[:, 1:L+1]

            loss_ce = loss_func(logits.transpose(1, 2), y_target)
            sum_loss = loss_ce

            with autocast(enabled=False):
                self.backward_loss(sum_loss)
                self.step_optimizers()
                self.zero_optimizers()

            # Greedy predictions for metrics (truncate per sample length if you prefer)
            pred_tokens = torch.argmax(logits, dim=-1).detach().cpu().numpy()
            pred_tokens = [pred_tokens[i, :y_len[i]] for i in range(x.size(0))]
            str_x = [LM_ind_to_str(self.dataset.charset, t, oov_symbol="") for t in pred_tokens]

        values = {
            "nb_samples": x.size(0),
            "str_y": batch_data["raw_labels"],
            "str_x": str_x,
            "loss": sum_loss.item(),
            "loss_ce": loss_ce.item(),
            "syn_max_lines": self.dataset.train_dataset.get_syn_max_lines() if self.params["dataset_params"]["config"]["synthetic_data"] else 0,
        }
        return values


    def evaluate_batch(self, batch_data, metric_names):
        x = batch_data["imgs"].to(self.device)
        y_len = batch_data["labels_len"]

        start_time = time.time()
        with autocast(enabled=self.params["training_params"]["use_amp"]):
            features, _ = self.extract_features(x)
            logits = self.models["decoder"](features)  # (B, L, V)

            probs = torch.softmax(logits, dim=-1)
            conf, pred = probs.max(dim=-1)  # (B, L), (B, L)
            pred = pred.detach().cpu().numpy()

            # How the 500 slots are cut into a transcription (training_params["nar_length"]):
            #   "oracle": keep the first y_len slots, y_len being the true length of the line (default, as in the paper)
            #   "none":   keep every slot; special tokens (end, padding) are skipped
            #   "end":    stop at the first end token, like the autoregressive decoder (no ground truth needed)
            mode = self.params["training_params"].get("nar_length", "oracle")
            if mode == "oracle":
                pred = [pred[i, :y_len[i]] for i in range(x.size(0))]
            str_x = [LM_ind_to_str(self.dataset.charset, t, oov_symbol="", stop_at_end=(mode == "end")) for t in pred]
            confidence_scores = [c.item() for c in conf.flatten()]

        process_time = time.time() - start_time
        values = {
            "nb_samples": x.size(0),
            "str_y": batch_data["raw_labels"],
            "str_x": str_x,
            "confidence_score": confidence_scores,
            "time": process_time,
        }
        return values
