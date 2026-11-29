# SPDX-License-Identifier: Apache-2.0
import os
import time

import numpy as np
import torch
from torch.cuda.amp import autocast
from torch.nn import CrossEntropyLoss

from core.ocr_manager import OCRManager
from core.ocr_utils import LM_ind_to_str


class MambaARManager(OCRManager):

    def __init__(self, params):
        super(MambaARManager, self).__init__(params)

    def extract_features(self, x):
        """Extract visual features from the encoder and flatten for sequence processing"""
        with autocast(enabled=self.params["training_params"]["use_amp"]):
            raw_features = self.models["encoder"](x)
            pos_features = self.models["decoder"].features_updater.get_pos_features(raw_features)
            b, c, h, w = pos_features.size()
            features = pos_features.permute(0, 2, 3, 1).reshape(b, h * w, c)
            return features, (h, w)

    def train_batch(self, batch_data, metric_names):
        loss_func = CrossEntropyLoss(ignore_index=self.dataset.tokens["pad"], label_smoothing=0.1)

        x = batch_data["imgs"].to(self.device)
        y = batch_data["labels"].to(self.device)
        y_len = batch_data["labels_len"]

        features, _ = self.extract_features(x)

        with autocast(enabled=self.params["training_params"]["use_amp"]):
            logits = self.models["decoder"](features, y[:, :-1])
            loss_ce = loss_func(logits.transpose(1, 2), y[:, 1:])
            sum_loss = loss_ce

            with autocast(enabled=False):
                self.backward_loss(sum_loss)
                self.step_optimizers()
                self.zero_optimizers()

            predicted_tokens = torch.argmax(logits, dim=-1).detach().cpu().numpy()
            predicted_tokens = [predicted_tokens[i, :y_len[i]] for i in range(x.size(0))]
            str_x = [LM_ind_to_str(self.dataset.charset, t, oov_symbol="", stop_at_end=True) for t in predicted_tokens]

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
        """Autoregressive greedy decoding with the Mamba recurrent state cache"""
        x = batch_data["imgs"].to(self.device)
        max_chars = self.params["training_params"]["max_char_prediction"]

        start_time = time.time()
        features, _ = self.extract_features(x)

        b = x.size(0)
        vision_seq_len = features.size(1)
        model_dtype = next(self.models["decoder"].parameters()).dtype

        max_total_seqlen = vision_seq_len + max_chars + 10
        inference_cache = self.models["decoder"].backbone.allocate_inference_cache(
            batch_size=b,
            max_seqlen=max_total_seqlen,
            dtype=model_dtype
        )

        predicted_tokens = torch.ones((b, 1), dtype=torch.long, device=self.device) * self.dataset.tokens["start"]
        confidence_scores = []
        reached_end = torch.zeros((b,), dtype=torch.bool, device=self.device)

        class InferenceParams:
            def __init__(self):
                self.seqlen_offset = 0
                self.max_seqlen = 0
                self.key_value_memory_dict = {}

        seqlen_offset = 0
        for i in range(max_chars):
            inference_params = InferenceParams()
            inference_params.seqlen_offset = seqlen_offset
            inference_params.max_seqlen = max_total_seqlen
            inference_params.key_value_memory_dict = inference_cache

            if i == 0:
                logits = self.models["decoder"].forward_with_cache(
                    features, predicted_tokens,
                    inference_params=inference_params,
                    is_first_step=True
                )
                seqlen_offset = vision_seq_len + 1
            else:
                logits = self.models["decoder"].forward_with_cache(
                    features, predicted_tokens[:, -1:],
                    inference_params=inference_params,
                    is_first_step=False
                )
                seqlen_offset += 1

            next_token_probs = torch.softmax(logits[:, -1, :], dim=-1)
            next_tokens = torch.argmax(next_token_probs, dim=-1, keepdim=True)
            confidence_scores.append(torch.max(next_token_probs, dim=-1).values)

            predicted_tokens = torch.cat([predicted_tokens, next_tokens], dim=1)

            reached_end |= next_tokens.squeeze(-1) == self.dataset.tokens["end"]
            if torch.all(reached_end):
                break

        predicted_tokens = predicted_tokens[:, 1:].detach().cpu().numpy()
        confidence_scores = torch.cat(confidence_scores, dim=0).cpu().numpy()
        str_x = [LM_ind_to_str(self.dataset.charset, t, oov_symbol="", stop_at_end=True) for t in predicted_tokens]
        process_time = time.time() - start_time

        values = {
            "nb_samples": x.size(0),
            "str_y": batch_data["raw_labels"],
            "str_x": str_x,
            "confidence_score": confidence_scores.tolist() if isinstance(confidence_scores, np.ndarray) else confidence_scores,
            "time": process_time,
        }

        # Optionally save the predicted transcriptions: <predictions_dir>/<set>/<image name>.txt
        predictions_dir = self.params["training_params"].get("predictions_dir")
        if predictions_dir and "names" in batch_data:
            for i in range(len(values["str_x"])):
                raw_name = batch_data["names"][i]
                # Strip leading dataset tag, e.g. 'DATASET/valid/valid_0.jpeg' -> 'valid/valid_0.jpeg'
                relative_path = '/'.join(raw_name.split('/')[1:]) if '/' in raw_name else raw_name
                relative_path = os.path.splitext(relative_path)[0]
                txt_path = os.path.join(predictions_dir, relative_path + ".txt")
                os.makedirs(os.path.dirname(txt_path), exist_ok=True)
                with open(txt_path, "w", encoding="utf-8") as f:
                    f.write(values["str_x"][i])

        return values
