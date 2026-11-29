#!/usr/bin/env python
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2023, Albert Gu, Tri Dao.
"""
Mamba decoders used in the benchmark, with the building blocks they share.

    VisionMambaAR   autoregressive decoder (visual tokens + text tokens in one Mamba sequence)
    VisionMambaNAR  non-autoregressive decoder (learned query slots + cross-attention)
    VisionMambaCTC  CTC decoder (stack of bidirectional Mamba blocks over the visual sequence)
"""

import math
from functools import partial

import torch
import torch.nn as nn
from torch.nn import Conv1d
from torch.nn.functional import log_softmax

from mamba_ssm.modules.mamba_simple import Mamba
from mamba_ssm.modules.block import Block

try:
    from mamba_ssm.ops.triton.layer_norm import RMSNorm, layer_norm_fn, rms_norm_fn
except ImportError:
    RMSNorm, layer_norm_fn, rms_norm_fn = None, None, None


# ======================================================================================
# Shared building blocks
# ======================================================================================

class PositionalEncoding2D(nn.Module):

    def __init__(self, dim, h_max, w_max, device):
        super(PositionalEncoding2D, self).__init__()
        self.h_max = h_max
        self.max_w = w_max
        self.dim = dim
        self.pe = torch.zeros((1, dim, h_max, w_max), device=device, requires_grad=False)

        div = torch.exp(-torch.arange(0., dim // 2, 2) / dim * torch.log(torch.tensor(10000.0))).unsqueeze(1)
        w_pos = torch.arange(0., w_max)
        h_pos = torch.arange(0., h_max)
        self.pe[:, :dim // 2:2, :, :] = torch.sin(h_pos * div).unsqueeze(0).unsqueeze(3).repeat(1, 1, 1, w_max)
        self.pe[:, 1:dim // 2:2, :, :] = torch.cos(h_pos * div).unsqueeze(0).unsqueeze(3).repeat(1, 1, 1, w_max)
        self.pe[:, dim // 2::2, :, :] = torch.sin(w_pos * div).unsqueeze(0).unsqueeze(2).repeat(1, 1, h_max, 1)
        self.pe[:, dim // 2 + 1::2, :, :] = torch.cos(w_pos * div).unsqueeze(0).unsqueeze(2).repeat(1, 1, h_max, 1)

    def forward(self, x):
        """
        Add 2D positional encoding to x
        x: (B, C, H, W)
        """
        return x + self.pe[:, :, :x.size(2), :x.size(3)]


class FeaturesUpdater(nn.Module):
    """
    Module that handle 2D positional encoding
    """
    def __init__(self, params):
        super(FeaturesUpdater, self).__init__()
        self.enc_dim = params["enc_dim"]
        self.enc_h_max = params["h_max"]
        self.enc_w_max = params["w_max"]
        self.pe_2d = PositionalEncoding2D(self.enc_dim, self.enc_h_max, self.enc_w_max, params["device"])
        self.use_2d_positional_encoding = "use_2d_pe" not in params or params["use_2d_pe"]
        
    def get_pos_features(self, features):
        if self.use_2d_positional_encoding:
            return self.pe_2d(features)
        return features


def create_block(
    d_model,
    ssm_cfg=None,
    norm_epsilon=1e-5,
    rms_norm=False,
    residual_in_fp32=False,
    fused_add_norm=False,
    layer_idx=None,
    device=None,
    dtype=None,
):
    if ssm_cfg is None:
        ssm_cfg = {}
    factory_kwargs = {"device": device, "dtype": dtype}
    mixer_cls = partial(Mamba, layer_idx=layer_idx, **ssm_cfg, **factory_kwargs)
    norm_cls = partial(
        nn.LayerNorm if not rms_norm else RMSNorm, eps=norm_epsilon, **factory_kwargs
    )
    block = Block(
        d_model,
        mixer_cls,
        mlp_cls=nn.Identity,  
        norm_cls=norm_cls,
        fused_add_norm=fused_add_norm,
        residual_in_fp32=residual_in_fp32,
    )
    block.layer_idx = layer_idx
    return block


# https://github.com/huggingface/transformers/blob/c28d04e9e252a1a099944e325685f14d242ecdcd/src/transformers/models/gpt2/modeling_gpt2.py#L454
def _init_weights(
    module,
    n_layer,
    initializer_range=0.02,  # Now only used for embedding layer.
    rescale_prenorm_residual=True,
    n_residuals_per_layer=1,  # Change to 2 if we have MLP
):
    if isinstance(module, nn.Linear):
        if module.bias is not None:
            if not getattr(module.bias, "_no_reinit", False):
                nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, std=initializer_range)

    if rescale_prenorm_residual:
        # Reinitialize selected weights subject to the OpenAI GPT-2 Paper Scheme:
        #   > A modified initialization which accounts for the accumulation on the residual path with model depth. Scale
        #   > the weights of residual layers at initialization by a factor of 1/√N where N is the # of residual layers.
        #   >   -- GPT-2 :: https://openai.com/blog/better-language-models/
        #
        # Reference (Megatron-LM): https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/model/gpt_model.py
        for name, p in module.named_parameters():
            if name in ["out_proj.weight", "fc2.weight"]:
                # Special Scaled Initialization --> There are 2 Layer Norms per Transformer Block
                # Following Pytorch init, except scale by 1/sqrt(2 * n_layer)
                # We need to reinit p since this code could be called multiple times
                # Having just p *= scale would repeatedly scale it down
                nn.init.kaiming_uniform_(p, a=math.sqrt(5))
                with torch.no_grad():
                    p /= math.sqrt(n_residuals_per_layer * n_layer)


class MultiModalConnectorLayer(nn.Module):
    """Single layer of the MultiModalConnector"""
    def __init__(self, d_model, dropout_rate=None, ssm_cfg=None):
        super(MultiModalConnectorLayer, self).__init__()
        self.d_model = d_model
        
        self.mamba = Mamba(d_model, **ssm_cfg)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        
        self.linear1 = nn.Linear(d_model, d_model)
        self.linear2 = nn.Linear(d_model, d_model)
        self.gelu = nn.GELU()
        
        self.dropout = dropout_rate
        if self.dropout:
            self.dropout_f = nn.Dropout(dropout_rate)

    def forward(self, x):        
        x_norm = self.norm1(x)
        
        gelu_linear1_output = self.gelu(self.linear1(x_norm))
                
        # Forward Output
        forward_output = self.mamba(gelu_linear1_output)

        # Backward Output
        backward_output = torch.flip(self.mamba(torch.flip(gelu_linear1_output, dims=[1])), dims=[1])

        # Combining forward and backward
        if self.dropout:
            output_add_norm = self.norm2(self.dropout_f(forward_output + backward_output))
        else:
            output_add_norm = self.norm2(forward_output + backward_output)
        
        output_feed_forward = self.linear2(output_add_norm)
        
        if self.dropout:
            output = self.norm3(output_add_norm + self.dropout_f(output_feed_forward))
        else:
            output = self.norm3(output_add_norm + output_feed_forward)
        
        return output


class MultiModalConnectorV2(nn.Module):
    def __init__(self, d_model, dropout_rate=None, ssm_cfg=None):
        super(MultiModalConnectorV2, self).__init__()
        self.d_model = d_model
        
        self.mamba = Mamba(d_model, **ssm_cfg)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        
        self.linear1 = nn.Linear(d_model, d_model)
        self.linear2 = nn.Linear(d_model, d_model)
        self.gelu = nn.GELU()
        
        self.dropout = dropout_rate
        if self.dropout:
            self.dropout_f = nn.Dropout(dropout_rate)


class MultiModalConnectorV2M(nn.Module):
    """Multi-layer MultiModalConnector"""
    def __init__(self, d_model, dropout_rate=None, ssm_cfg=None, num_layers=1):
        super(MultiModalConnectorV2M, self).__init__()
        self.d_model = d_model
        self.num_layers = num_layers
        
        # Create a list of layers
        self.layers = nn.ModuleList([
            MultiModalConnectorLayer(d_model, dropout_rate, ssm_cfg)
            for _ in range(num_layers)
        ])

    def forward(self, x):
        # Pass through each layer sequentially
        for layer in self.layers:
            x = layer(x)
        return x


class MixerModel(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_layer: int,
        ssm_cfg=None,
        norm_epsilon: float = 1e-5,
        rms_norm: bool = False,
        initializer_cfg=None,
        fused_add_norm=False,
        residual_in_fp32=False,
        dropout_rate=None,
        device=None,
        dtype=None,
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.residual_in_fp32 = residual_in_fp32

        # We change the order of residual and layer norm:
        # Instead of LN -> Attn / MLP -> Add, we do:
        # Add -> LN -> Attn / MLP / Mixer, returning both the residual branch (output of Add) and
        # the main branch (output of MLP / Mixer). The model definition is unchanged.
        # This is for performance reason: we can fuse add + layer_norm.
        self.fused_add_norm = fused_add_norm
        if self.fused_add_norm:
            if layer_norm_fn is None or rms_norm_fn is None:
                raise ImportError("Failed to import Triton LayerNorm / RMSNorm kernels")

        self.layers = nn.ModuleList(
            [
                create_block(
                    d_model,
                    ssm_cfg=ssm_cfg,
                    norm_epsilon=norm_epsilon,
                    rms_norm=rms_norm,
                    residual_in_fp32=residual_in_fp32,
                    fused_add_norm=fused_add_norm,
                    layer_idx=i,
                    **factory_kwargs,
                )
                for i in range(n_layer)
            ]
        )

        self.norm_f = (nn.LayerNorm if not rms_norm else RMSNorm)(
            d_model, eps=norm_epsilon, **factory_kwargs
        )
        
        self.dropout = dropout_rate
        if self.dropout:
            self.dropout_f = nn.Dropout(dropout_rate)

        self.apply(
            partial(
                _init_weights,
                n_layer=n_layer,
                **(initializer_cfg if initializer_cfg is not None else {}),
            )
        )

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        return {
            i: layer.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype, **kwargs)
            for i, layer in enumerate(self.layers)
        }
        

    def forward(self, input_ids, inference_params=None):
        hidden_states = input_ids
        
        if self.dropout:
            hidden_states = self.dropout_f(hidden_states)
            
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(
                hidden_states, residual, inference_params=inference_params
            )
            # if self.training:
            #     hidden_states = self.add_noise(hidden_states)

            if self.dropout:
                hidden_states = self.dropout_f(hidden_states)
        if not self.fused_add_norm:
            residual = (hidden_states + residual) if residual is not None else hidden_states
            hidden_states = self.norm_f(residual.to(dtype=self.norm_f.weight.dtype))
        else:
            # Set prenorm=False here since we don't need the residual
            fused_add_norm_fn = rms_norm_fn if isinstance(self.norm_f, RMSNorm) else layer_norm_fn
            hidden_states = fused_add_norm_fn(
                hidden_states,
                self.norm_f.weight,
                self.norm_f.bias,
                eps=self.norm_f.eps,
                residual=residual,
                prenorm=False,
                residual_in_fp32=self.residual_in_fp32,
            )
        return hidden_states


# ======================================================================================
# Autoregressive decoder
# ======================================================================================

class VisionMambaAR(nn.Module):
    def __init__(
        self,
        params,
        # config: MambaConfig,
        initializer_cfg=None,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.config = params["mamba_config"]
        self.enc_dim = params["enc_dim"]
        embedding_size = params["vocab_size"]+4 if params["use_reset"] else params["vocab_size"]+3
        self.emb = nn.Embedding(num_embeddings=embedding_size, embedding_dim=self.enc_dim)
        
        # Segment embeddings: 0 for visual features, 1 for text tokens
        self.segment_embeddings = nn.Embedding(num_embeddings=2, embedding_dim=self.enc_dim)
        
        self.features_updater = FeaturesUpdater(params)
        
        self.backbone = MixerModel(
            d_model=self.config["d_model"],
            n_layer=self.config["n_layer"],
            ssm_cfg=self.config["ssm_cfg"],
            rms_norm=self.config["rms_norm"],
            initializer_cfg=initializer_cfg,
            fused_add_norm=self.config["fused_add_norm"],
            residual_in_fp32=self.config["residual_in_fp32"],
            dropout_rate=self.config["dec_res_dropout"],
            device=device,
            dtype=dtype,
        )
        
        if(self.config.get("multimodal_connector", None) != None):
            if(self.config["multimodal_connector"]) == "v2":
                if(self.config.get("mc_layer", None)) == None:
                    self.multimodal_connector = MultiModalConnectorV2(d_model=self.config["d_model"], dropout_rate=None, ssm_cfg=self.config["ssm_cfg"])
                else:
                    self.multimodal_connector = MultiModalConnectorV2M(d_model=self.config["d_model"], dropout_rate=None, ssm_cfg=self.config["ssm_cfg"], num_layers=self.config.get("mc_layer", None))

        
        if(self.config["dec_pred_dropout"]):
            self.dropout = nn.Dropout(self.config["dec_pred_dropout"])
        else:
            self.dropout = None
        
        self.predictions_vocab = params["vocab_size"] + 1
        
        # Character prediction head
        self.lm_head = nn.Linear(self.config["d_model"], self.predictions_vocab, bias=False)

        self.apply(
            partial(
                _init_weights,
                n_layer=self.config["n_layer"],
                **(initializer_cfg if initializer_cfg is not None else {}),
            )
        )
        
    def forward(self, vision_features, predictions):
        """
        vision_features: Tensor of shape (batch_size, sequence_length, d_model)
        representing encoded document features.
        predictions: Tensor of shape (batch_size, sequence_length) representing token IDs
        """
        batch_size = vision_features.size(0)
        
        if(self.config.get("multimodal_connector", None) != None):
            multimodal_connector_output = self.multimodal_connector(vision_features)
        else:
            multimodal_connector_output = vision_features
        
        num_pred = predictions.size(1)
        vision_seq_len = multimodal_connector_output.size(1)
        
        # Get text token embeddings
        predictions_tokens = self.emb(predictions)
        
        # Create segment IDs
        # 0 for visual features, 1 for text tokens
        visual_segment_ids = torch.zeros(batch_size, vision_seq_len, dtype=torch.long, device=vision_features.device)
        text_segment_ids = torch.ones(batch_size, num_pred, dtype=torch.long, device=vision_features.device)
        
        # Get segment embeddings
        visual_segment_emb = self.segment_embeddings(visual_segment_ids)
        text_segment_emb = self.segment_embeddings(text_segment_ids)
        
        # Add segment embeddings to the respective features
        multimodal_connector_output = multimodal_connector_output + visual_segment_emb
        predictions_tokens = predictions_tokens + text_segment_emb
        
        # Concatenate visual and text features
        hidden_states = torch.cat((multimodal_connector_output, predictions_tokens), dim=1)
        
        # Process through the backbone (MixerModel or Mamba)
        outputs = self.backbone(hidden_states)
        
        # Predict characters
        if(self.dropout):
            logits = self.lm_head(self.dropout(outputs))
        else:
            logits = self.lm_head(outputs)
        
        return logits[:, -num_pred:, :]
    
    def forward_with_cache(self, vision_features, predictions, inference_params=None, is_first_step=False):
        """
        Forward pass with caching support for autoregressive generation.
        
        Args:
            vision_features: Vision encoder output (B, seq_len, d_model)
            predictions: Token IDs (B, num_tokens)
            inference_params: Cache object with seqlen_offset and layer states
            is_first_step: If True, processes vision features; otherwise only text
        
        Returns:
            logits: (B, num_tokens, vocab_size)
        """
        batch_size = vision_features.size(0)
        num_pred = predictions.size(1)
        
        # Get text token embeddings
        predictions_tokens = self.emb(predictions)
        text_segment_ids = torch.ones(batch_size, num_pred, dtype=torch.long, device=vision_features.device)
        text_segment_emb = self.segment_embeddings(text_segment_ids)
        predictions_tokens = predictions_tokens + text_segment_emb
        
        if is_first_step:
            # First iteration: process vision + text together
            if self.config.get("multimodal_connector", None) is not None:
                multimodal_connector_output = self.multimodal_connector(vision_features)
            else:
                multimodal_connector_output = vision_features
            
            vision_seq_len = multimodal_connector_output.size(1)
            visual_segment_ids = torch.zeros(batch_size, vision_seq_len, dtype=torch.long, device=vision_features.device)
            visual_segment_emb = self.segment_embeddings(visual_segment_ids)
            multimodal_connector_output = multimodal_connector_output + visual_segment_emb
            
            hidden_states = torch.cat((multimodal_connector_output, predictions_tokens), dim=1)
        else:
            # Subsequent iterations: only new tokens
            hidden_states = predictions_tokens
        
        # Process through backbone with caching
        outputs = self.backbone(hidden_states, inference_params=inference_params)
        
        # Get logits
        if self.dropout:
            logits = self.lm_head(self.dropout(outputs))
        else:
            logits = self.lm_head(outputs)
        
        return logits


# ======================================================================================
# Non-autoregressive decoder
# ======================================================================================

class CrossAttentionLayer(nn.Module):
    """
    Cross-attention where queries attend to visual features (keys/values).
    """
    def __init__(self, d_model, n_heads=8, dropout=0.1, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        
        # Query projection (for static queries)
        self.q_proj = nn.Linear(d_model, d_model, device=device, dtype=dtype)
        
        # Key and Value projections (for visual features)
        self.k_proj = nn.Linear(d_model, d_model, device=device, dtype=dtype)
        self.v_proj = nn.Linear(d_model, d_model, device=device, dtype=dtype)
        
        # Output projection
        self.out_proj = nn.Linear(d_model, d_model, device=device, dtype=dtype)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5
        
    def forward(self, queries, visual_features, attention_mask=None):
        """
        Args:
            queries: (B, L, D) - static query embeddings
            visual_features: (B, Sv, D) - encoded visual features
            attention_mask: optional (B, L, Sv)
        
        Returns:
            (B, L, D) - queries enriched with visual information
        """
        B, L, D = queries.shape
        Sv = visual_features.size(1)
        
        # Project queries, keys, values
        Q = self.q_proj(queries)  # (B, L, D)
        K = self.k_proj(visual_features)  # (B, Sv, D)
        V = self.v_proj(visual_features)  # (B, Sv, D)
        
        # Reshape for multi-head attention: (B, num_heads, seq_len, head_dim)
        Q = Q.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)  # (B, H, L, D_h)
        K = K.view(B, Sv, self.n_heads, self.head_dim).transpose(1, 2)  # (B, H, Sv, D_h)
        V = V.view(B, Sv, self.n_heads, self.head_dim).transpose(1, 2)  # (B, H, Sv, D_h)
        
        # Scaled dot-product attention
        # (B, H, L, D_h) @ (B, H, D_h, Sv) -> (B, H, L, Sv)
        attn_weights = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        
        if attention_mask is not None:
            attn_weights = attn_weights.masked_fill(attention_mask == 0, float('-inf'))
        
        attn_weights = torch.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # (B, H, L, Sv) @ (B, H, Sv, D_h) -> (B, H, L, D_h)
        attn_output = torch.matmul(attn_weights, V)
        
        # Concatenate heads: (B, H, L, D_h) -> (B, L, H*D_h) = (B, L, D)
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, L, D)
        
        # Output projection
        output = self.out_proj(attn_output)
        
        return output


class CrossAttentionBlock(nn.Module):
    """
    Complete cross-attention block with residual connection and feedforward.
    """
    def __init__(self, d_model, n_heads=8, dropout=0.1, device=None, dtype=None):
        super().__init__()
        
        # Cross-attention layer
        self.cross_attn = CrossAttentionLayer(d_model, n_heads, dropout, device, dtype)
        
        # Layer norms
        self.norm1 = nn.LayerNorm(d_model, device=device, dtype=dtype)
        self.norm2 = nn.LayerNorm(d_model, device=device, dtype=dtype)
        
        # Feedforward network
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4, device=device, dtype=dtype),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model, device=device, dtype=dtype),
            nn.Dropout(dropout)
        )
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, queries, visual_features, attention_mask=None):
        """
        Args:
            queries: (B, L, D)
            visual_features: (B, Sv, D)
            attention_mask: optional
        
        Returns:
            (B, L, D)
        """
        # Cross-attention with residual
        attn_output = self.cross_attn(queries, visual_features, attention_mask)
        queries = self.norm1(queries + self.dropout(attn_output))
        
        # Feedforward with residual
        ffn_output = self.ffn(queries)
        queries = self.norm2(queries + ffn_output)
        
        return queries


class StaticQueryEmbedding(nn.Module):
    def __init__(self, max_seq_len: int, d_model: int):
        super().__init__()
        # Learnable static queries, one per character slot
        self.query = nn.Parameter(torch.randn(max_seq_len, d_model) * 0.02)

    def forward(self, batch_size: int, device):
        # (B, L, D)
        return self.query.unsqueeze(0).repeat(batch_size, 1, 1).to(device)


class VisionMambaNAR(nn.Module):
    def __init__(
        self,
        params,
        initializer_cfg=None,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.config = params["mamba_config"]
        self.enc_dim = params["enc_dim"]
        self.max_seq_len = self.config["max_char_prediction"]
        
        embedding_size = params["vocab_size"]+4 if params["use_reset"] else params["vocab_size"]+3
        self.emb = nn.Embedding(num_embeddings=embedding_size, embedding_dim=self.enc_dim)
        
        # Segment embeddings: 0=visual, 1=query
        self.segment_embeddings = nn.Embedding(num_embeddings=2, embedding_dim=self.enc_dim)
        
        self.features_updater = FeaturesUpdater(params)
        
        # === NEW: Cross-attention module ===
        cross_attn_config = params.get("cross_attention", {})
        if cross_attn_config.get("enabled", True):
            n_cross_attn_layers = cross_attn_config.get("n_layers", 2)
            self.cross_attention_layers = nn.ModuleList([
                CrossAttentionBlock(
                    d_model=self.config["d_model"],
                    n_heads=cross_attn_config.get("n_heads", 8),
                    dropout=cross_attn_config.get("dropout", 0.1),
                    device=device,
                    dtype=dtype
                )
                for _ in range(n_cross_attn_layers)
            ])
        else:
            self.cross_attention_layers = None
        
        # Mamba backbone
        self.backbone = MixerModel(
            d_model=self.config["d_model"],
            n_layer=self.config["n_layer"],
            ssm_cfg=self.config["ssm_cfg"],
            rms_norm=self.config["rms_norm"],
            initializer_cfg=initializer_cfg,
            fused_add_norm=self.config["fused_add_norm"],
            residual_in_fp32=self.config["residual_in_fp32"],
            dropout_rate=self.config["dec_res_dropout"],
            device=device,
            dtype=dtype,
        )
        
        # Multimodal connector (optional)
        if self.config.get("multimodal_connector", None) is not None:
            self.multimodal_connector = MultiModalConnectorV2M(
                d_model=self.config["d_model"],
                dropout_rate=None,
                ssm_cfg=self.config["ssm_cfg"],
                num_layers=self.config["mc_layer"]
            )
        else:
            self.multimodal_connector = None
        
        # Dropout before prediction
        if(self.config["dec_pred_dropout"]):
            self.dropout = nn.Dropout(self.config["dec_pred_dropout"])
        else:
            self.dropout = None
        
        self.predictions_vocab = params["vocab_size"] + 1
        self.lm_head = nn.Linear(self.config["d_model"], self.predictions_vocab, bias=False)
        
        # Static character queries
        self.query_embed = StaticQueryEmbedding(self.max_seq_len, self.config["d_model"])
        
        self.apply(
            partial(
                _init_weights,
                n_layer=self.config["n_layer"],
                **(initializer_cfg if initializer_cfg is not None else {}),
            )
        )
    
    def forward(self, vision_features):
        """
        Non-autoregressive forward with cross-attention:
          - vision_features: (B, Sv, D)
          - returns logits for all character slots at once: (B, L, V)
        """
        bsz, seq_v, d = vision_features.shape
        
        # Optional multimodal connector over visual seq
        if self.multimodal_connector is not None:
            vision_features = self.multimodal_connector(vision_features)
        
        # Segment embeddings for visual tokens
        visual_seg_ids = torch.zeros(bsz, seq_v, dtype=torch.long, device=vision_features.device)
        vision_features = vision_features + self.segment_embeddings(visual_seg_ids)
        
        # === Static queries ===
        queries = self.query_embed(bsz, vision_features.device)  # (B, L, D)
        query_seg_ids = torch.ones(bsz, self.max_seq_len, dtype=torch.long, device=vision_features.device)
        queries = queries + self.segment_embeddings(query_seg_ids)
        
        # === NEW: Cross-attention between queries and visual features ===
        if self.cross_attention_layers is not None:
            for cross_attn_layer in self.cross_attention_layers:
                queries = cross_attn_layer(queries, vision_features)
        
        # Now we have two options:
        
        # OPTION 1: Only feed enriched queries to Mamba (recommended)
        # hidden_states = queries  # (B, L, D)
        
        # OPTION 2: Concatenate visual features and enriched queries (original approach)
        hidden_states = torch.cat([vision_features, queries], dim=1)  # (B, Sv+L, D)
        
        # Mamba backbone
        outputs = self.backbone(hidden_states)  # (B, L, D) or (B, Sv+L, D)
        
        # If using OPTION 2, extract query positions
        if outputs.size(1) > self.max_seq_len:
            query_outputs = outputs[:, -self.max_seq_len:, :]
        else:
            query_outputs = outputs
        
        # Vocabulary logits
        logits = self.lm_head(
            self.dropout(query_outputs) if self.dropout else query_outputs
        )  # (B, L, V)
        
        return logits


# ======================================================================================
# CTC decoder
# ======================================================================================

class VisionCTCBLock(nn.Module):
    def __init__(self,
        config: None,
        initializer_cfg=None,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.config = config
                        
        self.d_model = self.config["d_model"]
        self.ssm_cfg = self.config["ssm_cfg"]
        self.mamba1 = Mamba(self.d_model, **self.ssm_cfg)
        self.mamba2 = Mamba(self.d_model, **self.ssm_cfg)

        self.norm1 = nn.LayerNorm(self.d_model)
        self.norm2 = nn.LayerNorm(self.d_model)
        self.norm3 = nn.LayerNorm(self.d_model)
        
        self.linear1 = nn.Linear(self.d_model, self.d_model)
        self.linear2 = nn.Linear(self.d_model, self.d_model)
        self.gelu = nn.GELU()
        
        self.dropout = self.config["dec_res_dropout"]
        if self.dropout:
            self.dropout_f = nn.Dropout(self.config["dec_res_dropout"])

    def forward(self, x):        
                
        x_norm = self.norm1(x)
        
        gelu_linear1_output = self.gelu(self.linear1(x_norm))
                
        # Forward Output
        forward_output = self.mamba1(gelu_linear1_output)

        # Backward Output
        backward_output = torch.flip(self.mamba2(torch.flip(gelu_linear1_output, dims=[1])), dims=[1])

        # Combining forward and backward
        
        output_add_norm = self.norm2(forward_output + backward_output)
        
        if self.dropout:
            output_add_norm = self.dropout_f(output_add_norm)
        
        output_feed_forward = self.linear2(output_add_norm)

        output = self.norm3(output_feed_forward + x_norm)
        
        return output


class VisionMambaCTC(nn.Module):
    def __init__(self,
        params,
        initializer_cfg=None,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.config = params["mamba_config"]
                
        
        self.predictions_vocab = params["vocab_size"] + 1
        
        self.layers = nn.ModuleList(
            [
                VisionCTCBLock(config=self.config)
                for i in range(self.config["n_layer"],)
            ]
        )
        
        # self.lm_head = nn.Linear(self.config["d_model"], self.predictions_vocab, bias=False)
        
        self.lm_head = Conv1d(in_channels=self.config["d_model"], out_channels=self.predictions_vocab, kernel_size=1)

        
        self.dropout = self.config["dec_res_dropout"]
        if self.dropout:
            self.dropout_f = nn.Dropout(self.config["dec_res_dropout"])
        
        self.apply(
            partial(
                _init_weights,
                n_layer=self.config["n_layer"],
                **(initializer_cfg if initializer_cfg is not None else {}),
            )
        )

    def forward(self, x):        
        
        # Flatten the spatial dimensions to create a sequence
            
        b, c, h, w = x.size()

        # Flatten the spatial dimensions to create a sequence
        output = x.permute(0, 2, 3, 1).reshape(b, h * w, c)
                
        for layer in self.layers:
            output = layer(
                output,
            )

            if self.dropout:
                output = self.dropout_f(output)
        
        logits = self.lm_head(output.permute(0, 2, 1))
        
        # logits = logits.permute(0, 2, 1)
        
        return log_softmax(logits, dim=1)
