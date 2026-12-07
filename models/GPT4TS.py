"""
GPT4TS: One Fits All — Power General Time Series Analysis by Pretrained LM
NeurIPS 2023 Spotlight

Adapted from: https://github.com/DAMO-DI-ML/NeurIPS2023-One-Fits-All

Uses a pretrained GPT-2 backbone with patch-based input embedding for time series forecasting.
Supports standard long_term_forecast training pipeline with history perturbation.
"""
import os
import torch
import torch.nn as nn
from transformers.models.gpt2.modeling_gpt2 import GPT2Model
from transformers.models.gpt2.configuration_gpt2 import GPT2Config
from einops import rearrange

# Use HuggingFace mirror for users in regions where huggingface.co is unreachable
if 'HF_ENDPOINT' not in os.environ:
    os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'


class Model(nn.Module):
    """GPT4TS model compatible with Time-Series-Library run.py interface."""

    def __init__(self, configs):
        super().__init__()
        self.task_name = getattr(configs, 'task_name', 'long_term_forecast')
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len

        # Patch configuration
        self.patch_size = getattr(configs, 'patch_len', 16)
        self.stride = self.patch_size
        self.patch_num = (self.seq_len - self.patch_size) // self.stride + 1
        self.padding_patch_layer = nn.ReplicationPad1d((0, self.stride))
        self.patch_num += 1

        d_model = getattr(configs, 'd_model', 128)
        gpt_layers = getattr(configs, 'e_layers', 3)

        # GPT-2 backbone
        self.pretrain = getattr(configs, 'pretrain', 1)
        self.freeze = getattr(configs, 'freeze', 0)
        if self.pretrain:
            # Load GPT-2 from local pretrained weights to avoid network dependency
            local_gpt2_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                'pretrained_models', 'gpt2'
            )
            if os.path.isdir(local_gpt2_path):
                self.gpt2 = GPT2Model.from_pretrained(
                    local_gpt2_path, local_files_only=True,
                    output_attentions=True, output_hidden_states=True
                )
            else:
                self.gpt2 = GPT2Model.from_pretrained(
                    'gpt2', output_attentions=True, output_hidden_states=True
                )
            self.gpt2.h = self.gpt2.h[:gpt_layers]
            gpt_hidden = self.gpt2.config.n_embd  # 768
            if self.freeze:
                for name, param in self.gpt2.named_parameters():
                    if 'ln' in name or 'wpe' in name:
                        param.requires_grad = True
                    else:
                        param.requires_grad = False
        else:
            gpt_config = GPT2Config(n_embd=d_model, n_layer=gpt_layers, n_head=8)
            self.gpt2 = GPT2Model(gpt_config)
            gpt_hidden = d_model

        # Input/Output projections
        self.in_layer = nn.Linear(self.patch_size, d_model)
        # Project from d_model to GPT-2 hidden size and back
        if self.pretrain:
            self.gpt_proj_in = nn.Linear(d_model, gpt_hidden)
            self.gpt_proj_out = nn.Linear(gpt_hidden * self.patch_num, self.pred_len)
        else:
            self.gpt_proj_in = None
            self.gpt_proj_out = nn.Linear(gpt_hidden * self.patch_num, self.pred_len)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        B, L, M = x_enc.shape
        means = x_enc.mean(1, keepdim=True).detach()
        x = x_enc - means
        stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
        x = x / stdev

        x = rearrange(x, 'b l m -> b m l')
        x = self.padding_patch_layer(x)
        x = x.unfold(dimension=-1, size=self.patch_size, step=self.stride)
        x = rearrange(x, 'b m n p -> (b m) n p')

        outputs = self.in_layer(x)
        if self.gpt_proj_in is not None:
            outputs = self.gpt_proj_in(outputs)
        outputs = self.gpt2(inputs_embeds=outputs).last_hidden_state
        outputs = self.gpt_proj_out(outputs.reshape(B * M, -1))
        outputs = rearrange(outputs, '(b m) l -> b l m', b=B)

        outputs = outputs * stdev
        outputs = outputs + means
        return outputs

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
        return dec_out
