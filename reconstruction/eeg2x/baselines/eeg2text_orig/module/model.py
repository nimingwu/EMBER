"""EEG-To-Text word-level input baseline.

The input is one word-level EEG feature vector per word. The encoder stacks
TransformerEncoderLayer blocks over the word features, projects them to BART's
model width, and BART consumes the projection together with tokenized target
labels:

    TransformerEncoderLayer stack             <- src_key_padding_mask = word-slot mask
    ReLU(Linear(word feature dim, BART d_model))
    BART(inputs_embeds=projection, labels=target tokens)

The projection enters BART as ``inputs_embeds``, a decoder prefix, and the loss is
computed position by position because label right-shifting is skipped when
``inputs_embeds`` is given. ``tests/test_eegtotext.py`` pins this wiring down.
"""
from __future__ import annotations

import json
from pathlib import Path

import lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from transformers.modeling_outputs import BaseModelOutput

from eeg2x.frameworks.eeg2video.core.model_base import BaseModel
from eeg2x import roots

N_BANDS = 8
N_CHANNELS = 105
N_FEATURES = N_CHANNELS * N_BANDS
MAX_WORDS = 56


def _hf_cache() -> str:
    import os
    return str(roots.hf_cache())


def _offline() -> bool:
    import os
    return os.environ.get("EEG2X_HF_OFFLINE", "1") == "1"


class WordLevelEncoder(nn.Module):
    """Transformer encoder over per-word EEG features with a ReLU projection."""

    def __init__(self, in_features: int = N_FEATURES, nhead: int = 8,
                 dim_feedforward: int = 2048, n_layers: int = 6,
                 decoder_embedding_size: int = 1024):
        super().__init__()
        layer = nn.TransformerEncoderLayer(d_model=in_features, nhead=nhead,
                                           dim_feedforward=dim_feedforward,
                                           batch_first=True)
        self.additional_encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.fc1 = nn.Linear(in_features, decoder_embedding_size)

    def forward(self, word_embeds: torch.Tensor, pad_mask: torch.Tensor | None = None):
        """Encode ``word_embeds`` (batch, words, features); ``pad_mask`` (batch, words)
        is True on padding slots."""
        h = self.additional_encoder(word_embeds, src_key_padding_mask=pad_mask)
        return F.relu(self.fc1(h))


class EEGToTextModule(L.LightningModule):
    """LightningModule training the word-level encoder with a BART decoder.

    Optimization uses SGD over all trainable parameters with a step learning-rate
    schedule; ``configure_optimizers`` builds both.
    """

    def __init__(self, text_model: str = "facebook/bart-large",
                 max_len: int = MAX_WORDS, lr: float = 5e-7, momentum: float = 0.9,
                 lr_step: int = 30, lr_gamma: float = 0.1, nhead: int = 8,
                 dim_feedforward: int = 2048, n_layers: int = 6):
        super().__init__()
        self.save_hyperparameters()
        self.max_len = int(max_len)
        self.lr, self.momentum = lr, momentum
        self.lr_step, self.lr_gamma = lr_step, lr_gamma
        self.tokenizer = AutoTokenizer.from_pretrained(
            text_model, cache_dir=_hf_cache(), local_files_only=_offline())
        self.text_model = AutoModelForSeq2SeqLM.from_pretrained(
            text_model, cache_dir=_hf_cache(), local_files_only=_offline())
        self.encoder = WordLevelEncoder(
            nhead=nhead, dim_feedforward=dim_feedforward, n_layers=n_layers,
            decoder_embedding_size=int(self.text_model.config.d_model))


    def encode(self, word_embeds: torch.Tensor, pad_mask: torch.Tensor | None = None):
        return self.encoder(word_embeds, pad_mask)

    def _labels(self, texts) -> torch.Tensor:
        enc = self.tokenizer(list(texts), padding="max_length", max_length=self.max_len,
                             truncation=True, return_tensors="pt")
        return enc.input_ids

    def _forward(self, batch):
        eeg, mask = batch["eeg"].float(), batch["mask"]

        pad_mask = None if mask is None else (mask == 0)
        embeds = self.encode(eeg, pad_mask)
        labels = self._labels(batch["target text"]).to(embeds.device)

        return self.text_model(inputs_embeds=embeds, attention_mask=mask.long(),
                               labels=labels)


    def training_step(self, batch, batch_idx):
        out = self._forward(batch)
        self.log("loss", out.loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        return out.loss

    def validation_step(self, batch, batch_idx):
        out = self._forward(batch)
        self.log("val_loss", out.loss, on_step=False, on_epoch=True, sync_dist=True)
        return out.loss

    @torch.no_grad()
    def decode(self, word_embeds: torch.Tensor, mask: torch.Tensor | None = None,
               **gen_kwargs) -> torch.Tensor:
        """Generate token ids with ``inputs_embeds`` as the decoder prefix."""
        pad_mask = None if mask is None else (mask == 0)
        embeds = self.encode(word_embeds, pad_mask)
        kwargs = dict(num_beams=2, min_length=0, max_length=self.max_len)
        kwargs.update(gen_kwargs)
        return self.text_model.generate(
            inputs_embeds=embeds,
            attention_mask=None if mask is None else mask.long()[:, :embeds.shape[1]],
            **kwargs)

    def configure_optimizers(self):
        opt = torch.optim.SGD((p for p in self.parameters() if p.requires_grad),
                              lr=self.lr, momentum=self.momentum)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=self.lr_step,
                                                gamma=self.lr_gamma)
        return {"optimizer": opt, "lr_scheduler": sched}


class EEGToText(BaseModel):
    """Registry adapter delegating training to ``run_eegtotext.py`` and inference to
    ``generate_sentence_predictions.py --variant eegtotext``."""

    def load(self):
        raise RuntimeError("Use run_eegtotext.py --mode train for EEG-To-Text.")

    def generate(self, inputs):
        raise RuntimeError("Use generate_sentence_predictions.py --variant eegtotext.")

    def train(self, config=None):
        raise RuntimeError("Use run_eegtotext.py --mode train.")
