"""Training module of the RAG baseline: EEG encoder plus cosine-alignment loss.

The loss is one minus the cosine similarity, averaged over the batch. Targets are
precomputed and L2-normalized by ``targets.py``; both sides are re-normalized here
before the inner product.

Training also logs the in-batch top-1 retrieval accuracy (``batch_top1``), which
reports how discriminative the learned embeddings are.
"""
from __future__ import annotations

import lightning as L
import torch
import torch.nn.functional as F

from eeg2x.frameworks.eeg2video.core.model_base import BaseModel
from .encoder import EEGChannelNetEncoder


class RAGTextModule(L.LightningModule):
    def __init__(self, n_channels: int, n_times: int, out_dim: int = 768,
                 width: int = 64, n_res_blocks: int = 3, dropout: float = 0.3,
                 lr: float = 1e-3, weight_decay: float = 1e-4, max_epochs: int = 200):
        super().__init__()
        self.save_hyperparameters()
        self.encoder = EEGChannelNetEncoder(
            n_channels=n_channels, n_times=n_times, out_dim=out_dim,
            width=width, n_res_blocks=n_res_blocks, dropout=dropout)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self._max_epochs = int(max_epochs)


    def forward(self, eeg: torch.Tensor) -> torch.Tensor:
        """eeg: (B, C, T) -> (B, out_dim) L2-normalized embedding."""
        return self.encoder(eeg)

    @torch.no_grad()
    def decode(self, eeg: torch.Tensor) -> torch.Tensor:
        """Embedding for inference; synonym of ``forward``."""
        return self.encoder(eeg)

    def _loss(self, eeg: torch.Tensor, target: torch.Tensor):
        z = self(eeg)
        t = F.normalize(target.float(), dim=-1)
        cos = (z * t).sum(dim=-1)
        loss = (1.0 - cos).mean()
        with torch.no_grad():

            pred = (z @ t.T).argmax(dim=-1)
            acc = (pred == torch.arange(z.shape[0], device=z.device)).float().mean()
        return loss, cos.mean(), acc


    def training_step(self, batch, batch_idx):
        loss, cos, acc = self._loss(batch["eeg"].float(), batch["target_embed"])
        self.log("loss", loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("train/cos", cos, on_step=False, on_epoch=True, sync_dist=True)
        self.log("train/batch_top1", acc, on_step=False, on_epoch=True, sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx):
        loss, cos, acc = self._loss(batch["eeg"].float(), batch["target_embed"])
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("val/cos", cos, on_step=False, on_epoch=True, sync_dist=True)
        self.log("val/batch_top1", acc, on_step=False, on_epoch=True, sync_dist=True)
        return loss

    def configure_optimizers(self):
        opt = torch.optim.AdamW((p for p in self.parameters() if p.requires_grad),
                                lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, self._max_epochs))
        return {"optimizer": opt, "lr_scheduler": sched}


class RAGText(BaseModel):
    """Registry adapter delegating training to ``run_rag_text.py`` and inference to
    ``generate_sentence_predictions.py --variant rag``."""

    def load(self):
        raise RuntimeError("Use run_rag_text.py --mode train for the RAG baseline.")

    def generate(self, inputs):
        raise RuntimeError("Use generate_sentence_predictions.py --variant rag.")

    def train(self, config=None):
        raise RuntimeError("Use run_rag_text.py --mode train.")


__all__ = ["RAGTextModule", "RAGText"]
