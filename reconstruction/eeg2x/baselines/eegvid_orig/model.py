"""EEGVid baseline model: a triplet-loss EEG encoder and a temporally
conditioned GAN.

The encoder maps EEG to a unit-normalised embedding, which conditions the
generator per frame index; predictions are scored against the benchmark
keyframes.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from eeg2x.frameworks.eeg2video import noise as noise_control
from eeg2x.frameworks.eeg2video.core.model_base import BaseModel
from eeg2x.protocol import SEED
from eeg2x.seeding import seed_everything

log = logging.getLogger(__name__)


class EEGVidModel(BaseModel):
    """EEGVid, trained and evaluated under the benchmark protocol."""

    name = "eegvid"

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.cfg = dict(config or {})
        self.subject = str(self.cfg.get("subject_id", "sub-01"))


        self.h5_dir = Path(self.cfg.get("h5_dir", "./h5_seed_dv/eegvid_nice"))
        self.track_root = Path(self.cfg.get(
            "work_dir", f"./runs/eegvid/{self.subject}"))
        self.dataset_id = str(self.cfg.get("dataset_id", "seed_dv"))
        self._env_ready = False





    def _ensure_env(self) -> None:
        if self._env_ready:
            return
        track = self.track_root.resolve()
        os.environ.update({
            "EEG2VIDEO_SUBJECT": self.subject.split("-")[-1].lstrip("0") or "1",
            "EEG2VIDEO_RUN_ROOT": str(track),
            "EEG2VIDEO_CHECKPOINT_ROOT": str(track / "checkpoints"),
            "EEG2VIDEO_SHARED_RUN_ROOT": str(track / "shared"),
        })
        self._env_ready = True

    def _split(self, split: str) -> List[Path]:
        path = self.h5_dir / f"{self.dataset_id}_{self.subject}_{split}_epoched.h5"
        if not path.is_file():
            raise FileNotFoundError(f"missing benchmark HDF5 {path}")
        return [path]

    @property
    def data_root(self) -> Path:
        return self.track_root / "shared" / "data"

    @property
    def encoder_path(self) -> Path:
        return self.track_root / "checkpoints" / "eegvid_encoder.pt"

    @property
    def gan_dir(self) -> Path:
        return self.track_root / "shared" / "gan"





    def train(self, config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Frames -> triplet encoder -> psi -> temporally conditioned GAN."""

        self.cfg.update(config or {})
        self._ensure_env()
        seed_everything(SEED)
        force = bool(self.cfg.get("force", False))
        device = str(self.cfg.get("device", "cuda"))

        from .eegvid_core import dataset as eegvid_data
        from .eegvid_core import train_encoder, train_gan
        from .eegvid_core.train_gan import (
            _distributed_launch, _init_process_group)

        import torch

        h5 = {"train": self._split("train"), "test": self._split("test")}
        n_frames = int(self.cfg.get("n_frames", eegvid_data.N_FRAMES))
        resolution = int(self.cfg.get("resolution",
                                      eegvid_data.FRAME_RESOLUTION))
        self.data_root.mkdir(parents=True, exist_ok=True)








        world_size, rank = _distributed_launch()
        _init_process_group(world_size, rank)

        if rank == 0:

            frames = eegvid_data.prepare_frames(
                h5["train"], self.data_root / "train_frames.uint8.npy",
                resolution=resolution, n_frames=n_frames, force=force)


            encoder_ckpt = train_encoder.train_encoder(
                h5["train"], self.encoder_path, device=device, seed=SEED,
                epochs=int(self.cfg.get("encoder_epochs", train_encoder.PAPER_EPOCHS)),
                batch_size=int(self.cfg.get("encoder_batch_size", 256)),
                force=force)



            psi_path = self.data_root / "train_psi.npy"
            labels_path = self.data_root / "train_labels.npy"
            if force or not psi_path.is_file():
                encoder = train_encoder.load_encoder(encoder_ckpt, device=device)
                eeg, concepts = train_encoder.load_eeg_and_labels(h5["train"])
                psi_path.parent.mkdir(parents=True, exist_ok=True)
                np.save(psi_path, self._encode(encoder, eeg, device))
                np.save(labels_path, concepts)
                log.info("encoded %d training clips -> psi %s",
                         eeg.shape[0], np.load(psi_path).shape)
        else:
            frames = encoder_ckpt = psi_path = labels_path = None



        if world_size > 1:
            torch.distributed.barrier()


        gan = train_gan.train_gan(
            self.gan_dir,
            self.data_root / "train_frames.uint8.npy",
            self.data_root / "train_psi.npy",
            labels_path=self.data_root / "train_labels.npy",
            spec=self.cfg.get("gan_spec"),
            seed=SEED, force=force,
            snapshot_ticks=int(self.cfg.get("snapshot_ticks", 10)),
        )

        if world_size > 1:
            torch.distributed.barrier()

        summary = {


            "frames": (list(np.asarray(frames).shape)
                       if rank == 0 else None),
            "encoder": str(encoder_ckpt) if rank == 0 else None,
            "psi": str(psi_path) if rank == 0 else None,
            "gan": gan,
            "deviations": [
                "benchmark split (blocks 1-6 train / block 7 test), "
                "not the paper's 5/1/1",
                "8 frames generated per the paper, then the 6 nearest in "
                "time to the GT keyframes are scored",
                "128x128 generation upsampled to the benchmark's 288x512",
            ],
        }
        if rank == 0:
            (self.track_root / "train_summary.json").write_text(
                json.dumps(summary, indent=2, default=str), encoding="utf-8")
        return summary

    @staticmethod
    def _encode(encoder, eeg: np.ndarray, device: str,
                batch: int = 64) -> np.ndarray:
        """Run the frozen encoder over ``(N, C, T)`` in batches -> ``(N, D)``."""

        import torch

        out = []
        with torch.no_grad():
            for begin in range(0, eeg.shape[0], batch):
                chunk = torch.from_numpy(
                    eeg[begin:begin + batch]).to(device, dtype=torch.float32)
                out.append(encoder(chunk).cpu().numpy())
        return np.concatenate(out, axis=0)





    def load(self):
        from .eegvid_core.generate import find_snapshot

        self._ensure_env()
        missing = [p for p in (self.encoder_path,
                               self.data_root / "train_psi.npy")
                   if not p.is_file()]
        if missing:
            raise FileNotFoundError(
                "EEGVid is missing trained artefacts:\n  "
                + "\n  ".join(str(p) for p in missing) + "\nrun train() first")
        if not (self.gan_dir / "gan.complete.json").is_file():
            raise FileNotFoundError(
                f"no completed generator under {self.gan_dir}; run train() first")
        find_snapshot(self.gan_dir)
        self._loaded = True
        return self

    def generate(self, inputs: List[Any]) -> List[Dict[str, Any]]:
        if not getattr(self, "_loaded", False):
            self.load()

        from .eegvid_core import dataset as eegvid_data
        from .eegvid_core import generate as eegvid_generate
        from .eegvid_core import train_encoder

        device = str(self.cfg.get("device", "cuda"))
        n_frames = int(self.cfg.get("n_frames", eegvid_data.N_FRAMES))



        encoder = train_encoder.load_encoder(self.encoder_path, device=device)
        eeg, _concepts = train_encoder.load_eeg_and_labels(self._split("test"))



        eeg = noise_control.maybe_noise(eeg)
        psi = self._encode(encoder, eeg, device)
        log.info("encoded %d test clips", psi.shape[0])

        frames = eegvid_generate.generate_frames(
            self.gan_dir, psi, n_frames=n_frames,
            batch_size=int(self.cfg.get("generate_batch_size", 16)),
            device=device, seed=SEED,
            truncation_psi=float(self.cfg.get("truncation_psi", 1.0)))


        frames = eegvid_generate.prepare_for_scoring(frames)




        out_dir = self.track_root / "generate"
        if noise_control.enabled():
            out_dir = out_dir.parent / f"{out_dir.name}.noise"
        out_dir.mkdir(parents=True, exist_ok=True)
        frames_path = out_dir / "generated_frames.uint8.npy"
        np.save(frames_path, frames)
        (out_dir / "generation_meta.json").write_text(json.dumps({
            "model": self.name, "subject": self.subject,
            "generated_resolution": int(self.cfg.get("resolution",
                                                     eegvid_data.FRAME_RESOLUTION)),
            "scored_resolution": [int(frames.shape[2]), int(frames.shape[3])],
            "n_clips": int(frames.shape[0]), "n_frames": int(frames.shape[1]),
            "seed": SEED,
        }, indent=2), encoding="utf-8")
        log.info("wrote %s", frames_path)

        n_test = int(frames.shape[0])
        predictions: List[Dict[str, Any]] = []
        for sample in inputs:
            sample_id = str(getattr(sample, "sample_id", ""))
            if "_clip-" not in sample_id:
                raise ValueError(
                    f"unexpected sample id {sample_id!r}; expected the "
                    "benchmark's '<stem>_clip-<row>' form")
            row = int(sample_id.rsplit("_clip-", 1)[1])
            if not 0 <= row < n_test:
                raise IndexError(
                    f"sample {sample_id} maps to row {row}, outside the "
                    f"{n_test} generated clips")
            predictions.append({
                "sample_id": sample_id,
                "path": f"{frames_path}#{row}",
                "eegvid": {"manifest_row": row, "n_frames": int(frames.shape[1])},
            })
        return predictions

    def unload(self):
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
