"""EEG2Video baseline model: EEG encoder, latent and semantic predictors, and
the DANA-conditioned video diffusion sampler, wrapped as a benchmark model.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from eeg2x.frameworks.eeg2video.core.model_base import BaseModel
from eeg2x.protocol import SEED
from eeg2x.seeding import seed_everything

log = logging.getLogger(__name__)

_PACKAGE = Path(__file__).resolve().parent / "paper_core"


class EEG2VideoPaperModel(BaseModel):
    """EEG2Video model chain consuming the benchmark HDF5."""

    name = "eeg2video_paper"

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.cfg = dict(config or {})
        self.subject = str(self.cfg.get("subject_id", "sub-01"))
        self.dataset_id = str(
            self.cfg.get("dataset_id", os.environ.get("EEG2VIDEO_DATASET", "seed_dv")))
        self.h5_dir = Path(self.cfg.get("h5_dir", "./h5_seed_dv/eegnet"))



        self.track_root = Path(self.cfg.get(
            "work_dir", f"./runs/eeg2video_paper/{self.subject}"))
        self._env_ready = False





    def _ensure_env(self) -> None:
        """Export the chain's root environment variables, then import the package.

        The package reads ``EEG2VIDEO_*`` at import time, so the roots are set first
        and the import happens lazily.
        """

        if self._env_ready:
            return
        track = self.track_root.resolve()




        tune_root = Path(self.cfg.get(
            "tune_root",
            track.parent / "shared" / "tune_a_video")).resolve()
        os.environ.update({
            "EEG2VIDEO_SUBJECT": self.subject.split("-")[-1].lstrip("0") or "1",
            "EEG2VIDEO_DATASET": self.dataset_id,
            "EEG2VIDEO_RUN_ROOT": str(track),
            "EEG2VIDEO_CHECKPOINT_ROOT": str(track / "checkpoints"),
            "EEG2VIDEO_SHARED_RUN_ROOT": str(track / "shared"),
            "EEG2VIDEO_SHARED_TUNE_ROOT": str(tune_root),
            "EEG2VIDEO_SEMANTIC_TARGET_MODE": "per_video_caption",
            "EEG2VIDEO_REPRODUCTION_REVISION": "paper-literal-caption-v1",
        })
        self._env_ready = True

    def _verify_roots(self):
        """Import the package and confirm it agrees with the configured roots."""

        self._ensure_env()
        from .paper_core import config as paper_config
        from .paper_core import data as paper_data
        from .paper_core import inference as paper_inference
        from .paper_core import train_predictors, train_video_diffusion

        expected = self.track_root.resolve()
        if Path(paper_config.RUN_ROOT).resolve() != expected:
            raise RuntimeError(
                "EEG2VIDEO_RUN_ROOT was not in the environment when "
                f"eeg2video_paper.config was first imported: the chain resolved "
                f"{paper_config.RUN_ROOT} but this model is configured for "
                f"{expected}. Set the variables in a fresh process -- see "
                "scripts/run_eeg2video_track.py, which does exactly that."
            )
        return paper_config, paper_data, paper_inference, train_predictors, \
            train_video_diffusion





    def train(self, config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Prepare from the HDF5, then train the model chain."""

        self.cfg.update(config or {})
        paper_config, paper_data, _inference, trainers, diffusion = \
            self._verify_roots()
        seed_everything(SEED)

        from .paper_core.from_h5 import prepare_from_h5

        summary = prepare_from_h5(
            h5_dir=self.h5_dir,
            run_root=paper_config.RUN_ROOT,
            shared_root=paper_config.SHARED_RUN_ROOT,
            subject=self.subject,
            data_root=paper_config.DATA_ROOT,
        )
        log.info("prepared from the benchmark h5: %s", summary)



        paper_data.extract_embeddings(
            force=bool(self.cfg.get("force", False)))
        trainers.train_all(force=bool(self.cfg.get("force", False)))




        result: Dict[str, Any] = {"prepared": summary}
        if self.cfg.get("train_unet", False):
            diffusion.train_tune_a_video(
                force=bool(self.cfg.get("force", False)))
            result["unet"] = "trained"
        else:
            result["unet"] = (
                "reused" if diffusion.FINAL_UNET_PATH.exists()
                else "MISSING -- set train_unet=True or point "
                     "EEG2VIDEO_SHARED_TUNE_ROOT at an existing fine-tune"
            )
        return result





    def load(self):
        """Verify the checkpoints the chain needs are present."""

        paper_config, paper_data, paper_inference, _t, diffusion = \
            self._verify_roots()
        missing = [
            p for p in (
                Path(paper_config.CHECKPOINT_ROOT) / "seq2seq.pt",
                Path(paper_config.CHECKPOINT_ROOT) / "semantic_predictor.pt",
                Path(paper_config.CHECKPOINT_ROOT) / "dynamic_glmnet.pt",
                Path(diffusion.FINAL_UNET_PATH),
                Path(paper_data.VIDEO_LATENTS_PATH),
                Path(paper_data.TEXT_EMBEDDINGS_PATH),
            ) if not p.exists()
        ]
        if missing:
            raise FileNotFoundError(
                "the paper chain is missing trained artefacts:\n  "
                + "\n  ".join(str(p) for p in missing)
                + "\nrun train() first"
            )
        self._loaded = True
        return self

    def generate(self, inputs: List[Any]) -> List[Dict[str, Any]]:
        """Run the chain's inference and map it to benchmark predictions.

        The chain reconstructs the whole held-out block in one pass (DANA and
        the DDIM loop are batch-shaped over the block), so this runs ``infer``
        once and then hands each input its own row.  Row order is the HDF5's,
        which is the order the manifest was built in.
        """

        if not getattr(self, "_loaded", False):
            self.load()
        paper_config, _data, paper_inference, _t, _d = self._verify_roots()

        seed = int(self.cfg.get("inference_seed", paper_config.SETTINGS.inference_seed))
        paper_inference.infer(seed=seed, force=bool(self.cfg.get("force", False)))

        output_root = paper_inference.inference_output_root(seed)
        frames_path = output_root / "generated_frames.uint8.npy"
        if not frames_path.is_file():
            raise FileNotFoundError(
                f"inference produced no frames at {frames_path}")





        import h5py

        frames = np.load(frames_path, mmap_mode="r")
        n_test = int(frames.shape[0])



        pattern = f"*_{self.subject}_train_epoched.h5"
        train_files = sorted(self.h5_dir.glob(pattern))
        if len(train_files) != 1:
            raise FileNotFoundError(
                f"expected exactly one training HDF5 matching {pattern!r} under "
                f"{self.h5_dir}, found {len(train_files)}")
        with h5py.File(train_files[0], "r") as h5:
            n_train = int(h5.attrs["n_epochs"])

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
                "paper_chain": {
                    "inference_seed": seed,
                    "reproduction_revision":
                        paper_config.SETTINGS.reproduction_revision,
                    "semantic_target_mode":
                        paper_config.SETTINGS.semantic_target_mode,
                    "manifest_row": int(n_train + row),
                },
            })
        return predictions

    def unload(self):
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
