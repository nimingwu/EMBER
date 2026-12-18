# EEG-Video-Action

Align single-trial natural-video-watching EEG with synchronized video windows to
retrieve V-JEPA 2 features. Use the authors' bad-channel interpolation, average
reference, 0.5 Hz high-pass, 50 Hz notch, and EOG regression, and resample to
30 Hz.

## Data Preparation

The default `data/EEG-Video-Action/` contains `XX_eeg.set/.fdt` and the subject
`README.txt` under `SingleShot/SingleShot/SUB_*/`, plus `video/video/*.mp4`. The
configuration covers the released 19 subjects and 13 video segments. Bad-channel
information from the subject notes is used in preprocessing.

Set the data location in [config.yaml](config.yaml). Paths are relative to the
directory containing the configuration file;
see [ENVIRONMENT.md](../../ENVIRONMENT.md) for installing the shared environment.
The commands below are run from the root of the code package.

## Running

```bash
python main.py EEG-Video-Action prepare
python main.py EEG-Video-Action targets --device cuda
python main.py EEG-Video-Action run eegnet --seed 33 --device cuda
```

After removing 1 second from both ends of each video, the videos are cut into
common 60-second windows, and EEG and video use the same time range. Synchronized
windows are the retrieval targets, and training, validation, and test are split by
window. The default batch size is 8, and 2 for LaBraM and REVE; the model
selection metric is validation Top-1.

## Code and Outputs

Window definitions, EEG processing, and video features are in
`src/eeg_video_action/planning.py`, `preparation.py`, and `targets.py`,
respectively. `_author_utils.py` keeps the author preprocessing functions that are
actually called.
Preprocessing caches are written to `cache/EEG-Video-Action/`, and training
outputs to `outputs/EEG-Video-Action/`.
The `cache_root` and `output_root` in the configuration can be changed to other
disks.
