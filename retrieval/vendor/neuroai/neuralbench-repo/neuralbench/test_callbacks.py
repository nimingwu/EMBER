# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from types import SimpleNamespace

import matplotlib
import numpy as np
import pandas as pd
import pytest
import torch
from exca.cachedict import CacheDict

from .callbacks import (
    PlotRegressionScatter,
    RecordingLevelEval,
    WindowPredictionCollector,
)

matplotlib.use("Agg")


class MockSegment:
    """Mock segment with events containing timeline information."""

    def __init__(self, timeline: str, group: str | None = None):
        self.timeline = timeline
        self.events = pd.DataFrame({"timeline": [timeline]})
        if group is not None:
            self.trigger = SimpleNamespace(text=group)


class MockBatch:
    """Mock batch containing segments."""

    def __init__(
        self, segments: list[MockSegment], data: dict[str, torch.Tensor] | None = None
    ):
        self.segments = segments
        self.data = data if data is not None else {}


@pytest.fixture
def mock_trainer(mocker):
    """Create a mock trainer."""
    return mocker.Mock()


@pytest.fixture
def mock_pl_module(mocker):
    """Create a mock PyTorch Lightning module with test_full_metrics."""
    pl_module = mocker.Mock()

    mock_metric = mocker.Mock()
    mock_metric.to = mocker.Mock(return_value=mock_metric)
    mock_metric.update = mocker.Mock()
    pl_module.test_full_metrics = {"test/acc": mock_metric}
    pl_module.log = mocker.Mock()
    return pl_module


@pytest.fixture
def mock_pl_module_3class(mocker):
    """Create a mock PyTorch Lightning module with 3-class metrics."""
    pl_module = mocker.Mock()

    mock_metric = mocker.Mock()
    mock_metric.to = mocker.Mock(return_value=mock_metric)
    mock_metric.update = mocker.Mock()
    pl_module.test_full_metrics = {"test/acc": mock_metric}
    pl_module.log = mocker.Mock()
    return pl_module


def test_binary_single_window_per_recording(mock_trainer, mock_pl_module):
    """Test binary classification with one window per recording."""
    callback = RecordingLevelEval()
    callback.on_test_epoch_start(mock_trainer, mock_pl_module)





    batch = MockBatch(
        [
            MockSegment("rec1"),
            MockSegment("rec2"),
            MockSegment("rec3"),
        ]
    )
    outputs = (
        torch.tensor([[0.2, 0.8], [0.9, 0.1], [0.3, 0.7]]),
        torch.tensor([0, 1, 1]),
    )

    callback.on_test_batch_end(mock_trainer, mock_pl_module, outputs, batch, batch_idx=0)


    assert len(callback.test_outputs) == 3
    assert callback.test_outputs["rec1"]["y_true"] == 0
    assert callback.test_outputs["rec2"]["y_true"] == 1
    assert callback.test_outputs["rec3"]["y_true"] == 1

    assert callback.test_outputs["rec1"]["class_counts"] == [0, 1]
    assert callback.test_outputs["rec2"]["class_counts"] == [1, 0]
    assert callback.test_outputs["rec3"]["class_counts"] == [0, 1]


    callback.on_test_epoch_end(mock_trainer, mock_pl_module)


    mock_pl_module.test_full_metrics["test/acc"].update.assert_called_once()

    call_args = mock_pl_module.test_full_metrics["test/acc"].update.call_args[0]
    y_pred_probs = call_args[0]
    y_true = call_args[1]


    assert y_pred_probs.shape == (3, 2)
    assert y_true.shape == (3,)


    assert torch.equal(y_true.long(), torch.tensor([0, 1, 1]))


def _read_predictions(folder):
    """Read back a WindowPredictionCollector folder (metadata + arrays)."""
    cache: CacheDict = CacheDict(folder=folder)
    keys = set(cache.keys())

    def concat(prefix):
        chunks = sorted(k for k in keys if k.startswith(prefix))
        return np.concatenate([np.asarray(cache[k]) for k in chunks], axis=0)

    return {
        "metadata": cache[WindowPredictionCollector._METADATA_KEY],
        "y_pred": concat(WindowPredictionCollector._Y_PRED_PREFIX),
        "y_true": concat(WindowPredictionCollector._Y_TRUE_PREFIX),
    }


@pytest.mark.parametrize("with_subject", [True, False])
def test_prediction_collector_streams_windows(tmp_path, with_subject):
    """WindowPredictionCollector streams raw per-window y_pred/y_true across
    batches to disk with aligned metadata (timeline, batch_idx, dataloader_idx,
    and a retrieval group label), and drops subject_id when it is absent."""
    trainer = SimpleNamespace(is_global_zero=True)
    module = SimpleNamespace()
    folder = tmp_path / "test_predictions"
    callback = WindowPredictionCollector(folder=folder)
    callback.on_test_epoch_start(trainer, module)



    data0 = {"subject_id": torch.tensor([0, 0])} if with_subject else {}
    data1 = {"subject_id": torch.tensor([1])} if with_subject else {}
    batch0 = MockBatch(
        [MockSegment("rec0", group="cat"), MockSegment("rec0", group="dog")],
        data=data0,
    )
    batch1 = MockBatch([MockSegment("rec1", group="cat")], data=data1)

    callback.on_test_batch_end(
        trainer, module, (torch.zeros(2, 4), torch.ones(2, 4)), batch0, batch_idx=0
    )
    callback.on_test_batch_end(
        trainer, module, (torch.zeros(1, 4), torch.ones(1, 4)), batch1, batch_idx=1
    )
    callback.on_test_epoch_end(trainer, module)

    preds = _read_predictions(folder)
    assert preds["y_pred"].shape == (3, 4)
    assert preds["y_true"].shape == (3, 4)
    meta = preds["metadata"]
    assert list(meta["timeline"]) == ["rec0", "rec0", "rec1"]
    assert list(meta["batch_idx"]) == [0, 0, 1]
    assert list(meta["dataloader_idx"]) == [0, 0, 0]
    assert list(meta["group"]) == ["cat", "dog", "cat"]
    if with_subject:
        assert list(meta["subject_id"]) == [0, 0, 1]
    else:
        assert "subject_id" not in meta.columns


def test_prediction_collector_skips_non_zero_rank(tmp_path):
    """Only global rank zero persists predictions."""
    trainer = SimpleNamespace(is_global_zero=False)
    module = SimpleNamespace()
    folder = tmp_path / "test_predictions"
    callback = WindowPredictionCollector(folder=folder)
    callback.on_test_epoch_start(trainer, module)
    callback.on_test_batch_end(
        trainer,
        module,
        (torch.zeros(1, 2), torch.ones(1, 2)),
        MockBatch([MockSegment("rec0")]),
        batch_idx=0,
    )
    callback.on_test_epoch_end(trainer, module)
    assert not folder.exists()


def test_binary_multiple_windows_per_recording(mock_trainer, mock_pl_module):
    """Test binary classification with multiple windows per recording - key test for averaging."""
    callback = RecordingLevelEval()
    callback.on_test_epoch_start(mock_trainer, mock_pl_module)



    batch = MockBatch(
        [
            MockSegment("recA"),
            MockSegment("recA"),
            MockSegment("recA"),
            MockSegment("recB"),
            MockSegment("recB"),
        ]
    )
    outputs = (
        torch.tensor(
            [
                [0.2, 0.8],
                [0.3, 0.7],
                [0.9, 0.1],
                [0.8, 0.2],
                [0.4, 0.6],
            ]
        ),
        torch.tensor([1, 1, 1, 0, 0]),
    )

    callback.on_test_batch_end(mock_trainer, mock_pl_module, outputs, batch, batch_idx=0)


    assert len(callback.test_outputs) == 2

    assert callback.test_outputs["recA"]["class_counts"] == [1, 2]

    assert callback.test_outputs["recB"]["class_counts"] == [1, 1]


    callback.on_test_epoch_end(mock_trainer, mock_pl_module)


    call_args = mock_pl_module.test_full_metrics["test/acc"].update.call_args[0]
    y_pred_probs = call_args[0]


    assert y_pred_probs.shape == (2, 2)




    assert torch.allclose(
        y_pred_probs[0], torch.tensor([1 / 3, 2 / 3], dtype=torch.float64)
    )
    assert torch.allclose(y_pred_probs[1], torch.tensor([0.5, 0.5], dtype=torch.float64))


def test_binary_batch_processing_order(mock_trainer, mock_pl_module):
    """Test that batch order doesn't matter - windows from same recording are aggregated."""
    callback = RecordingLevelEval()
    callback.on_test_epoch_start(mock_trainer, mock_pl_module)


    batch1 = MockBatch([MockSegment("rec1"), MockSegment("rec2")])
    outputs1 = (
        torch.tensor([[0.1, 0.9], [0.8, 0.2]]),
        torch.tensor([1, 0]),
    )
    callback.on_test_batch_end(
        mock_trainer, mock_pl_module, outputs1, batch1, batch_idx=0
    )


    batch2 = MockBatch([MockSegment("rec1"), MockSegment("rec2")])
    outputs2 = (
        torch.tensor([[0.2, 0.8], [0.9, 0.1]]),
        torch.tensor([1, 0]),
    )
    callback.on_test_batch_end(
        mock_trainer, mock_pl_module, outputs2, batch2, batch_idx=1
    )


    assert len(callback.test_outputs) == 2

    assert callback.test_outputs["rec1"]["class_counts"] == [0, 2]

    assert callback.test_outputs["rec2"]["class_counts"] == [2, 0]


def test_multiclass_three_class_single_window(mock_trainer, mock_pl_module_3class):
    """Test 3-class classification with single window per recording."""
    callback = RecordingLevelEval()
    callback.on_test_epoch_start(mock_trainer, mock_pl_module_3class)





    batch = MockBatch(
        [
            MockSegment("rec1"),
            MockSegment("rec2"),
            MockSegment("rec3"),
        ]
    )
    outputs = (
        torch.tensor(
            [
                [0.1, 0.2, 0.7],
                [0.2, 0.6, 0.2],
                [0.8, 0.1, 0.1],
            ]
        ),
        torch.tensor([0, 1, 2]),
    )

    callback.on_test_batch_end(
        mock_trainer, mock_pl_module_3class, outputs, batch, batch_idx=0
    )


    callback.on_test_epoch_end(mock_trainer, mock_pl_module_3class)


    call_args = mock_pl_module_3class.test_full_metrics["test/acc"].update.call_args[0]
    y_pred_probs = call_args[0]

    assert y_pred_probs.shape == (3, 3), "Should produce 3 columns for 3-class problem"





    assert torch.allclose(
        y_pred_probs[0], torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
    )
    assert torch.allclose(
        y_pred_probs[1], torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)
    )
    assert torch.allclose(
        y_pred_probs[2], torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    )


def test_multiclass_three_class_multiple_windows(mock_trainer, mock_pl_module_3class):
    """Test 3-class classification with multiple windows per recording."""
    callback = RecordingLevelEval()
    callback.on_test_epoch_start(mock_trainer, mock_pl_module_3class)



    batch = MockBatch(
        [
            MockSegment("recA"),
            MockSegment("recA"),
            MockSegment("recA"),
            MockSegment("recA"),
        ]
    )
    outputs = (
        torch.tensor(
            [
                [0.8, 0.1, 0.1],
                [0.1, 0.7, 0.2],
                [0.2, 0.6, 0.2],
                [0.1, 0.1, 0.8],
            ]
        ),
        torch.tensor([1, 1, 1, 1]),
    )

    callback.on_test_batch_end(
        mock_trainer, mock_pl_module_3class, outputs, batch, batch_idx=0
    )


    callback.on_test_epoch_end(mock_trainer, mock_pl_module_3class)


    call_args = mock_pl_module_3class.test_full_metrics["test/acc"].update.call_args[0]
    y_pred_probs = call_args[0]

    assert y_pred_probs.shape == (1, 3), "Should produce 3 columns for 3-class problem"



    expected = torch.tensor([0.25, 0.5, 0.25], dtype=torch.float64)
    assert torch.allclose(y_pred_probs[0], expected)


def test_edge_case_empty_epoch(mock_trainer, mock_pl_module):
    """Test when no batches are processed."""
    callback = RecordingLevelEval()
    callback.on_test_epoch_start(mock_trainer, mock_pl_module)


    with pytest.raises(KeyError, match="class_counts"):
        callback.on_test_epoch_end(mock_trainer, mock_pl_module)


def test_edge_case_all_same_prediction(mock_trainer, mock_pl_module):
    """Test when all windows predict the same class."""
    callback = RecordingLevelEval()
    callback.on_test_epoch_start(mock_trainer, mock_pl_module)


    batch = MockBatch([MockSegment("rec1")] * 5)
    outputs = (
        torch.tensor([[0.1, 0.9]] * 5),
        torch.tensor([0] * 5),
    )

    callback.on_test_batch_end(mock_trainer, mock_pl_module, outputs, batch, batch_idx=0)
    callback.on_test_epoch_end(mock_trainer, mock_pl_module)


    mock_pl_module.test_full_metrics["test/acc"].update.assert_called_once()







class TestPlotRegressionScatterAccumulation:
    """Verify that predictions are accumulated correctly across batches."""

    def test_accumulates_across_batches(self, mock_trainer):
        callback = PlotRegressionScatter()
        callback.on_test_epoch_start(mock_trainer, None)

        outputs_1 = (torch.tensor([1.0, 2.0]), torch.tensor([1.1, 2.1]))
        outputs_2 = (torch.tensor([3.0]), torch.tensor([3.1]))
        callback.on_test_batch_end(mock_trainer, None, outputs_1, None, batch_idx=0)
        callback.on_test_batch_end(mock_trainer, None, outputs_2, None, batch_idx=1)

        assert len(callback.y_preds) == 2
        assert len(callback.y_trues) == 2
        all_preds = torch.cat(callback.y_preds)
        all_trues = torch.cat(callback.y_trues)
        assert torch.equal(all_preds, torch.tensor([1.0, 2.0, 3.0]))
        assert torch.equal(all_trues, torch.tensor([1.1, 2.1, 3.1]))

    def test_epoch_start_resets(self, mock_trainer):
        callback = PlotRegressionScatter()
        callback.y_preds = [torch.tensor([99.0])]
        callback.y_trues = [torch.tensor([99.0])]

        callback.on_test_epoch_start(mock_trainer, None)
        assert callback.y_preds == []
        assert callback.y_trues == []


class TestPlotRegressionScatterFigure:
    """Verify figure creation with known data."""

    def test_creates_figure_with_fit(self):
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = np.array([1.1, 2.0, 2.9, 4.1, 5.0])
        fig = PlotRegressionScatter._create_figure(y_true, y_pred)

        ax = fig.axes[0]
        assert ax.get_xlabel() == "Ground Truth"
        assert ax.get_ylabel() == "Prediction"

        texts = ax.get_children()
        text_objs = [t for t in texts if isinstance(t, matplotlib.text.Text)]
        annotation_text = "".join(t.get_text() for t in text_objs)
        assert "slope" in annotation_text
        assert "intercept" in annotation_text
        assert "R²" in annotation_text

        import matplotlib.pyplot as plt

        plt.close(fig)

    def test_perfect_prediction(self):
        y = np.linspace(0, 10, 50)
        fig = PlotRegressionScatter._create_figure(y, y)

        texts = [
            t for t in fig.axes[0].get_children() if isinstance(t, matplotlib.text.Text)
        ]
        annotation = "".join(t.get_text() for t in texts)
        assert "slope = 1.000" in annotation
        assert "R² = 1.000" in annotation

        import matplotlib.pyplot as plt

        plt.close(fig)


class TestPlotRegressionScatterInverseTransform:
    """Verify inverse-transform logic."""

    def test_inverse_transform(self):
        class FakeScaler:
            _mean = torch.tensor([10.0])
            _scale = torch.tensor([2.0])

        scaled = torch.tensor([0.0, 1.0, -1.0])
        result = PlotRegressionScatter._inverse_transform(scaled, FakeScaler())
        expected = torch.tensor([10.0, 12.0, 8.0])
        assert torch.allclose(result, expected)

    def test_no_inverse_when_scaler_absent(self, mocker):
        """Epoch end with no target_scaler should plot raw values."""
        callback = PlotRegressionScatter()
        callback.y_preds = [torch.tensor([1.0, 2.0])]
        callback.y_trues = [torch.tensor([1.0, 2.0])]

        pl_module = mocker.Mock(spec=[])
        trainer = mocker.Mock()
        trainer.is_global_zero = True
        trainer.logger = mocker.Mock(spec=["__class__"])

        trainer.logger.__class__ = type("NotWandB", (), {})

        callback.on_test_epoch_end(trainer, pl_module)
