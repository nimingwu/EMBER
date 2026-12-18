# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch

from .baselines import DummyPredictor, DummyPredictorModel


def test_dummy_predictor_clf():
    y_train = torch.cat(
        [
            torch.zeros(10, dtype=torch.long),
            torch.ones(30, dtype=torch.long),
            torch.full((5,), 2, dtype=torch.long),
        ]
    )

    config = DummyPredictor()
    predictor = config.build(load_targets=lambda: y_train)

    assert isinstance(predictor, DummyPredictorModel)

    X_test = torch.randn(20, 10, 100)
    y_pred = predictor(X_test)

    assert y_pred.shape == (20, 3)
    assert torch.allclose(y_pred, torch.Tensor([0.0, 1.0, 0.0]))


def test_dummy_predictor_reg():
    y_train = torch.tensor(
        [
            [1.0, 2.0, 3.0],
            [2.0, 4.0, 6.0],
            [3.0, 6.0, 9.0],
            [4.0, 8.0, 12.0],
        ],
        dtype=torch.float,
    )

    config = DummyPredictor()
    predictor = config.build(load_targets=lambda: y_train)

    assert isinstance(predictor, DummyPredictorModel)

    X_test = torch.randn(10, 10, 100)
    y_pred = predictor(X_test)

    expected = y_train.mean(dim=0)
    assert y_pred.shape == (10, 3)
    assert torch.allclose(y_pred, expected)


def test_dummy_predictor_most_frequent_multilabel():


    y_train = torch.tensor(
        [
            [1, 0, 1, 0],
            [1, 1, 0, 0],
            [0, 1, 1, 0],
            [1, 0, 1, 1],
            [1, 0, 0, 0],
        ],
        dtype=torch.long,
    )


    config = DummyPredictor(mode="most_frequent_multilabel")
    predictor = config.build(load_targets=lambda: y_train)

    assert isinstance(predictor, DummyPredictorModel)

    X_test = torch.randn(10, 10, 100)
    y_pred = predictor(X_test)

    expected = y_train.mode(dim=0)[0].float()
    assert y_pred.shape == (10, 4)
    assert torch.allclose(y_pred, expected)
    assert torch.allclose(y_pred, torch.tensor([1.0, 0.0, 1.0, 0.0]))


def test_dummy_predictor_stratified_multilabel():

    y_train = torch.tensor(
        [
            [1, 0, 1, 0],
            [1, 1, 0, 0],
            [0, 1, 1, 0],
            [1, 0, 1, 1],
            [1, 0, 0, 0],
        ],
        dtype=torch.long,
    )
    expected_probs = torch.tensor([0.8, 0.4, 0.6, 0.2])

    config = DummyPredictor(mode="stratified_multilabel", random_state=0)
    predictor = config.build(load_targets=lambda: y_train)

    assert isinstance(predictor, DummyPredictorModel)
    assert torch.allclose(predictor.probs, expected_probs)



    n_samples = 50_000
    X_test = torch.randn(n_samples, 10, 100)
    y_pred = predictor(X_test)
    assert y_pred.shape == (n_samples, 4)
    assert set(torch.unique(y_pred).tolist()) <= {0.0, 1.0}
    assert torch.allclose(y_pred.mean(dim=0), expected_probs, atol=1e-2)


    first = predictor(X_test[:100])
    second = predictor(X_test[:100])
    assert not torch.equal(first, second)


def test_dummy_predictor_stratified_random_state():
    y_train = torch.tensor(
        [
            [1, 0, 1, 0],
            [1, 1, 0, 0],
            [0, 1, 1, 0],
            [1, 0, 1, 1],
            [1, 0, 0, 0],
        ],
        dtype=torch.long,
    )
    X_test = torch.randn(128, 10, 100)

    pred_a = DummyPredictor(mode="stratified_multilabel", random_state=0).build(
        load_targets=lambda: y_train
    )
    pred_b = DummyPredictor(mode="stratified_multilabel", random_state=0).build(
        load_targets=lambda: y_train
    )
    pred_c = DummyPredictor(mode="stratified_multilabel", random_state=1).build(
        load_targets=lambda: y_train
    )

    out_a = pred_a(X_test)
    out_b = pred_b(X_test)
    out_c = pred_c(X_test)

    assert torch.equal(out_a, out_b)
    assert not torch.equal(out_a, out_c)


@pytest.mark.parametrize(
    "y_train, expected_mode",
    [
        pytest.param(
            torch.tensor([0, 1, 1, 2, 1], dtype=torch.long),
            "most_frequent",
            id="1d_long_single_label",
        ),
        pytest.param(
            torch.tensor(
                [[1, 0, 0], [0, 1, 0], [0, 1, 0], [0, 0, 1]],
                dtype=torch.long,
            ),
            "most_frequent",
            id="2d_long_one_hot",
        ),
        pytest.param(
            torch.tensor(
                [[1, 0, 1], [1, 1, 0], [0, 0, 0], [1, 0, 1]],
                dtype=torch.long,
            ),
            "stratified_multilabel",
            id="2d_long_multilabel",
        ),
        pytest.param(
            torch.tensor(
                [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
                dtype=torch.float,
            ),
            "mean",
            id="2d_float_regression",
        ),
    ],
)
def test_dummy_predictor_auto_mode(y_train, expected_mode):
    """Verify that mode='auto' resolves identically to the expected explicit mode."""

    auto_predictor = DummyPredictor(mode="auto", random_state=0).build(
        load_targets=lambda: y_train
    )
    explicit_predictor = DummyPredictor(mode=expected_mode, random_state=0).build(
        load_targets=lambda: y_train
    )

    X_test = torch.randn(5, 2, 10)
    assert torch.allclose(auto_predictor(X_test), explicit_predictor(X_test))


def test_dummy_predictor_auto_mode_unsupported_dtype():
    y_train = torch.tensor([True, False, True])
    with pytest.raises(ValueError, match="Unsupported dtype"):
        DummyPredictor(mode="auto").build(load_targets=lambda: y_train)
