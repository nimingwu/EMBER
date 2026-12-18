from pathlib import Path

from eegbench.training import resolve_model


def test_glim_and_official_wrapper_settings_are_independent():
    import neuralbench
    root = Path(neuralbench.__file__).resolve().parents[2]
    official = resolve_model(root.parent, "luna", official_input=True)
    glim = resolve_model(root.parent, "luna", input_policy="glim")
    assert official["downstream_model_wrapper"]["on_the_fly_preprocessor"]["scale_dim"] == -1
    assert "on_the_fly_preprocessor" not in glim["downstream_model_wrapper"]
    again = resolve_model(root.parent, "luna", official_input=True)
    assert again == official
