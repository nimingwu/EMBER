"""Pin official Foundation downloads without extra weight inspection or loading."""

from contextlib import contextmanager
from unittest.mock import patch

SOURCES = {
    "labram": {
        "repo": "braindecode/labram-pretrained",
        "revision": "0563b6c626e7b40d9a36653b763715db94d945d7",
        "filename": "model.safetensors",
    },
    "reve": {
        "repo": "brain-bzh/reve-base",
        "revision": "fa9a2163a4b7c0a42c8e28b56077ef9c368944dc",
        "filename": "model.safetensors",
    },
    "luna": {
        "repo": "PulpBio/LUNA",
        "revision": "999c1af0fd6fbfb43ed47169c61fe9faa49cfe9f",
        "filename": "LUNA_large.safetensors",
    },
}


@contextmanager
def pinned_pretrained(model_config, name):
    """Pass revision/filename to the existing upstream loader, once per build."""
    source = SOURCES[name]
    cls = model_config._MODEL_CLASS
    original = cls.from_pretrained

    def load(_cls, repo, **kwargs):
        kwargs.update(revision=source["revision"], filename=source["filename"])
        return original(repo, **kwargs)

    with patch.object(cls, "from_pretrained", classmethod(load)):
        yield dict(source)
