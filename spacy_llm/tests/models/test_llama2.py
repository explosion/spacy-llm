import copy
from unittest.mock import Mock

import pytest
import spacy
from confection import Config  # type: ignore[import]
from thinc.compat import has_torch_cuda_gpu

from ...compat import torch
from ...models.hf import llama2

_PIPE_CFG = {
    "model": {
        "@llm_models": "spacy.Llama2.v1",
        "name": "Llama-2-7b-hf",
    },
    "task": {"@llm_tasks": "spacy.NoOp.v1"},
    "save_io": True,
}

_NLP_CONFIG = """

[nlp]
lang = "en"
pipeline = ["llm"]
batch_size = 128

[components]

[components.llm]
factory = "llm"

[components.llm.task]
@llm_tasks = "spacy.NoOp.v1"

[components.llm.model]
@llm_models = "spacy.Llama2.v1"
name = "Llama-2-7b-hf"
"""


@pytest.mark.skip(reason="CI runner needs more GPU memory")
@pytest.mark.gpu
@pytest.mark.skipif(not has_torch_cuda_gpu, reason="needs GPU & CUDA")
def test_init():
    """Test initialization and simple run."""
    nlp = spacy.blank("en")
    cfg = copy.deepcopy(_PIPE_CFG)
    nlp.add_pipe("llm", config=cfg)
    doc = nlp("This is a test.")
    torch.cuda.empty_cache()
    assert not doc.user_data["llm_io"]["llm"]["response"].startswith(
        doc.user_data["llm_io"]["llm"]["prompt"]
    )


@pytest.mark.skip(reason="CI runner needs more GPU memory")
@pytest.mark.gpu
@pytest.mark.skipif(not has_torch_cuda_gpu, reason="needs GPU & CUDA")
def test_init_from_config():
    orig_config = Config().from_str(_NLP_CONFIG)
    nlp = spacy.util.load_model_from_config(orig_config, auto_fill=True)
    assert nlp.pipe_names == ["llm"]
    torch.cuda.empty_cache()


@pytest.mark.skip(reason="CI runner needs more GPU memory")
@pytest.mark.gpu
@pytest.mark.skipif(not has_torch_cuda_gpu, reason="needs GPU & CUDA")
def test_invalid_model():
    orig_config = Config().from_str(_NLP_CONFIG)
    config = copy.deepcopy(orig_config)
    config["components"]["llm"]["model"]["name"] = "x"
    with pytest.raises(ValueError, match="unexpected value; permitted"):
        spacy.util.load_model_from_config(config, auto_fill=True)
    torch.cuda.empty_cache()


@pytest.mark.parametrize("local", [True, False])
def test_llama2_model_source(tmp_path, monkeypatch, local):
    """Resolve the pipeline and generation config from the same source."""
    transformers = Mock()
    monkeypatch.setattr(llama2, "transformers", transformers)
    monkeypatch.setattr(
        llama2.HuggingFace, "check_installation", staticmethod(lambda: None)
    )
    monkeypatch.setattr(
        llama2.Llama2, "compile_default_configs", staticmethod(lambda: ({}, {}))
    )
    config = copy.deepcopy(_PIPE_CFG)
    if local:
        config["model"]["model_path"] = str(tmp_path)
    spacy.blank("en").add_pipe("llm", config=config)
    expected = str(tmp_path) if local else "meta-llama/Llama-2-7b-hf"
    assert transformers.pipeline.call_args.kwargs["model"] == expected
    transformers.GenerationConfig.from_pretrained.assert_called_once_with(expected)


def test_missing_llama2_directory(tmp_path):
    """A typo in a local path must not trigger a Hub lookup."""
    with pytest.raises(ValueError, match="model_path"):
        llama2.llama2_hf(name="Llama-2-7b-hf", model_path=str(tmp_path / "missing"))
