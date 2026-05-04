from .base import load_model
from .streaming_llm import StreamingLLMWrapper
from .snapkv import SnapKVWrapper
from .pyramidkv import PyramidKVWrapper

METHOD_REGISTRY = {
    "dense":         None,
    "streaming_llm": StreamingLLMWrapper,
    "snapkv":        SnapKVWrapper,
    "pyramidkv":     PyramidKVWrapper,
}

__all__ = ["load_model", "METHOD_REGISTRY",
           "StreamingLLMWrapper", "SnapKVWrapper", "PyramidKVWrapper"]
