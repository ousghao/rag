from typing import Any

from .config import LLM_MODEL_NAME


def load_llm() -> Any:
    """Load an open-source causal LLM from Hugging Face and return a LangChain wrapper.

    This function attempts to load the model in 4-bit quantization using bitsandbytes to
    fit into a 12GB GPU where possible. It builds a transformers `pipeline` and wraps it
    with `HuggingFacePipeline` for LangChain compatibility.
    """
    # Import heavy ML libraries lazily to avoid importing them at module import time.
    try:
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            pipeline,
        )
    except Exception as e:
        raise RuntimeError(
            "transformers library is required to load the LLM: %(err)s\n"
            "Install with: pip install transformers"
            % {"err": e}
        ) from e

    # Optional LangChain wrapper
    try:
        from langchain import HuggingFacePipeline  # type: ignore
        _HAS_LANGCHAIN_PIPELINE = True
    except Exception:
        _HAS_LANGCHAIN_PIPELINE = False

    # Quantization config for bitsandbytes
    bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype="float16")

    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_NAME, use_fast=True)

    model = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL_NAME,
        device_map="auto",
        quantization_config=bnb_config,
        trust_remote_code=True,
    )

    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=256,
        temperature=0.2,
        do_sample=False,
    )

    if _HAS_LANGCHAIN_PIPELINE:
        from langchain import HuggingFacePipeline  # type: ignore

        hf_pipe = HuggingFacePipeline(pipeline=pipe)
        return hf_pipe
    # Fallback: return the raw transformers pipeline object
    return pipe
