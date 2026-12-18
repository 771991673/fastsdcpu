import os
from typing import Any

import torch
from diffusers import (
    DiffusionPipeline,
    SanaSprintImg2ImgPipeline,
)


def is_sana_model(model_id: str) -> bool:
    return "sana" in (model_id or "").lower()


def is_sana_sprint_model(model_id: str) -> bool:
    return is_sana_model(model_id) and "sprint" in model_id.lower()


def get_sana_pipeline(
    model_id: str,
    use_local_model: bool = False,
    torch_dtype: torch.dtype | None = None,
    **pipeline_args,
) -> Any:
    """Loads a SANA text to image pipeline for PyTorch (CPU/GPU).

    Defaults to float32; set SANA_DTYPE=bfloat16 (or float16) on
    memory-constrained CPU hosts, where the Gemma text encoder in
    float32 can exceed RAM and get the process OOM-killed.
    """
    # SANA_DTYPE, when set, overrides the caller's dtype (the app passes
    # float32 on CPU, which OOMs on memory-constrained hosts).
    dtype_name = os.environ.get("SANA_DTYPE", "").lower()
    if dtype_name:
        torch_dtype = {
            "float32": torch.float32,
            "fp32": torch.float32,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float16": torch.float16,
            "fp16": torch.float16,
        }.get(dtype_name, torch_dtype)
    if torch_dtype is None:
        torch_dtype = torch.float32
    print(f"Loading SANA pipeline - {model_id} ({torch_dtype})")
    # DiffusionPipeline picks SanaPipeline or SanaSprintPipeline from the
    # model_index.json file, so SANA checkpoints with either pipeline class
    # can be loaded without special casing the model name.
    if os.environ.get("SANA_LOW_CPU_MEM") == "1":
        pipeline_args.setdefault("low_cpu_mem_usage", True)
    pipeline = DiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        local_files_only=use_local_model,
        **pipeline_args,
    )

    pipeline_class = pipeline.__class__.__name__
    if pipeline_class not in ("SanaPipeline", "SanaSprintPipeline"):
        raise ValueError(
            f"Model {model_id} is not a supported SANA pipeline ({pipeline_class})"
        )
    print(f"Using {pipeline_class}")
    return pipeline


def get_sana_image_to_image_pipeline(pipeline: Any) -> Any:
    pipeline_class = pipeline.__class__.__name__
    if pipeline_class == "SanaSprintPipeline":
        return SanaSprintImg2ImgPipeline(**pipeline.components)
    # SANA (non Sprint) does not have an image to image pipeline in diffusers
    return None
