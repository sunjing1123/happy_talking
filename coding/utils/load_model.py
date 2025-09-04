def initialize_model(model_file: str, device: str = "cuda", **kwargs):
    if kwargs.get("force_original_format", False):
        model_instance = load_original_format_model(model_file, device, **kwargs)
        return model_instance, "original"

    if model_file.endswith(".engine") or model_file.endswith(".trt"):
        from .tensorrt_utils import TRTWrapper
        model_instance = TRTWrapper(model_file)
        return model_instance, "tensorrt"
    else:
        raise ValueError(f"Unsupported model file type: {model_file}")

def create_model_instance(
    model_file: str,
    device: str = "cuda",
    component_name="",
    package_path="..models.compament",
    **kwargs,
):
    import importlib

    module_component = getattr(importlib.import_module(package_path, __package__), component_name)

    model_instance = module_component(**kwargs)
    model_instance.load_model(model_file).to(device)
    return model_instance


def load_original_format_model(
    model_file: str,
    device: str = "cuda",
    component_name="",
    package_path="..uv_base.compament",
    force_original_format=False,
    **kwargs,
):
    import importlib

    module_component = getattr(importlib.import_module(package_path, __package__), component_name)
    model_instance = module_component(**kwargs)
    return model_instance