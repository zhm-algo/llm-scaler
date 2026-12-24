import logging

import comfy.ldm.minimax.model as minimax_model


class OmniXPUMiniMaxSage:
    CATEGORY = "OmniXPU"
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    DESCRIPTION = (
        "Switch experimental Sage attention for a single-GPU MiniMax H3 model. "
        "The required Sage and AutoRound XPU packages must be installed."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "enabled": ("BOOLEAN", {"default": True}),
            }
        }

    def apply(self, model, enabled):
        if not isinstance(model.get_model_object("diffusion_model"), minimax_model.MiniMaxH3Model):
            raise ValueError("OmniXPU MiniMax H3 Sage Switch requires a MiniMax H3 model")
        if "diffusion_model._forward" in model.object_patches:
            raise ValueError("OmniXPU MiniMax H3 Sage Switch currently supports single-GPU models only")
        if enabled:
            prepare = getattr(minimax_model.optimized_attention, "_omnixpu_minimax_sage_prepare", None)
            if not callable(prepare):
                raise RuntimeError(
                    "MiniMax H3 Sage adapter is unavailable; enable OmniXPU attention "
                    "with the auto or cute backend on a BMG XPU"
                )
            prepare()
        patched = model.clone()
        options = patched.model_options["transformer_options"]
        options["omnixpu_minimax_sage"] = enabled
        logging.getLogger("ComfyUI-OmniXPU").info(
            "[OmniXPU] MiniMax H3 workflow Sage switch: %s", "on" if enabled else "off"
        )
        return (patched,)
