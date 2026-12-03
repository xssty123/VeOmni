from veomni.arguments import parse_args
from veomni.trainer.vlm_trainer import VeOmniVLMArguments, VLMTrainer
from veomni.utils.device import IS_NPU_AVAILABLE


if __name__ == "__main__":
    args = parse_args(VeOmniVLMArguments)
    gc_config = args.model.accelerator.gradient_checkpointing
    if IS_NPU_AVAILABLE and gc_config.enable and gc_config.selective_recompute_layers > 0:
        gdn_forward_op = "fla_npu_stable.npu_chunk_gated_delta_rule_fwd.default"
        if any(name.strip().removeprefix("torch.ops.") == gdn_forward_op for name in gc_config.save_ops):
            # SAC resolves save_ops during trainer construction, before the first GDN forward.
            from fla_npu.ops.ascendc import _stable

            _stable.load()

    trainer = VLMTrainer(args)
    trainer.train()
