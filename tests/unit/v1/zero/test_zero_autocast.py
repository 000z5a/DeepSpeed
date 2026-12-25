# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

from copy import deepcopy

import pytest

import torch
from torch.nn.parallel import DistributedDataParallel as DDP

from unit.common import DistributedTest, enable_determinism, allclose_on_all_ranks
from unit.simple_model import SimpleModel
from unit.util import bf16_required_version_check

import deepspeed
from deepspeed.accelerator import get_accelerator
from deepspeed.runtime.zero import GatheredParameters
from deepspeed.runtime.torch_autocast import PARAM_COMM_DTYPE_ATTR_NAME, get_comm_dtype


def cls_to_qualname(cls):
    return f"{cls.__module__}.{cls.__name__}"


class SimpleModelWithLayerNorm(torch.nn.Module):

    def __init__(self, hidden_dim, nlayers=1):
        super(SimpleModelWithLayerNorm, self).__init__()
        self.linears = torch.nn.ModuleList([torch.nn.Linear(hidden_dim, hidden_dim) for i in range(nlayers)])
        self.norm = torch.nn.LayerNorm(hidden_dim)
        self.cross_entropy_loss = torch.nn.CrossEntropyLoss()

    def forward(self, x, y):
        x = self.linears[0](x)
        x = self.norm(x)
        return self.cross_entropy_loss(x, y)


def step_amp(enabled, baseline_model, baseline_optimizer, target_engine, dtype, enable_autocast_outside,
             baseline_scaler, step, x, y, expect_match):
    device_type = get_accelerator().device_name()

    # Runs the forward pass with autocasting.
    with torch.autocast(device_type=device_type, dtype=dtype, enabled=enabled):
        baseline_optimizer.zero_grad()
        baseline_loss = baseline_model(x, y)

    baseline_scaler.scale(baseline_loss).backward()
    baseline_scaler.step(baseline_optimizer)
    baseline_scaler.update()

    # We don't need torch.autocast here in real applications, but want to test the behavior of nested autocast.
    with torch.autocast(device_type=device_type, dtype=dtype, enabled=enable_autocast_outside):
        target_loss = target_engine(x, y)

    # reduce-scatter in `dtype` makes a difference in the loss.
    if step <= 1 and expect_match:
        allclose_on_all_ranks(baseline_loss, target_loss)

    target_engine.backward(target_loss)
    target_engine.step()


@enable_determinism(123)
def compare_loss(model_cls,
                 enable,
                 zero_stage,
                 model_dtype,
                 dtype,
                 autocast_conf,
                 enable_autocast_outside,
                 lower_precision_safe_modules,
                 expect_match=True):
    iteration = 5
    hidden_dim = 10
    lr = 0.001

    if dtype == torch.bfloat16 and not bf16_required_version_check():
        pytest.skip("bf16 is not supported in this environment")

    if dtype == torch.float16 and not get_accelerator().is_fp16_supported():
        pytest.skip("fp16 is not supported in this environment")

    config_dict = {
        "train_micro_batch_size_per_gpu": 1,
        "steps_per_print": 1,
        "zero_optimization": {
            "stage": zero_stage,
        },
        "torch_autocast": autocast_conf,
    }

    model = model_cls(hidden_dim)
    model.to(model_dtype)

    deepspeed.init_distributed(dist_backend='nccl')

    i = get_accelerator().current_device()
    device = get_accelerator().current_device_name()
    # Only accelerators that expose per-device handles (cuda:0, xpu:0, ...) take
    # device_ids/output_device; the ones that map every rank onto a single shared
    # device (cpu, hpu) do not.
    indexed_device = get_accelerator().device_name(0) != get_accelerator().device_name()
    ddp_kwargs = {'device_ids': [i], 'output_device': i} if indexed_device else {}
    baseline_model = DDP(deepcopy(model).to(device=device, dtype=torch.float32), **ddp_kwargs)
    baseline_optimizer = torch.optim.AdamW(baseline_model.parameters(), lr=lr, weight_decay=0.0)
    baseline_scaler = torch.amp.GradScaler(device=get_accelerator().device_name())

    stage_3_enabled = config_dict["zero_optimization"]["stage"] == 3
    if stage_3_enabled:
        # Trick to avoid conversion to fp32 in Init() while also avoiding deepspeed's mixed precision
        # Ideally Init() should have a flag to avoid conversion to fp32
        import copy
        config_for_init = copy.deepcopy(config_dict)
        if model_dtype == torch.float16:
            config_for_init["fp16"] = {"enabled": True}
        elif model_dtype == torch.bfloat16:
            config_for_init["bf16"] = {"enabled": True}

        with deepspeed.zero.Init(config_dict_or_path=config_for_init):
            target_model = model_cls(hidden_dim)
        with GatheredParameters(target_model.parameters(), modifier_rank=0):
            for p1, p2 in zip(target_model.parameters(), model.parameters()):
                p1.data.copy_(p2.data)
    else:
        target_model = deepcopy(model)

    ds_optimizer = torch.optim.Adam(target_model.parameters(), lr=lr)
    target_engine, _, _, _ = deepspeed.initialize(config=config_dict, model=target_model, optimizer=ds_optimizer)
    train_batch_size = config_dict["train_micro_batch_size_per_gpu"]

    xs = [torch.randn(train_batch_size, hidden_dim, device=device, dtype=torch.float32) for _ in range(iteration)]
    ys = [torch.randn_like(x) for x in xs]

    for i, (x, y) in enumerate(zip(xs, ys)):
        step_amp(enable, baseline_model, baseline_optimizer, target_engine, dtype, enable_autocast_outside,
                 baseline_scaler, i, x, y, expect_match)

    for module in target_engine.modules():
        for p in module.parameters(recurse=False):
            if module.__class__ in lower_precision_safe_modules and autocast_conf["enabled"]:
                assert hasattr(
                    p, PARAM_COMM_DTYPE_ATTR_NAME
                ), f"A module is in the lower precision safe list, but param does not have autocast_dtype: {module.__class__.__name__}"
                assert get_comm_dtype(
                    p
                ) == dtype, f"dtype of a module in the lower precision safe list is not set to {dtype}: {module.__class__.__name__}"
            else:
                assert not hasattr(
                    p, PARAM_COMM_DTYPE_ATTR_NAME
                ), f"A module is not in the lower precision safe list, but param has autocast_dtype: {module.__class__.__name__}"
                assert get_comm_dtype(
                    p
                ) == model_dtype, f"comm dtype doesn't match module dtype though the module is not in lower precision list"
    target_engine.destroy()


@pytest.mark.parametrize("enable", [True])
class TestZeroAutoCast(DistributedTest):
    world_size = 2

    @pytest.mark.parametrize("zero_stage", [0, 1, 2, 3])
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
    def test(self, enable, zero_stage, dtype):
        lower_precision_safe_modules = [torch.nn.Linear]
        autocast_conf = {"enabled": enable, "dtype": str(dtype)}

        compare_loss(SimpleModel, enable, zero_stage, torch.float32, dtype, autocast_conf, False,
                     lower_precision_safe_modules)

    @pytest.mark.parametrize("zero_stage", [0, 1, 2, 3])
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
    def test_safe_modules_conf(self, enable, zero_stage, dtype):
        lower_precision_safe_modules = [torch.nn.Linear]
        autocast_conf = {
            "enabled": enable,
            "dtype": str(dtype),
            "lower_precision_safe_modules": [cls_to_qualname(cls) for cls in lower_precision_safe_modules]
        }

        # The model has both lower precision safe and unsafe modules.
        compare_loss(SimpleModelWithLayerNorm, enable, zero_stage, torch.float32, dtype, autocast_conf, False,
                     lower_precision_safe_modules)

    @pytest.mark.parametrize("zero_stage", [0, 1, 2, 3])
    @pytest.mark.parametrize("dtype", [torch.bfloat16])
    def test_nested_autocast(self, enable, zero_stage, dtype):
        lower_precision_safe_modules = [torch.nn.Linear]
        autocast_conf = {
            "enabled": False,
            "dtype": str(dtype),
        }

        # torch.autocast is disabled in DeepSpeed engine
        compare_loss(SimpleModelWithLayerNorm,
                     enable,
                     zero_stage,
                     torch.float32,
                     dtype,
                     autocast_conf,
                     True,
                     lower_precision_safe_modules,
                     expect_match=False)

    @pytest.mark.parametrize("zero_stage", [0, 1, 2, 3])
    @pytest.mark.parametrize("dtype", [torch.bfloat16])
    def test_lower_precision_model(self, enable, zero_stage, dtype):
        lower_precision_safe_modules = [torch.nn.Linear]
        autocast_conf = {
            "enabled": enable,
            "dtype": str(dtype),
        }

        # Use the same dtype for model as autocast dtype
        compare_loss(SimpleModelWithLayerNorm, enable, zero_stage, dtype, dtype, autocast_conf, True,
                     lower_precision_safe_modules, False)


def sgd_engine(zero_stage, dtype, num_param_groups=1, clip_grad=0.0, accumulation_steps=1, zero_config=None):
    """An fp32 model under torch_autocast. SGD with lr=1 changes each weight by exactly the gradient it is given."""
    if dtype == torch.bfloat16 and not bf16_required_version_check():
        pytest.skip("bf16 is not supported in this environment")
    if dtype == torch.float16 and not get_accelerator().is_fp16_supported():
        pytest.skip("fp16 is not supported in this environment")

    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.GELU(), torch.nn.Linear(16, 1))
    params = list(model.parameters())
    param_groups = [{"params": params[i::num_param_groups]} for i in range(num_param_groups)]
    config = {
        "train_micro_batch_size_per_gpu": 4,
        "gradient_accumulation_steps": accumulation_steps,
        "gradient_clipping": clip_grad,
        "zero_allow_untested_optimizer": True,
        "zero_force_ds_cpu_optimizer": False,
        "zero_optimization": {
            "stage": zero_stage,
            **(zero_config or {})
        },
        "torch_autocast": {
            "enabled": True,
            "dtype": str(dtype)
        },
    }
    engine, _, _, _ = deepspeed.initialize(config=config, model=model, optimizer=torch.optim.SGD(param_groups, lr=1.0))
    scaler = engine.optimizer.torch_autocast_gradscaler if zero_stage > 0 else engine.torch_autocast_z0_gradscaler
    if scaler is not None:
        # At the default of 65536 the fp16 backward pass of this model overflows.
        scaler.load_state_dict({**scaler.state_dict(), "scale": 1024.0})
    return engine


def full_weights(engine):
    params = list(engine.module.parameters())
    with GatheredParameters(params, enabled=engine.zero_optimization_stage() == 3):
        return [p.detach().cpu().clone() for p in params]


def micro_batch(seed, rank):
    return torch.randn(4, 8, generator=torch.Generator().manual_seed(1000 * seed + rank))


def train_step(engine, seed=0):
    """One optimizer step. Returns the gradient that SGD applied to each parameter, and the gradient of the same
    weights and batches computed in fp32 by plain PyTorch."""
    accumulation_steps = engine.gradient_accumulation_steps()
    world_size = deepspeed.comm.get_world_size()
    before = full_weights(engine)

    reference = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.GELU(), torch.nn.Linear(16, 1))
    with torch.no_grad():
        for p, weight in zip(reference.parameters(), before):
            p.copy_(weight)
    for micro_step in range(accumulation_steps):
        for rank in range(world_size):
            loss = reference(micro_batch(seed + micro_step, rank)).square().mean()
            (loss / (accumulation_steps * world_size)).backward()

    for micro_step in range(accumulation_steps):
        x = micro_batch(seed + micro_step, deepspeed.comm.get_rank()).to(engine.device)
        engine.backward(engine(x).float().square().mean())
        engine.step()

    applied = [old - new for old, new in zip(before, full_weights(engine))]
    return applied, [p.grad for p in reference.parameters()]


def global_norm(tensors):
    return torch.stack([t.norm() for t in tensors]).norm()


def assert_grads_close(actual, expected):
    # The low precision of autocast changes the gradients by less than 1%.
    for i, (a, e) in enumerate(zip(actual, expected)):
        assert (a - e).norm() <= 0.02 * e.norm(), f"param {i}: gradient norm {a.norm():.4g}, expected {e.norm():.4g}"


class TestZeroAutoCastGradScaler(DistributedTest):
    world_size = 2

    @pytest.mark.parametrize("offload", [False, True])
    @pytest.mark.parametrize("zero_stage", [0, 1, 2, 3])
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
    def test_gradient_clipping(self, dtype, zero_stage, offload):
        if offload and zero_stage == 0:
            pytest.skip("optimizer offload needs ZeRO")
        zero_config = {"offload_optimizer": {"device": "cpu"}} if offload else None

        for accumulation_steps in (1, 2):
            for clip_grad in (0.05, 100.0):  # below and above the gradient norm
                engine = sgd_engine(zero_stage,
                                    dtype,
                                    clip_grad=clip_grad,
                                    accumulation_steps=accumulation_steps,
                                    zero_config=zero_config)
                for step in range(2):
                    applied, grads = train_step(engine, seed=10 * step)
                    norm = global_norm(grads)
                    assert 0.05 < norm < 100.0
                    assert float(engine.get_global_grad_norm()) == pytest.approx(float(norm), rel=0.02)
                    assert_grads_close(applied, [g * min(1.0, clip_grad / float(norm)) for g in grads])
                engine.destroy()

    @pytest.mark.parametrize("zero_stage,compute_grad_norm", [(1, True), (2, True), (3, True), (1, False), (2, False)])
    def test_overflow(self, zero_stage, compute_grad_norm):
        """An inf that only one rank holds after the reduction skips the step and halves the scale on every rank."""
        engine = sgd_engine(zero_stage,
                            torch.float16,
                            num_param_groups=2,
                            zero_config={"compute_grad_norm": compute_grad_norm})
        scaler = engine.optimizer.torch_autocast_gradscaler
        init_scale = scaler.get_scale()

        def add_inf(grad):
            grad = grad.clone()
            grad.view(-1)[0] = float("inf")
            return grad

        handle = next(engine.module.parameters()).register_hook(add_inf)
        for step in range(1, 4):
            applied, _ = train_step(engine, seed=step)
            assert all(torch.count_nonzero(g) == 0 for g in applied)
            assert engine.skipped_steps == step
            assert scaler.get_scale() == init_scale / 2**step
        handle.remove()

        applied, grads = train_step(engine)
        assert_grads_close(applied, grads)
        assert engine.skipped_steps == 3
        assert scaler.get_scale() == init_scale / 8

    @pytest.mark.parametrize("zero_stage", [1, 2, 3])
    def test_scale_growth_with_param_groups(self, zero_stage):
        """The scale grows after growth_interval steps, however many param groups there are, and never within a step."""
        engine = sgd_engine(zero_stage, torch.float16, num_param_groups=3)
        scaler = engine.optimizer.torch_autocast_gradscaler
        init_scale = scaler.get_scale()
        scaler.set_growth_interval(2)
        for step in range(4):
            applied, grads = train_step(engine, seed=step)
            assert_grads_close(applied, grads)
            assert scaler.get_scale() == init_scale * 2**((step + 1) // 2)


class TestZeroAutoCastGradScalerZenFlow(DistributedTest):
    world_size = 2
    # overlap_step runs the optimizer in a child process, which daemonic processes cannot start.
    non_daemonic_procs = True
    reuse_dist_env = False

    def test_zenflow_scale(self):
        """ZenFlow with overlap_step has its own step(). The scale must be halved on overflow and grow back afterwards."""
        if not get_accelerator().is_fp16_supported():
            pytest.skip("fp16 is not supported in this environment")
        config = {
            "train_micro_batch_size_per_gpu": 4,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-3
                }
            },
            "zero_optimization": {
                "stage": 3,
                "offload_optimizer": {
                    "device": "cpu"
                },
                "zenflow": {
                    "topk_ratio": 0.2,
                    "select_strategy": "step",
                    "select_interval": 1,
                    "update_interval": 1,
                    "overlap_step": True,
                    "full_warm_up_rounds": 100,
                }
            },
            "torch_autocast": {
                "enabled": True,
                "dtype": "fp16"
            },
        }
        model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.GELU(), torch.nn.Linear(16, 2))
        engine, _, _, _ = deepspeed.initialize(config=config, model=model, model_parameters=model.parameters())
        scaler = engine.optimizer.torch_autocast_gradscaler
        init_scale = scaler.get_scale()
        scaler.set_growth_interval(2)

        handle = next(engine.module.parameters()).register_hook(lambda grad: torch.full_like(grad, float("inf")))
        scales = []
        for step in range(6):
            if step == 2:
                handle.remove()
            x = micro_batch(step, deepspeed.comm.get_rank()).to(engine.device)
            engine.backward(engine(x).float().square().mean())
            engine.step()
            scales.append(scaler.get_scale() / init_scale)
        assert scales == [0.5, 0.25, 0.25, 0.5, 0.5, 1.0]
