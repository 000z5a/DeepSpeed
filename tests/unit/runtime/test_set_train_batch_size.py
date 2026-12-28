# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""set_train_batch_size() must not cut the following gradient accumulation windows short."""

import pytest
import torch

import deepspeed
from unit.common import DistributedTest

LR = 0.1


def _init(zero_stage, grad_accum_steps):
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 1)
    reference = torch.nn.Linear(4, 1)
    reference.load_state_dict(model.state_dict())
    config = {
        "train_micro_batch_size_per_gpu": 1,
        "gradient_accumulation_steps": grad_accum_steps,
        "gradient_clipping": 0.0,
        "zero_allow_untested_optimizer": True,
        "zero_optimization": {
            "stage": zero_stage,
        },
    }
    engine, *_ = deepspeed.initialize(model=model, optimizer=torch.optim.SGD(model.parameters(), lr=LR), config=config)
    return engine, reference


class TestSetTrainBatchSize(DistributedTest):
    world_size = 1

    @pytest.mark.parametrize("zero_stage", [0, 1, 2])
    def test_change_between_windows_matches_torch(self, zero_stage):
        windows = [2, 3, 3, 1, 4]
        engine, reference = _init(zero_stage, windows[0])
        optimizer = torch.optim.SGD(reference.parameters(), lr=LR)
        torch.manual_seed(1)

        for updates, grad_accum_steps in enumerate(windows):
            engine.set_train_batch_size(grad_accum_steps)
            for _ in range(grad_accum_steps):
                assert engine.global_steps == updates
                x = torch.randn(1, 4)
                (reference(x).square().mean() / grad_accum_steps).backward()
                engine.backward(engine(x.to(engine.device)).square().mean())
                engine.step()
            assert engine.global_steps == updates + 1
            optimizer.step()
            optimizer.zero_grad()
            for actual, expected in zip(engine.module.parameters(), reference.parameters()):
                torch.testing.assert_close(actual.detach().cpu(), expected.detach())

    # (old steps, micro-batches done in the open window, new steps, micro-batches until the window closes)
    @pytest.mark.parametrize("old,done,new,remaining", [(4, 1, 3, 2), (4, 3, 2, 1), (2, 1, 5, 4), (3, 2, 3, 1)])
    def test_change_inside_window_keeps_accumulated_micro_batches(self, old, done, new, remaining):
        engine, _ = _init(0, old)

        def updates_after(micro_batches):
            for _ in range(micro_batches):
                engine.backward(engine(torch.randn(1, 4, device=engine.device)).square().mean())
                engine.step()
            return engine.global_steps

        assert updates_after(old + done) == 1
        engine.set_train_batch_size(new)
        assert updates_after(remaining - 1) == 1
        assert updates_after(1) == 2
        assert updates_after(new - 1) == 2
        assert updates_after(1) == 3
