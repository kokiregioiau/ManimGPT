import unittest

import torch

from manimgpt.config import ManimGPTError
from manimgpt.routing.sparse_router import LowRankDelta, dense_masked_reference, dispatch, load_balance, topk_routes
from manimgpt.training.cpu_feasibility import encode_fixture


class SparseTests(unittest.TestCase):
    def test_dispatch_skips_experts_and_task_gradients_are_nonzero(self):
        torch.manual_seed(42)
        experts = [LowRankDelta(8, 2, 4, 0.0) for _ in range(3)]
        for expert in experts:
            torch.nn.init.normal_(expert.b.weight, std=0.2)
        hidden = torch.randn(5, 8)
        for k, expected_calls in ((1, [1, 0, 0]), (2, [1, 1, 0])):
            scores = torch.tensor([[3.0, 1.5, -9.0]] * len(hidden), requires_grad=True)
            indices, weights, _ = topk_routes(scores, k)
            trace = {}
            output = dispatch(hidden, experts, indices, weights, trace)
            torch.testing.assert_close(output, dense_masked_reference(hidden, experts, indices, weights))
            self.assertEqual([trace[index]["calls"] for index in range(3)], expected_calls)
            grad, = torch.autograd.grad(output.square().mean(), scores)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(float(grad.norm()), 0.0)

    def test_load_balancing_has_finite_gradient_under_collapse(self):
        scores = torch.tensor([[2.0, 0.0, 0.0]] * 3, requires_grad=True)
        chosen, _, probabilities = topk_routes(scores, 1)
        loss = load_balance(probabilities, chosen)
        loss.backward()
        self.assertGreater(float(loss.detach()), 1.0)
        self.assertTrue(torch.isfinite(scores.grad).all())
        self.assertGreater(float(scores.grad[:, 0].sum()), 0.0)

    def test_chat_target_excludes_user_prefix(self):
        class FakeTokenizer:
            def apply_chat_template(self, _messages, *, tokenize, add_generation_prompt):
                return [1, 2, 3] if add_generation_prompt else [1, 2, 3, 8, 9]

        fixture = {"id": "test", "prompt": "prompt", "source": "assistant"}
        _, positions, labels = encode_fixture(FakeTokenizer(), fixture, 5)
        self.assertEqual(positions.tolist(), [2, 3])
        self.assertEqual(labels.tolist(), [[8, 9]])
        with self.assertRaisesRegex(ManimGPTError, "limit"):
            encode_fixture(FakeTokenizer(), fixture, 4)
