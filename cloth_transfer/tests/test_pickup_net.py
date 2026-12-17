import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
class PickupNetTests(unittest.TestCase):
    def test_release_choice_trades_predicted_miss_against_a_likely_fall(self):
        import torch
        from cloth_transfer.models.pickup_net import choose_release

        share = torch.tensor([[0.20, 0.30, 0.50], [0.20, 0.30, 0.50]])
        held = torch.tensor([[1.0, 1.0, 1.0], [1.0, 0.2, 1.0]])
        choice = choose_release(share, held, torch.tensor([0.28, 0.28]))
        self.assertEqual(choice.tolist(), [1, 0])

    def test_share_error_ignores_drapes_that_fell(self):
        import torch
        from cloth_transfer.models.pickup_net import PickupNet, StateNet, outcome_loss

        held = torch.tensor([[1.0, 0.0]])
        logits = torch.zeros(1, 2)
        near = outcome_loss(torch.tensor([[0.3, 0.9]]), logits, torch.tensor([[0.3, 0.1]]), held)
        far = outcome_loss(torch.tensor([[0.3, 0.2]]), logits, torch.tensor([[0.3, 0.1]]), held)
        self.assertAlmostEqual(near.item(), far.item())
        share, hold = PickupNet(frames=10, releases=4)(torch.zeros(2, 10, 96, 96))
        self.assertEqual((tuple(share.shape), tuple(hold.shape)), ((2, 4), (2, 4)))
        self.assertEqual(tuple(StateNet(releases=4)(torch.zeros(3, 2))[0].shape), (3, 4))
