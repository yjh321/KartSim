import unittest

import torch

import train_gru

HEADS = [4, 3, 2, 2, 2]


class ReplayTest(unittest.TestCase):
    def test_replaying_a_sequence_gives_what_acting_saw(self):
        """The update must see the same probabilities and values the driving policy had, memory resets included."""
        torch.manual_seed(0)
        policy = train_gru.GRUPolicy(8, hidden=16, heads=HEADS)
        steps, races = 6, 3
        obs = torch.randn(steps, races, 8)
        first = torch.zeros(steps, races)
        first[3, 1] = first[2, 2] = 1  # races 1 and 2 end mid-sequence and a new one starts
        h0 = torch.randn(2, races, 16)
        h, actions, logps, values = h0.clone(), [], [], []
        for k in range(steps):
            h = h * (1 - first[k]).view(1, -1, 1)
            action, logp, value, h = policy.act(obs[k], h)
            actions.append(action); logps.append(logp); values.append(value)
        logp, entropy, value = policy.evaluate(obs, torch.stack(actions), h0, first)
        self.assertTrue(torch.allclose(logp, torch.stack(logps), atol=1e-5))
        self.assertTrue(torch.allclose(value, torch.stack(values), atol=1e-5))
        self.assertEqual(entropy.shape, (steps, races))

    def test_a_reset_forgets_the_old_race(self):
        torch.manual_seed(0)
        policy = train_gru.GRUPolicy(8, hidden=16, heads=HEADS)
        obs = torch.randn(1, 1, 8)
        action = torch.zeros(1, 1, len(HEADS), dtype=torch.long)
        fresh = policy.evaluate(obs, action, torch.zeros(2, 1, 16), torch.zeros(1, 1))
        reset = policy.evaluate(obs, action, torch.randn(2, 1, 16), torch.ones(1, 1))
        for a, b in zip(fresh, reset):
            self.assertTrue(torch.allclose(a, b))

    def test_a_new_policy_starts_out_holding_forward(self):
        policy = train_gru.GRUPolicy(8, hidden=16, heads=HEADS)
        action, _, _, h = policy.act(torch.zeros(5, 8), policy.initial_state(5), deterministic=True)
        self.assertTrue(torch.all(action[:, 1] == 1))
        self.assertEqual(h.shape, (2, 5, 16))


class SequencesTest(unittest.TestCase):
    def test_columns_follow_one_race_and_the_last_chunk_is_padded(self):
        steps, races, length = 5, 2, 2
        x = torch.arange(1, steps * races + 1, dtype=torch.float32).reshape(steps, races)
        seq = train_gru.to_sequences(x, length)
        chunks = 3
        self.assertEqual(seq.shape, (length, chunks * races))
        for n in range(chunks):
            for b in range(races):
                for k in range(length):
                    t = n * length + k
                    self.assertEqual(seq[k, n * races + b].item(), x[t, b].item() if t < steps else 0)

    def test_memories_line_up_with_the_sequences(self):
        """learn() lays out the saved memories [chunks, 2, B, H] in to_sequences' column order."""
        chunks, races, hidden = 3, 2, 4
        h_buf = torch.randn(chunks, 2, races, hidden)
        h0 = h_buf.transpose(0, 1).reshape(2, chunks * races, -1)
        for n in range(chunks):
            for b in range(races):
                self.assertTrue(torch.equal(h0[:, n * races + b], h_buf[n, :, b]))


if __name__ == "__main__":
    unittest.main()
