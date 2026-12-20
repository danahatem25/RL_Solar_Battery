"""Double DQN on top of stable-baselines3.

SB3 ships plain DQN: its target is max_a Q_target(s', a), so the same network
both picks the action and scores it. Any upward error in one action's value is
therefore carried straight into the target, and the bias grows with the number
of actions -- which is exactly our situation after widening the action set from
5 to 13 levels that often differ by very little.

Double DQN (van Hasselt et al., 2016) splits the two roles: the online network
picks the action, the target network scores it. Everything else -- replay
buffer, exploration schedule, target sync -- is inherited unchanged, so a run
differs from the SB3 baseline in this one respect only.
"""
import numpy as np
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.utils import polyak_update


class DoubleDQN(DQN):
    def train(self, gradient_steps: int, batch_size: int = 100) -> None:
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        losses = []

        for _ in range(gradient_steps):
            data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)

            with torch.no_grad():
                # online network chooses, target network evaluates
                next_actions = self.policy.q_net(data.next_observations).argmax(dim=1, keepdim=True)
                next_q = self.policy.q_net_target(data.next_observations)
                next_q = torch.gather(next_q, dim=1, index=next_actions)
                target_q = data.rewards + (1 - data.dones) * self.gamma * next_q

            current_q = torch.gather(self.policy.q_net(data.observations),
                                     dim=1, index=data.actions.long())
            loss = torch.nn.functional.smooth_l1_loss(current_q, target_q)
            losses.append(loss.item())

            self.policy.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()

        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/loss", np.mean(losses))
