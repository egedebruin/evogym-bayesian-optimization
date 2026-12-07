import numpy as np
import random
import torch
import torch.nn as nn
import torch.nn.functional as F

from reinforcement_learning.rl import RL
from robot.brain_nn import BrainNN


class DDPG(RL):

    def __init__(self, num_actuators):
        self.gamma = 0.95
        self.policy_lr = 1e-4
        self.critic_lr = 1e-4
        self.tau = 0.01
        self.noise_theta = 0.15
        self.noise_sigma = 0.2
        self.noise_state = None

        super().__init__(num_actuators)

        self.target_critic_hidden_weights = None
        self.target_critic_hidden_biases = None
        self.target_critic_hidden2_weights = None
        self.target_critic_hidden2_biases = None
        self.target_critic_output_weights = None
        self.target_critic_output_biases = None

        # self.set_target_critic_parameters()


    def set_target_critic_parameters(self):
        self.target_critic_hidden_weights = nn.Parameter(self.critic_hidden_weights.clone().detach(),
                                                         requires_grad=False)
        self.target_critic_hidden_biases = nn.Parameter(self.critic_hidden_biases.clone().detach(),
                                                        requires_grad=False)
        self.target_critic_hidden2_weights = nn.Parameter(self.critic_hidden2_weights.clone().detach(),
                                                          requires_grad=False)
        self.target_critic_hidden2_biases = nn.Parameter(self.critic_hidden2_biases.clone().detach(),
                                                         requires_grad=False)
        self.target_critic_output_weights = nn.Parameter(self.critic_output_weights.clone().detach(),
                                                         requires_grad=False)
        self.target_critic_output_biases = nn.Parameter(self.critic_output_biases.clone().detach(),
                                                        requires_grad=False)

    def forward_target_critic(self, critic_input):
        h1 = F.relu(critic_input @ self.target_critic_hidden_weights + self.target_critic_hidden_biases)
        h2 = F.relu(h1 @ self.target_critic_hidden2_weights + self.target_critic_hidden2_biases)
        q_value = h2 @ self.target_critic_output_weights + self.target_critic_output_biases
        return q_value.squeeze(-1)

    def set_policy_optimizer(self, policy_weights, policy_lr):
        super().set_policy_optimizer(list(policy_weights.values()), policy_lr)

    def set_critic_optimizer(self, critic_weights, critic_lr):
        super().set_critic_optimizer(list(critic_weights.values()), critic_lr)

    def post_action(self, policy_weights, sensor_input, normalized_sensor_input, next_sensor_input, normalized_next_sensor_input, reward, raw_action, buffer, actuator_indices):
        super().post_action(policy_weights, sensor_input, normalized_sensor_input, next_sensor_input,
                            normalized_next_sensor_input, reward, raw_action, buffer, actuator_indices)
        buffer.append((normalized_sensor_input, raw_action, reward, normalized_next_sensor_input))
        self.update(policy_weights, buffer, actuator_indices)

    def control(self, sensor_input, policy_weights):
        """
        sensor_inputs: list of length M, each element = list/array of input_dim features
        """
        with torch.no_grad():
            sensor_tensor = torch.tensor(np.array(sensor_input), dtype=torch.float32)

            hidden = F.relu(sensor_tensor @ policy_weights['hidden_weights'] + policy_weights['hidden_biases'])
            raw_output = hidden @ policy_weights['output_weights'] + policy_weights['output_biases']
            raw_action = torch.sigmoid(raw_output).cpu().numpy()

        if self.do_update_policy:
            if self.noise_state is None or self.noise_state.shape != raw_action.shape:
                self.noise_state = np.zeros_like(raw_action)
            self.noise_state += self.noise_theta * (-self.noise_state) \
                                + self.noise_sigma * np.random.normal(size=raw_action.shape)
            raw_action = np.clip(raw_action + self.noise_state, 0.0, 1.0)

        return raw_action

    def get_input_size(self, num_actuators, policy_input, policy_output):
        if BrainNN.GLOBAL_CONTROLLER:
            return policy_input + policy_output
        return num_actuators * (policy_input + policy_output)

    def update(self, policy_weights, buffer, actuator_indices):
        # Make sure buffer has enough samples
        batch_size = min(64, len(buffer))

        # Sample without replacement
        batch = random.sample(buffer, batch_size)

        # Unpack batch into arrays
        states, actions, rewards, next_states = zip(*batch)

        states = np.stack(states)
        actions = np.stack(actions)
        rewards = np.array(rewards).reshape(-1, 1)
        next_states = np.stack(next_states)

        # Convert to critic inputs (25 actuators, zero-padded)
        critic_states = np.zeros((states.shape[0], 25, states.shape[2]), dtype=np.float32)
        critic_actions = np.zeros((actions.shape[0], 25, actions.shape[2]), dtype=np.float32)
        critic_next_states = np.zeros((next_states.shape[0], 25, next_states.shape[2]), dtype=np.float32)

        critic_states[:, actuator_indices] = states
        critic_actions[:, actuator_indices] = actions
        critic_next_states[:, actuator_indices] = next_states

        # Convert to tensors
        normalized_sensor_inputs = torch.as_tensor(states, dtype=torch.float32)
        rewards = torch.as_tensor(rewards, dtype=torch.float32)

        critic_states = torch.as_tensor(critic_states, dtype=torch.float32)
        critic_actions = torch.as_tensor(critic_actions, dtype=torch.float32)
        critic_next_states = torch.as_tensor(critic_next_states, dtype=torch.float32)

        if self.do_update_critic:
            for i in range(5):
                self.update_critic(policy_weights, critic_states, critic_actions, rewards, critic_next_states)
        if self.do_update_policy:
            self.update_policy(policy_weights, normalized_sensor_inputs, critic_states, actuator_indices)

    def update_critic(self, policy_weights, normalized_sensor_inputs, raw_actions, rewards, normalized_next_sensor_inputs):
        """
        normalized_sensor_inputs: (B, M, input_dim)
        raw_actions: (B, M, output_dim)
        rewards: (B, 1)
        normalized_next_sensor_inputs: (B, M, input_dim)
        """
        B, M, input_dim = normalized_sensor_inputs.shape

        # Concatenate all actuator states and actions per batch
        critic_inputs = torch.cat([normalized_sensor_inputs.reshape(B, -1), raw_actions.reshape(B, -1)], dim=-1)
        next_policy_actions = []

        with torch.no_grad():
            for m in range(M):
                next_hidden = F.relu(normalized_next_sensor_inputs[:, m, :] @ policy_weights['hidden_weights'] + policy_weights['hidden_biases'])
                next_a = torch.sigmoid(next_hidden @ policy_weights['output_weights'] + policy_weights['output_biases'])
                next_policy_actions.append(next_a)
            next_policy_actions = torch.cat(next_policy_actions, dim=-1)  # (B, M*output_dim)
            next_critic_inputs = torch.cat([normalized_next_sensor_inputs.reshape(B, -1), next_policy_actions], dim=-1)
            target_q = rewards.squeeze(-1) + self.gamma * self.forward_target_critic(next_critic_inputs)

        # Predicted Q
        predicted_q = self.forward_critic(critic_inputs)
        critic_loss = F.mse_loss(predicted_q, target_q)

        # Critic update
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_([
            self.critic_hidden_weights, self.critic_hidden_biases,
            self.critic_hidden2_weights, self.critic_hidden2_biases,
            self.critic_output_weights, self.critic_output_biases
        ], max_norm=1.0)

        self.critic_optimizer.step()
        self.soft_update_target()

    def soft_update_target(self):
        for target, source in [
            (self.target_critic_hidden_weights, self.critic_hidden_weights),
            (self.target_critic_hidden_biases, self.critic_hidden_biases),
            (self.target_critic_hidden2_weights, self.critic_hidden2_weights),
            (self.target_critic_hidden2_biases, self.critic_hidden2_biases),
            (self.target_critic_output_weights, self.critic_output_weights),
            (self.target_critic_output_biases, self.critic_output_biases),
        ]:
            target.data.copy_(self.tau * source.data + (1.0 - self.tau) * target.data)

    def update_policy(self, policy_weights, normalized_sensor_inputs, critic_states, actuator_indices):
        B, M, input_dim = normalized_sensor_inputs.shape

        all_actions = []

        for m in range(M):
            hidden = F.relu(
                normalized_sensor_inputs[:, m, :] @ policy_weights['hidden_weights'] + policy_weights['hidden_biases'])
            a = torch.sigmoid(hidden @ policy_weights['output_weights'] + policy_weights['output_biases'])
            all_actions.append(a)

        all_actions = torch.cat(all_actions, dim=-1)  # (B, M * output_dim)

        # Zero-pad to the maximum of 25 actuators
        output_dim = all_actions.shape[-1] // M
        padded_actions = torch.zeros(
            B, 25 * output_dim,
            device=all_actions.device,
            dtype=all_actions.dtype
        )

        actions_reshaped = all_actions.view(B, M, output_dim)
        padded_actions.view(B, 25, output_dim)[:, actuator_indices, :] = actions_reshaped

        # Concatenate states and actions for global critic
        critic_inputs = torch.cat([critic_states.reshape(B, -1), padded_actions], dim=-1)
        policy_loss = -self.forward_critic(critic_inputs).mean()

        self.policy_optimizer.zero_grad()
        policy_loss.backward()
        torch.nn.utils.clip_grad_norm_([
            policy_weights['hidden_weights'], policy_weights['hidden_biases'],
            policy_weights['output_weights'], policy_weights['output_biases']
        ], max_norm=1.0)
        self.policy_optimizer.step()
        self.clip_policy_params(policy_weights)