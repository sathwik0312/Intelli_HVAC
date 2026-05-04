"""Reinforcement learning - Proximal Policy Optimization (PPO) agent.

Creates a PPOClipAgent from tf_agents with deep MLP actor-distribution
and value networks suitable for continuous HVAC setpoint control.

The interface mirrors create_sac_agent() so that train.py can dispatch
between agents with minimal branching.
"""

from typing import Optional, Sequence

import tensorflow as tf
from tf_agents.agents import tf_agent
from tf_agents.agents.ppo import ppo_clip_agent
from tf_agents.typing import types

from smart_control.reinforcement_learning.agents.networks.ppo_networks import (
    create_ppo_actor_network,
)
from smart_control.reinforcement_learning.agents.networks.ppo_networks import (
    create_ppo_value_network,
)


def create_ppo_agent(
    time_step_spec: types.TimeStep,
    action_spec: types.NestedTensorSpec,
    # Network architecture
    actor_fc_layers: Sequence[int] = (256, 256),
    value_fc_layers: Sequence[int] = (256, 256),
    dropout_rate: Optional[float] = None,
    # Optimiser
    learning_rate: float = 3e-4,
    # PPO clip parameters
    importance_ratio_clipping: float = 0.2,
    lambda_value: float = 0.95,
    discount_factor: float = 0.99,
    entropy_regularization: float = 0.0,
    value_pred_loss_coef: float = 0.5,
    num_epochs: int = 10,
    use_gae: bool = True,
    use_td_lambda_return: bool = True,
    normalize_rewards: bool = True,
    reward_norm_clipping: float = 10.0,
    normalize_observations: bool = True,
    # Training bookkeeping
    gradient_clipping: Optional[float] = 0.5,
    debug_summaries: bool = False,
    summarize_grads_and_vars: bool = False,
    train_step_counter: Optional[tf.Variable] = None,
) -> tf_agent.TFAgent:
  """Creates a PPO Clip agent.

  Args:
    time_step_spec: A ``TimeStep`` spec of the expected time_steps.
    action_spec: A nest of BoundedTensorSpec representing the actions.
    actor_fc_layers: Hidden-layer sizes for the actor network.
    value_fc_layers: Hidden-layer sizes for the value network.
    dropout_rate: Optional dropout rate for both networks.
    learning_rate: Adam optimiser learning rate (shared actor + value).
    importance_ratio_clipping: ε in the PPO-Clip objective.
    lambda_value: λ for Generalised Advantage Estimation (GAE).
    discount_factor: Discount γ for future rewards.
    entropy_regularization: Coefficient on the entropy bonus term.
    value_pred_loss_coef: Coefficient on the value-function MSE loss.
    num_epochs: Number of gradient epochs per collected batch.
    use_gae: Whether to use GAE for advantage estimation.
    use_td_lambda_return: Whether to use TD(λ) as the value target.
    normalize_rewards: Whether to normalise rewards with running stats.
    reward_norm_clipping: Clip rewards after normalisation to this range.
    normalize_observations: Whether to normalise observations on-line.
    gradient_clipping: Global gradient norm clip (None = disabled).
    debug_summaries: Emit extra TensorBoard debug summaries.
    summarize_grads_and_vars: Summarise gradients and variables.
    train_step_counter: Counter incremented each training step.

  Returns:
    A PPOClipAgent instance.
  """
  if train_step_counter is None:
    train_step_counter = tf.Variable(0, trainable=False, dtype=tf.int64)

  # Observation spec comes from the time_step_spec
  observation_spec = time_step_spec.observation

  actor_net = create_ppo_actor_network(
      observation_spec=observation_spec,
      action_spec=action_spec,
      fc_layers=actor_fc_layers,
      dropout_rate=dropout_rate,
  )

  value_net = create_ppo_value_network(
      observation_spec=observation_spec,
      fc_layers=value_fc_layers,
      dropout_rate=dropout_rate,
  )

  optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

  agent = ppo_clip_agent.PPOClipAgent(
      time_step_spec=time_step_spec,
      action_spec=action_spec,
      optimizer=optimizer,
      actor_net=actor_net,
      value_net=value_net,
      importance_ratio_clipping=importance_ratio_clipping,
      lambda_value=lambda_value,
      discount_factor=discount_factor,
      entropy_regularization=entropy_regularization,
      value_pred_loss_coef=value_pred_loss_coef,
      num_epochs=num_epochs,
      use_gae=use_gae,
      use_td_lambda_return=use_td_lambda_return,
      normalize_rewards=normalize_rewards,
      reward_norm_clipping=reward_norm_clipping,
      normalize_observations=normalize_observations,
      gradient_clipping=gradient_clipping,
      debug_summaries=debug_summaries,
      summarize_grads_and_vars=summarize_grads_and_vars,
      train_step_counter=train_step_counter,
  )

  agent.initialize()
  return agent
