"""Network architectures for PPO agent.

This module provides functions to create actor-distribution and value networks
for PPO agents controlling continuous HVAC setpoints.

The actor outputs a Normal distribution over actions (Gaussian policy), while
the value network outputs a scalar state-value estimate.  Both use the same
MLP backbone (dense layers with ReLU activations and Glorot initialisation)
that is already used by the SAC networks, keeping the two agents comparable.
"""

import functools
from typing import Optional, Sequence

import tensorflow as tf
from tf_agents.networks import actor_distribution_network
from tf_agents.networks import value_network
from tf_agents.typing import types

# Consistent dense-layer factory matching sac_networks.py
dense = functools.partial(
    tf.keras.layers.Dense,
    activation=tf.keras.activations.relu,
    kernel_initializer='glorot_uniform',
)


def create_ppo_actor_network(
    observation_spec: types.NestedTensorSpec,
    action_spec: types.NestedTensorSpec,
    fc_layers: Sequence[int] = (256, 256),
    dropout_rate: Optional[float] = None,
    name: str = 'ppo_actor',
) -> actor_distribution_network.ActorDistributionNetwork:
  """Creates an actor-distribution network for PPO.

  The network maps observations to a Normal distribution over actions.
  Actions are squashed through tanh by the distribution projection layer so
  they stay within the bounded action spec.

  Args:
    observation_spec: A nest of TensorSpec describing the observations.
    action_spec: A nest of BoundedTensorSpec describing the actions.
    fc_layers: Number of units in each fully connected hidden layer.
    dropout_rate: Optional dropout rate applied after each hidden layer.
      Set to None (default) to disable dropout.
    name: Name prefix for the network.

  Returns:
    An ActorDistributionNetwork instance.
  """
  fc_layer_params = list(fc_layers)

  # Build preprocessing layers with optional dropout
  preprocessing_layers = None
  preprocessing_combiner = None

  if dropout_rate is not None:
    # Interleave Dense → Dropout for each hidden layer
    def _make_layers():
      layers = []
      for units in fc_layer_params:
        layers.append(tf.keras.layers.Dense(
            units,
            activation='relu',
            kernel_initializer='glorot_uniform',
        ))
        layers.append(tf.keras.layers.Dropout(rate=dropout_rate))
      return layers

    return actor_distribution_network.ActorDistributionNetwork(
        observation_spec,
        action_spec,
        preprocessing_layers=preprocessing_layers,
        preprocessing_combiner=preprocessing_combiner,
        fc_layer_params=fc_layer_params,
        dropout_layer_params=[dropout_rate] * len(fc_layer_params),
        name=name,
    )

  return actor_distribution_network.ActorDistributionNetwork(
      observation_spec,
      action_spec,
      fc_layer_params=fc_layer_params,
      name=name,
  )


def create_ppo_value_network(
    observation_spec: types.NestedTensorSpec,
    fc_layers: Sequence[int] = (256, 256),
    dropout_rate: Optional[float] = None,
    name: str = 'ppo_value',
) -> value_network.ValueNetwork:
  """Creates a value network for PPO.

  The network maps observations to a scalar state-value estimate V(s).

  Args:
    observation_spec: A nest of TensorSpec describing the observations.
    fc_layers: Number of units in each fully connected hidden layer.
    dropout_rate: Optional dropout rate applied after each hidden layer.
      Set to None (default) to disable dropout.
    name: Name prefix for the network.

  Returns:
    A ValueNetwork instance.
  """
  fc_layer_params = list(fc_layers)

  if dropout_rate is not None:
    return value_network.ValueNetwork(
        observation_spec,
        fc_layer_params=fc_layer_params,
        dropout_layer_params=[dropout_rate] * len(fc_layer_params),
        name=name,
    )

  return value_network.ValueNetwork(
      observation_spec,
      fc_layer_params=fc_layer_params,
      name=name,
  )
