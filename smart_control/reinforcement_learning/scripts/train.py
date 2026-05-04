"""Trains a reinforcement learning agent using a pre-populated replay buffer.

Supports both SAC (off-policy) and PPO (on-policy) agents with three reward
formulations: '3c' (balanced regret), 'adaptive' (time-of-day weights), and
'shaped' (potential shaping + action smoothness).

SAC uses the existing ReplayBufferManager + Learner pipeline.
PPO collects a full episode with DynamicEpisodeDriver then updates on-policy.
"""

import os

# setting this environment variable before importing tensorflow
# https://github.com/tensorflow/tensorflow/issues/63548#issuecomment-2008941537
os.environ['WRAPT_DISABLE_EXTENSIONS'] = 'true'

# pylint: disable=g-import-not-at-top, wrong-import-position
import argparse
import csv
import datetime
import logging

import tensorflow as tf
from tf_agents.drivers import dynamic_episode_driver
from tf_agents.environments import tf_py_environment
from tf_agents.metrics import py_metrics
from tf_agents.metrics import tf_metrics
from tf_agents.policies import greedy_policy
from tf_agents.policies import py_tf_eager_policy
from tf_agents.replay_buffers import tf_uniform_replay_buffer
from tf_agents.train import actor
from tf_agents.train import learner
from tf_agents.train import triggers
from tf_agents.train.utils import spec_utils

from smart_control.reinforcement_learning.agents.ppo_agent import create_ppo_agent
from smart_control.reinforcement_learning.agents.sac_agent import create_sac_agent
from smart_control.reinforcement_learning.observers.composite_observer import CompositeObserver
from smart_control.reinforcement_learning.observers.print_status_observer import PrintStatusObserver
from smart_control.reinforcement_learning.replay_buffer.replay_buffer import ReplayBufferManager
from smart_control.reinforcement_learning.utils.config import CONFIG_PATH
from smart_control.reinforcement_learning.utils.config import EXPERIMENT_RESULTS_PATH
from smart_control.reinforcement_learning.utils.environment import create_and_setup_environment

# pylint: enable=g-import-not-at-top, wrong-import-position

logging.basicConfig(
    level=logging.INFO,
    format='[%(levelname)s] [%(filename)s:%(lineno)d] [%(message)s]',
)
logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------
# Reward-formulation → gin config mapping
# -----------------------------------------------------------------------
_REWARD_GIN_CONFIGS = {
    '3c': os.path.join(
        CONFIG_PATH, 'sim_config_3c_reward.gin'
    ),
    'adaptive': os.path.join(
        CONFIG_PATH, 'sim_config_adaptive_reward.gin'
    ),
    'shaped': os.path.join(
        CONFIG_PATH, 'sim_config_shaped_reward.gin'
    ),
}

# -----------------------------------------------------------------------
# CSV metrics helper
# -----------------------------------------------------------------------

_CSV_FIELDNAMES = [
    'iteration',
    'train_step',
    'avg_return',
    'avg_episode_length',
    'avg_energy_cost',
    'avg_carbon_emitted',
    'avg_comfort_violations',
    'actor_loss',
    'critic_loss',
]


def _init_csv(path: str) -> None:
  with open(path, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=_CSV_FIELDNAMES)
    writer.writeheader()


def _append_csv(path: str, row: dict) -> None:
  with open(path, 'a', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=_CSV_FIELDNAMES)
    writer.writerow(row)


# -----------------------------------------------------------------------
# SAC training loop (unchanged from original, now a sub-function)
# -----------------------------------------------------------------------

def _train_sac(
    train_env,
    eval_env,
    train_tf_env,
    eval_tf_env,
    train_step,
    time_step_spec,
    action_spec,
    summary_dir,
    starter_buffer_path,
    train_iterations,
    collect_steps_per_iteration,
    batch_size,
    log_interval,
    eval_interval,
    num_eval_episodes,
    checkpoint_interval,
    learner_iterations,
    csv_path,
    learning_rate,
):
  """Off-policy SAC training loop."""
  logger.info('Creating SAC agent')
  agent = create_sac_agent(
      time_step_spec=time_step_spec,
      action_spec=action_spec,
      actor_learning_rate=learning_rate,
      critic_learning_rate=learning_rate,
      alpha_learning_rate=learning_rate,
  )

  collect_policy = agent.collect_policy
  eval_policy = greedy_policy.GreedyPolicy(agent.policy)

  train_metrics = [
      tf_metrics.NumberOfEpisodes(),
      tf_metrics.EnvironmentSteps(),
      tf_metrics.AverageReturnMetric(),
      tf_metrics.AverageEpisodeLengthMetric(),
  ]
  eval_metrics = [
      py_metrics.AverageReturnMetric(buffer_size=num_eval_episodes),
      py_metrics.AverageEpisodeLengthMetric(buffer_size=num_eval_episodes),
  ]

  import shutil
  rb_checkpoint_dir = os.path.join(summary_dir, 'replay_buffer')
  logger.info('Copying starter buffer from %s to %s', starter_buffer_path, rb_checkpoint_dir)
  shutil.copytree(starter_buffer_path, rb_checkpoint_dir)

  replay_manager = ReplayBufferManager(
      agent.collect_data_spec,
      50000,
      rb_checkpoint_dir,
      sequence_length=2,
  )
  replay_buffer, replay_buffer_observer = replay_manager.load_replay_buffer()
  logger.info(
      'Replay buffer: %d frames', replay_manager.num_frames()
  )

  dataset = replay_buffer.as_dataset(
      sample_batch_size=batch_size, num_steps=2, num_parallel_calls=3
  ).prefetch(3)

  print_observer = PrintStatusObserver(
      status_interval_steps=1,
      environment=train_tf_env,
      replay_buffer=replay_buffer,
  )
  eval_print_observer = PrintStatusObserver(
      status_interval_steps=1,
      environment=eval_tf_env,
      replay_buffer=replay_buffer,
  )
  collect_observers = CompositeObserver([print_observer, replay_buffer_observer])

  collect_actor = actor.Actor(
      train_env,
      py_tf_eager_policy.PyTFEagerPolicy(collect_policy),
      train_step,
      steps_per_run=collect_steps_per_iteration,
      metrics=actor.collect_metrics(1),
      observers=[collect_observers],
      summary_dir=os.path.join(summary_dir, 'collect'),
      summary_interval=1,
  )
  eval_actor = actor.Actor(
      eval_env,
      py_tf_eager_policy.PyTFEagerPolicy(eval_policy),
      train_step,
      episodes_per_run=num_eval_episodes,
      metrics=eval_metrics,
      observers=[eval_print_observer],
      summary_dir=os.path.join(summary_dir, 'eval'),
      summary_interval=1,
  )
  agent_learner = learner.Learner(
      root_dir=summary_dir,
      train_step=train_step,
      agent=agent,
      experience_dataset_fn=lambda: dataset,
      summary_interval=1,
      triggers=[
          triggers.PolicySavedModelTrigger(
              os.path.join(summary_dir, 'policies'),
              agent,
              train_step,
              interval=eval_interval,
          ),
          triggers.StepPerSecondLogTrigger(train_step, interval=log_interval),
      ],
  )

  for m in train_metrics:
    m.reset()

  current_actor_loss = ''
  current_critic_loss = ''

  for i in range(train_iterations):
    current_step = train_step.numpy()

    if i % eval_interval == 0:
      logger.info('Evaluating at iteration %d (step %d)', i, current_step)
      # Reset py_metrics before each eval to clear previous episode data
      for m in eval_actor.metrics:
        m.reset()
      eval_actor.run()
      # Read results from the actor's own metric objects
      avg_return = float(eval_actor.metrics[0].result())
      avg_ep_len = float(eval_actor.metrics[1].result())
      logger.info(
          'Eval [iter=%d] AverageReturn=%.4f EpisodeLength=%.1f',
          i, avg_return, avg_ep_len,
      )
      with eval_actor.summary_writer.as_default():
        tf.summary.scalar('AverageReturn', avg_return, step=current_step)
        tf.summary.scalar('AverageEpisodeLength', avg_ep_len, step=current_step)
        eval_actor.summary_writer.flush()

      _append_csv(csv_path, {
          'iteration': i,
          'train_step': current_step,
          'avg_return': avg_return,
          'avg_episode_length': avg_ep_len,
          'avg_energy_cost': '',
          'avg_carbon_emitted': '',
          'avg_comfort_violations': '',
          'actor_loss': current_actor_loss,
          'critic_loss': current_critic_loss,
      })

    collect_actor.run()
    with collect_actor.summary_writer.as_default():
      for m in train_metrics:
        tf.summary.scalar(m.name, m.result(), step=current_step)
      collect_actor.summary_writer.flush()

    loss_info = agent_learner.run(iterations=learner_iterations)
    if loss_info.extra:
      current_actor_loss = float(loss_info.extra.actor_loss)
      current_critic_loss = float(loss_info.extra.critic_loss)

    if i % checkpoint_interval == 0:
      replay_manager.save()

    train_step.assign_add(1)

  replay_manager.save()
  eval_actor.run()
  with eval_actor.summary_writer.as_default():
    current_step = train_step.numpy()
    for m in eval_metrics:
      tf.summary.scalar(m.name, m.result(), step=current_step)
      logger.info('Final Eval %s: %s', m.name, m.result())
    eval_actor.summary_writer.flush()

  logger.info('SAC training complete. Results in %s', summary_dir)
  return agent


# -----------------------------------------------------------------------
# PPO training loop (on-policy episode driver)
# -----------------------------------------------------------------------

def _train_ppo(
    train_env,
    eval_env,
    train_tf_env,
    eval_tf_env,
    train_step,
    time_step_spec,
    action_spec,
    summary_dir,
    train_iterations,
    num_eval_episodes,
    eval_interval,
    log_interval,
    csv_path,
    learning_rate,
    batch_size: int = 1024,
):
  """On-policy PPO training loop using DynamicEpisodeDriver."""
  logger.info('Creating PPO agent')
  agent = create_ppo_agent(
      time_step_spec=time_step_spec,
      action_spec=action_spec,
      learning_rate=learning_rate,
  )

  collect_policy = agent.collect_policy
  eval_policy = greedy_policy.GreedyPolicy(agent.policy)

  # PPO uses a finite-horizon replay buffer that is cleared each iteration.
  # Capacity = batch_size (one iteration worth of data).
  replay_buffer = tf_uniform_replay_buffer.TFUniformReplayBuffer(
      data_spec=agent.collect_data_spec,
      batch_size=train_tf_env.batch_size,
      max_length=batch_size,
  )

  # Collect one full episode per training iteration.
  collect_driver = dynamic_episode_driver.DynamicEpisodeDriver(
      train_tf_env,
      py_tf_eager_policy.PyTFEagerPolicy(
          collect_policy, use_tf_function=True
      ),
      observers=[replay_buffer.add_batch],
      num_episodes=1,
  )

  eval_metrics = [
      tf_metrics.AverageReturnMetric(buffer_size=num_eval_episodes),
      tf_metrics.AverageEpisodeLengthMetric(buffer_size=num_eval_episodes),
  ]

  train_summary_writer = tf.summary.create_file_writer(
      os.path.join(summary_dir, 'train')
  )
  eval_summary_writer = tf.summary.create_file_writer(
      os.path.join(summary_dir, 'eval')
  )

  # Policy checkpoint trigger
  policy_saver = triggers.PolicySavedModelTrigger(
      os.path.join(summary_dir, 'policies'),
      agent,
      train_step,
      interval=eval_interval,
  )

  logger.info('Starting PPO training for %d iterations', train_iterations)

  current_actor_loss = ''
  current_critic_loss = ''

  for i in range(train_iterations):
    current_step = train_step.numpy()

    # ---- Evaluation ----
    if i % eval_interval == 0:
      logger.info('PPO eval at iteration %d (step %d)', i, current_step)
      eval_driver = dynamic_episode_driver.DynamicEpisodeDriver(
          eval_tf_env,
          py_tf_eager_policy.PyTFEagerPolicy(eval_policy, use_tf_function=True),
          observers=eval_metrics,
          num_episodes=num_eval_episodes,
      )
      for m in eval_metrics:
        m.reset()
      eval_driver.run()

      avg_return = float(eval_metrics[0].result())
      avg_ep_len = float(eval_metrics[1].result())
      with eval_summary_writer.as_default():
        tf.summary.scalar('AverageReturn', avg_return, step=current_step)
        tf.summary.scalar('AverageEpisodeLength', avg_ep_len, step=current_step)
        eval_summary_writer.flush()

      logger.info(
          'Eval iteration=%d  avg_return=%.4f  avg_ep_len=%.1f',
          i, avg_return, avg_ep_len,
      )
      _append_csv(csv_path, {
          'iteration': i,
          'train_step': current_step,
          'avg_return': avg_return,
          'avg_episode_length': avg_ep_len,
          'avg_energy_cost': '',
          'avg_carbon_emitted': '',
          'avg_comfort_violations': '',
          'actor_loss': current_actor_loss,
          'critic_loss': current_critic_loss,
      })
      policy_saver(train_step)

    # ---- Collect ----
    replay_buffer.clear()
    collect_driver.run()

    # ---- Update ----
    trajectories = replay_buffer.gather_all()
    train_loss = agent.train(experience=trajectories)
    if train_loss.extra:
      current_actor_loss = float(train_loss.extra.policy_gradient_loss)
      current_critic_loss = float(train_loss.extra.value_estimation_loss)

    if i % log_interval == 0:
      with train_summary_writer.as_default():
        tf.summary.scalar('train_loss', train_loss.loss, step=current_step)
        train_summary_writer.flush()
      logger.info(
          'PPO iteration=%d  step=%d  loss=%.4f',
          i, current_step, float(train_loss.loss),
      )

    train_step.assign_add(1)

  logger.info('PPO training complete. Results in %s', summary_dir)
  return agent


# -----------------------------------------------------------------------
# Public entry point
# -----------------------------------------------------------------------

def train_agent(
    experiment_name,
    agent_type='sac',
    reward_formulation='3c',
    starter_buffer_path=None,
    train_iterations=100000,
    collect_steps_per_iteration=1,
    batch_size=256,
    log_interval=100,
    eval_interval=1000,
    num_eval_episodes=5,
    checkpoint_interval=1000,
    learner_iterations=200,
    learning_rate=3e-4,
):
  """Trains a reinforcement learning agent.

  Args:
    experiment_name: Unique name for this run (used to name the results dir).
    agent_type: 'sac' or 'ppo'.
    reward_formulation: '3c', 'adaptive', or 'shaped'.
    starter_buffer_path: Path to a pre-populated replay buffer (SAC only).
    train_iterations: Number of outer training iterations.
    collect_steps_per_iteration: Collection steps per iteration (SAC only).
    batch_size: Gradient batch size (SAC) / rollout buffer size (PPO).
    log_interval: Interval for TensorBoard logging.
    eval_interval: Interval for evaluation.
    num_eval_episodes: Episodes used for evaluation.
    checkpoint_interval: Interval for replay-buffer checkpointing (SAC only).
    learner_iterations: Gradient updates per iteration (SAC only).
    learning_rate: Learning rate for the agent.

  Returns:
    The trained agent.
  """
  agent_type = agent_type.lower()
  reward_formulation = reward_formulation.lower()

  if agent_type not in ('sac', 'ppo'):
    raise ValueError(f"agent_type must be 'sac' or 'ppo', got: {agent_type}")
  if reward_formulation not in _REWARD_GIN_CONFIGS:
    raise ValueError(
        f"reward_formulation must be one of {list(_REWARD_GIN_CONFIGS)}, "
        f"got: {reward_formulation}"
    )
  if agent_type == 'sac' and starter_buffer_path is None:
    raise ValueError('starter_buffer_path is required for SAC training.')

  gin_config = _REWARD_GIN_CONFIGS[reward_formulation]
  logger.info(
      'Agent: %s | Reward: %s | Gin config: %s',
      agent_type, reward_formulation, gin_config,
  )

  current_time = datetime.datetime.now().strftime('%Y_%m_%d-%H:%M:%S')
  summary_dir = os.path.join(
      EXPERIMENT_RESULTS_PATH,
      f'{experiment_name}_{agent_type}_{reward_formulation}_{current_time}',
  )
  logger.info('Results dir: %s', summary_dir)

  try:
    os.makedirs(summary_dir, exist_ok=False)
  except FileExistsError as err:
    raise FileExistsError(
        f'Directory {summary_dir} already exists.'
    ) from err

  csv_path = os.path.join(summary_dir, 'metrics.csv')
  _init_csv(csv_path)

  logger.info('Creating environments from %s', gin_config)
  train_env = create_and_setup_environment(
      gin_config, metrics_path=os.path.join(summary_dir, 'metrics')
  )
  eval_env = create_and_setup_environment(gin_config, metrics_path=None)

  train_tf_env = tf_py_environment.TFPyEnvironment(train_env)
  eval_tf_env = tf_py_environment.TFPyEnvironment(eval_env)

  train_step = tf.Variable(0, trainable=False, dtype=tf.int64)
  _, action_spec, time_step_spec = spec_utils.get_tensor_specs(train_tf_env)

  if agent_type == 'sac':
    return _train_sac(
        train_env=train_env,
        eval_env=eval_env,
        train_tf_env=train_tf_env,
        eval_tf_env=eval_tf_env,
        train_step=train_step,
        time_step_spec=time_step_spec,
        action_spec=action_spec,
        summary_dir=summary_dir,
        starter_buffer_path=starter_buffer_path,
        train_iterations=train_iterations,
        collect_steps_per_iteration=collect_steps_per_iteration,
        batch_size=batch_size,
        log_interval=log_interval,
        eval_interval=eval_interval,
        num_eval_episodes=num_eval_episodes,
        checkpoint_interval=checkpoint_interval,
        learner_iterations=learner_iterations,
        csv_path=csv_path,
        learning_rate=learning_rate,
    )
  else:
    return _train_ppo(
        train_env=train_env,
        eval_env=eval_env,
        train_tf_env=train_tf_env,
        eval_tf_env=eval_tf_env,
        train_step=train_step,
        time_step_spec=time_step_spec,
        action_spec=action_spec,
        summary_dir=summary_dir,
        train_iterations=train_iterations,
        num_eval_episodes=num_eval_episodes,
        eval_interval=eval_interval,
        log_interval=log_interval,
        csv_path=csv_path,
        learning_rate=learning_rate,
        batch_size=batch_size,
    )


# -----------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------

if __name__ == '__main__':
  parser = argparse.ArgumentParser(
      description='Train a DRL HVAC controller (SAC or PPO).'
  )
  parser.add_argument(
      '--experiment-name', type=str, required=True,
      help='Unique experiment name (used for result directory).',
  )
  parser.add_argument(
      '--agent-type', type=str, default='sac', choices=['sac', 'ppo'],
      help='Agent algorithm: sac or ppo.',
  )
  parser.add_argument(
      '--reward-formulation', type=str, default='3c',
      choices=['3c', 'adaptive', 'shaped'],
      help='Reward formulation: 3c (balanced), adaptive (time-of-day), or shaped.',
  )
  parser.add_argument(
      '--starter-buffer-path', type=str, default=None,
      help='Path to starter replay buffer (required for SAC).',
  )
  parser.add_argument(
      '--train-iterations', type=int, default=100,
      help='Number of outer training iterations.',
  )
  parser.add_argument(
      '--collect-steps-per-training-iteration', type=int, default=50,
      help='Collection steps per iteration (SAC only).',
  )
  parser.add_argument(
      '--batch-size', type=int, default=256,
      help='Gradient batch size (SAC) / rollout buffer size (PPO).',
  )
  parser.add_argument(
      '--eval-interval', type=int, default=10,
      help='Evaluation frequency (in iterations).',
  )
  parser.add_argument(
      '--num-eval-episodes', type=int, default=5,
      help='Number of evaluation episodes.',
  )
  parser.add_argument(
      '--log-interval', type=int, default=1,
      help='Logging frequency (in iterations).',
  )
  parser.add_argument(
      '--checkpoint-interval', type=int, default=10,
      help='Replay-buffer checkpoint frequency (SAC only).',
  )
  parser.add_argument(
      '--learner-iterations', type=int, default=500,
      help='Gradient updates per iteration (SAC only).',
  )
  parser.add_argument(
      '--learning-rate', type=float, default=3e-4,
      help='Learning rate for agent networks.',
  )

  args = parser.parse_args()
  train_agent(
      experiment_name=args.experiment_name,
      agent_type=args.agent_type,
      reward_formulation=args.reward_formulation,
      starter_buffer_path=args.starter_buffer_path,
      train_iterations=args.train_iterations,
      collect_steps_per_iteration=args.collect_steps_per_training_iteration,
      batch_size=args.batch_size,
      eval_interval=args.eval_interval,
      num_eval_episodes=args.num_eval_episodes,
      log_interval=args.log_interval,
      checkpoint_interval=args.checkpoint_interval,
      learner_iterations=args.learner_iterations,
  )
