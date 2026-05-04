"""Evaluation harness for trained DRL HVAC controllers.

Loads a saved policy checkpoint, runs N evaluation episodes, and writes a
structured JSON report comparing:
  - The trained agent (SAC or PPO with any reward formulation)
  - The rule-based schedule baseline (SchedulePolicy)

Usage
-----
python -m smart_control.reinforcement_learning.scripts.evaluate \\
    --policy-dir  <path>/policies/greedy \\
    --agent-type  sac \\
    --reward-formulation 3c \\
    --num-eval-episodes 20 \\
    --output-report results/sac_3c_eval.json
"""

import json
import logging
import os
import time

os.environ['WRAPT_DISABLE_EXTENSIONS'] = 'true'  # noqa: E402

# pylint: disable=g-import-not-at-top, wrong-import-position
import argparse

import numpy as np
import tensorflow as tf
from tf_agents.environments import tf_py_environment
from tf_agents.policies import policy_saver
from tf_agents.policies import py_tf_eager_policy
from tf_agents.train.utils import spec_utils

from smart_control.reinforcement_learning.policies.schedule_policy import SchedulePolicy
from smart_control.reinforcement_learning.utils.config import CONFIG_PATH
from smart_control.reinforcement_learning.utils.environment import create_and_setup_environment

# pylint: enable=g-import-not-at-top, wrong-import-position

logging.basicConfig(
    level=logging.INFO,
    format='[%(levelname)s] [%(filename)s:%(lineno)d] [%(message)s]',
)
logger = logging.getLogger(__name__)

_REWARD_GIN_CONFIGS = {
    '3c': os.path.join(CONFIG_PATH, 'sim_config_3c_reward.gin'),
    'adaptive': os.path.join(CONFIG_PATH, 'sim_config_adaptive_reward.gin'),
    'shaped': os.path.join(CONFIG_PATH, 'sim_config_shaped_reward.gin'),
}


# -----------------------------------------------------------------------
# Episode runner
# -----------------------------------------------------------------------

def _run_episode(env, policy, use_tf_policy: bool = True):
  """Runs one episode and returns a dict of scalar metrics.

  Args:
    env: A PyEnvironment (not TF-wrapped) if use_tf_policy=False, or a
      TFPyEnvironment if use_tf_policy=True.
    policy: A tf_agents policy (TF or py).
    use_tf_policy: Whether to call policy.action() in TF mode.

  Returns:
    Dict with keys: episode_return, episode_length, energy_cost,
    carbon_emitted, comfort_violations, wall_time_sec.
  """
  t0 = time.time()
  time_step = env.reset()
  episode_return = 0.0
  episode_length = 0
  energy_cost_sum = 0.0
  carbon_sum = 0.0
  comfort_violations = 0

  while not time_step.is_last():
    action_step = policy.action(time_step)
    time_step = env.step(action_step.action)
    reward = float(np.squeeze(time_step.reward.numpy()))
    episode_return += reward
    episode_length += 1

    # Try to extract structured metrics from the environment's last response.
    # The SmartBuildings environment stores them on the underlying PyEnv.
    try:
      py_env = env.pyenv.envs[0] if hasattr(env, 'pyenv') else env
      last_response = getattr(py_env, '_last_reward_response', None)
      if last_response is not None:
        energy_cost_sum += (
            last_response.electricity_energy_cost
            + last_response.natural_gas_energy_cost
        )
        carbon_sum += last_response.carbon_emitted
        # Comfort violation: any zone temperature outside setpoints
        reward_info = getattr(py_env, '_last_reward_info', None)
        if reward_info is not None:
          for zid in reward_info.zone_reward_infos:
            z = reward_info.zone_reward_infos[zid]
            if (
                z.zone_air_temperature < z.heating_setpoint_temperature
                or z.zone_air_temperature > z.cooling_setpoint_temperature
            ):
              comfort_violations += 1
    except Exception:  # pylint: disable=broad-except
      pass  # Metrics not available; skip gracefully

  wall_time = time.time() - t0
  return {
      'episode_return': episode_return,
      'episode_length': episode_length,
      'energy_cost': energy_cost_sum,
      'carbon_emitted': carbon_sum,
      'comfort_violations': comfort_violations,
      'wall_time_sec': wall_time,
  }


def _aggregate(episode_results: list) -> dict:
  """Computes mean ± std across episodes."""
  keys = ['episode_return', 'episode_length', 'energy_cost',
          'carbon_emitted', 'comfort_violations', 'wall_time_sec']
  out = {}
  for k in keys:
    vals = [r[k] for r in episode_results]
    out[f'avg_{k}'] = float(np.mean(vals))
    out[f'std_{k}'] = float(np.std(vals))
  return out


# -----------------------------------------------------------------------
# Main evaluation function
# -----------------------------------------------------------------------

def evaluate(
    policy_dir: str,
    agent_type: str,
    reward_formulation: str,
    num_eval_episodes: int = 20,
    output_report: str = 'eval_report.json',
):
  """Evaluates a trained policy and writes a JSON report.

  Args:
    policy_dir: Directory containing the saved policy (SavedModel format).
    agent_type: 'sac' or 'ppo'.
    reward_formulation: '3c', 'adaptive', or 'shaped'.
    num_eval_episodes: Number of evaluation episodes to run.
    output_report: Path to write the JSON report.
  """
  gin_config = _REWARD_GIN_CONFIGS[reward_formulation]
  logger.info('Loading eval environment from %s', gin_config)

  eval_env = create_and_setup_environment(gin_config, metrics_path=None)
  eval_tf_env = tf_py_environment.TFPyEnvironment(eval_env)

  # ---- Load trained policy ----
  logger.info('Loading saved policy from %s', policy_dir)
  saved_policy = tf.saved_model.load(policy_dir)

  # ---- Run trained agent episodes ----
  logger.info(
      'Running %d eval episodes with trained %s agent', num_eval_episodes, agent_type
  )
  agent_results = []
  for ep in range(num_eval_episodes):
    result = _run_episode(eval_tf_env, saved_policy, use_tf_policy=True)
    logger.info(
        'Episode %d/%d  return=%.4f  energy=%.2f  carbon=%.2f',
        ep + 1, num_eval_episodes,
        result['episode_return'], result['energy_cost'], result['carbon_emitted'],
    )
    agent_results.append(result)

  agent_summary = _aggregate(agent_results)

  # ---- Run rule-based baseline ----
  logger.info('Running rule-based SchedulePolicy baseline')
  _, action_spec, time_step_spec = spec_utils.get_tensor_specs(eval_tf_env)

  baseline_env = create_and_setup_environment(gin_config, metrics_path=None)
  baseline_tf_env = tf_py_environment.TFPyEnvironment(baseline_env)

  schedule_policy = SchedulePolicy(
      time_step_spec=time_step_spec,
      action_spec=action_spec,
  )
  baseline_results = []
  for ep in range(num_eval_episodes):
    result = _run_episode(baseline_tf_env, schedule_policy, use_tf_policy=True)
    logger.info(
        'Baseline ep %d/%d  return=%.4f  energy=%.2f  carbon=%.2f',
        ep + 1, num_eval_episodes,
        result['episode_return'], result['energy_cost'], result['carbon_emitted'],
    )
    baseline_results.append(result)

  baseline_summary = _aggregate(baseline_results)

  # ---- Improvement metrics ----
  avg_agent_return = agent_summary['avg_episode_return']
  avg_base_return = baseline_summary['avg_episode_return']
  improvement_pct = (
      (avg_agent_return - avg_base_return) / max(abs(avg_base_return), 1e-8)
  ) * 100.0

  # ---- Compile report ----
  report = {
      'meta': {
          'agent_type': agent_type,
          'reward_formulation': reward_formulation,
          'policy_dir': policy_dir,
          'num_eval_episodes': num_eval_episodes,
          'gin_config': gin_config,
      },
      'trained_agent': agent_summary,
      'rule_based_baseline': baseline_summary,
      'improvement': {
          'avg_return_improvement_pct': improvement_pct,
          'avg_energy_cost_reduction': (
              baseline_summary['avg_energy_cost']
              - agent_summary['avg_energy_cost']
          ),
          'avg_carbon_reduction': (
              baseline_summary['avg_carbon_emitted']
              - agent_summary['avg_carbon_emitted']
          ),
          'avg_comfort_violation_reduction': (
              baseline_summary['avg_comfort_violations']
              - agent_summary['avg_comfort_violations']
          ),
      },
      'per_episode': {
          'agent': agent_results,
          'baseline': baseline_results,
      },
  }

  os.makedirs(os.path.dirname(os.path.abspath(output_report)), exist_ok=True)
  with open(output_report, 'w') as f:
    json.dump(report, f, indent=2)

  logger.info('Evaluation report written to %s', output_report)
  logger.info(
      'Summary: agent avg_return=%.4f  baseline avg_return=%.4f  improvement=%.1f%%',
      avg_agent_return, avg_base_return, improvement_pct,
  )
  return report


# -----------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------

if __name__ == '__main__':
  parser = argparse.ArgumentParser(
      description='Evaluate a trained DRL HVAC policy against the rule-based baseline.'
  )
  parser.add_argument(
      '--policy-dir', type=str, required=True,
      help='Path to the saved policy directory (SavedModel format).',
  )
  parser.add_argument(
      '--agent-type', type=str, required=True, choices=['sac', 'ppo'],
      help='Agent type.',
  )
  parser.add_argument(
      '--reward-formulation', type=str, required=True,
      choices=['3c', 'adaptive', 'shaped'],
      help='Reward formulation used during training.',
  )
  parser.add_argument(
      '--num-eval-episodes', type=int, default=20,
      help='Number of evaluation episodes.',
  )
  parser.add_argument(
      '--output-report', type=str, default='eval_report.json',
      help='Path to write the JSON evaluation report.',
  )

  args = parser.parse_args()
  evaluate(
      policy_dir=args.policy_dir,
      agent_type=args.agent_type,
      reward_formulation=args.reward_formulation,
      num_eval_episodes=args.num_eval_episodes,
      output_report=args.output_report,
  )
