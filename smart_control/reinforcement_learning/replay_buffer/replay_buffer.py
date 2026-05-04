"""Reinforcement learning replay buffers.

Attempts to import the Reverb-backed ReplayBufferManager.  On Mac, the
`reverb` C extension is typically unavailable (dm-reverb-macos ships no
Python module — see https://github.com/google/sbsim/issues/102).

When reverb is not importable we transparently fall back to
`replay_buffer_mac.ReplayBufferManager`, which uses TFUniformReplayBuffer
and tf.train.Checkpoint.  The public API is identical.
"""

import logging

logger = logging.getLogger(__name__)

try:
  import reverb  # noqa: F401 (import checked, not used directly here)
  import tensorflow as tf
  from tf_agents.replay_buffers import reverb_replay_buffer
  from tf_agents.replay_buffers import reverb_utils

  class ReplayBufferManager:
    """Reverb-backed replay buffer manager (Linux / systems with reverb)."""

    def __init__(self, data_spec, capacity, checkpoint_dir, sequence_length=2):
      self.data_spec = data_spec
      self.capacity = capacity
      self.checkpoint_dir = checkpoint_dir
      self.sequence_length = sequence_length
      self.table_name = 'uniform_table'
      self._is_initialized = False
      self.server = None
      self.replay_buffer = None
      self.observer = None

    def create_replay_buffer(self):
      """Create the replay buffer."""
      table = reverb.Table(
          self.table_name,
          max_size=self.capacity,
          sampler=reverb.selectors.Uniform(),
          remover=reverb.selectors.Fifo(),
          rate_limiter=reverb.rate_limiters.MinSize(1),
      )
      reverb_checkpointer = reverb.platform.checkpointers_lib.DefaultCheckpointer(
          path=self.checkpoint_dir
      )
      reverb_server = reverb.Server(
          [table], port=None, checkpointer=reverb_checkpointer
      )
      replay_buffer = reverb_replay_buffer.ReverbReplayBuffer(
          self.data_spec,
          sequence_length=self.sequence_length,
          table_name=self.table_name,
          local_server=reverb_server,
      )
      observer = reverb_utils.ReverbAddTrajectoryObserver(
          replay_buffer.py_client,
          self.table_name,
          sequence_length=self.sequence_length,
          stride_length=1,
      )
      self.server = reverb_server
      self.replay_buffer = replay_buffer
      self.observer = observer
      self._is_initialized = True
      return replay_buffer, observer

    def load_replay_buffer(self):
      """Load an existing replay buffer from a saved checkpoint."""
      table = reverb.Table(
          self.table_name,
          max_size=self.capacity,
          sampler=reverb.selectors.Uniform(),
          remover=reverb.selectors.Fifo(),
          rate_limiter=reverb.rate_limiters.MinSize(1),
      )
      reverb_checkpointer = reverb.platform.checkpointers_lib.DefaultCheckpointer(
          path=self.checkpoint_dir
      )
      reverb_server = reverb.Server(
          [table], port=None, checkpointer=reverb_checkpointer
      )
      replay_buffer = reverb_replay_buffer.ReverbReplayBuffer(
          self.data_spec,
          sequence_length=self.sequence_length,
          table_name=self.table_name,
          local_server=reverb_server,
      )
      observer = reverb_utils.ReverbAddTrajectoryObserver(
          replay_buffer.py_client,
          self.table_name,
          sequence_length=self.sequence_length,
          stride_length=1,
      )
      self.server = reverb_server
      self.replay_buffer = replay_buffer
      self.observer = observer
      self._is_initialized = True
      logging.info('Replay buffer loaded from checkpoint')
      return replay_buffer, observer

    def get_replay_buffer_and_observer(self):
      if not self._is_initialized:
        return self.create_replay_buffer()
      return self.replay_buffer, self.observer

    def get_dataset(self, batch_size=64, num_steps=None):
      if not self._is_initialized:
        raise RuntimeError(
            'Replay buffer not initialized. Call create_replay_buffer or '
            'load_replay_buffer first.'
        )
      if num_steps is None:
        num_steps = self.sequence_length
      return self.replay_buffer.as_dataset(
          sample_batch_size=batch_size, num_steps=num_steps
      )

    def num_frames(self):
      if not self._is_initialized:
        return 0
      return self.replay_buffer.num_frames()

    def clear(self):
      if not self._is_initialized:
        return
      self.server.stop()
      self.create_replay_buffer()
      logging.info('Replay buffer cleared and recreated')

    def save(self):
      pass  # Reverb checkpoints via py_client.checkpoint()

    def close(self):
      if self._is_initialized and self.server:
        self.server.stop()
        self._is_initialized = False
        logging.info('Replay buffer server stopped')

  logger.info('Using Reverb-backed ReplayBufferManager.')

except ModuleNotFoundError:
  # reverb is not available (Mac with dm-reverb-macos stub).
  # Fall back to the TFUniformReplayBuffer implementation.
  logger.warning(
      'reverb module not found — falling back to TFUniformReplayBuffer '
      '(Mac-compatible). SAC training will work but uses a different '
      'on-disk format. See https://github.com/google/sbsim/issues/102'
  )
  from smart_control.reinforcement_learning.replay_buffer.replay_buffer_mac import (
      ReplayBufferManager,
  )

__all__ = ['ReplayBufferManager']
