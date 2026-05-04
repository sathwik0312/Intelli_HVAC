"""Mac-compatible replay buffer using TFUniformReplayBuffer.

On Mac, the dm-reverb package (reverb) is broken / unavailable (see:
https://github.com/google/sbsim/issues/102).

This module provides a `ReplayBufferManager` with the same public API as the
Reverb-based version but backed by `tf_agents.replay_buffers.TFUniformReplayBuffer`
and plain TensorFlow checkpoint files.  It is fully usable on Mac and Linux.

Only the on-disk checkpoint format differs from the Reverb version; all
training/collection code that calls create_replay_buffer(), load_replay_buffer(),
as_dataset(), and num_frames() works identically.
"""

import logging
import os
from typing import Optional, Tuple

import tensorflow as tf
from tf_agents.replay_buffers import tf_uniform_replay_buffer

logger = logging.getLogger(__name__)

_CKPT_PREFIX = 'rb_checkpoint'


class _UniformObserver:
  """Trajectory observer that adds to a TFUniformReplayBuffer.

  TFUniformReplayBuffer.add_batch() requires every tensor to carry a leading
  batch dimension (because the buffer was created with batch_size=1).
  Actors in tf-agents emit *unbatched* trajectories, so we expand dims here.
  """

  def __init__(self, replay_buffer: tf_uniform_replay_buffer.TFUniformReplayBuffer):
    self._rb = replay_buffer

  def __call__(self, trajectory):
    # Expand the outermost dimension: (features,) → (1, features,)
    batched = tf.nest.map_structure(
        lambda t: tf.expand_dims(t, axis=0), trajectory
    )
    self._rb.add_batch(batched)

  # SAC train.py may call .py_client.checkpoint() on the buffer object.
  # We expose a thin shim so the training loop doesn't need changes.
  @property
  def py_client(self):
    return self

  def checkpoint(self):
    pass  # Checkpointing is handled by ReplayBufferManager.save() explicitly.


class ReplayBufferManager:
  """Drop-in replacement for the Reverb-based ReplayBufferManager.

  Uses TFUniformReplayBuffer (pure TF, no Reverb dependency) for Mac
  compatibility.  On-disk checkpoints use tf.train.Checkpoint.

  Public API is identical to the Reverb version:
    - create_replay_buffer() → (replay_buffer, observer)
    - load_replay_buffer()   → (replay_buffer, observer)
    - num_frames()           → int
    - clear()
    - close()
  """

  def __init__(
      self,
      data_spec,
      capacity: int,
      checkpoint_dir: str,
      sequence_length: int = 2,
  ):
    self.data_spec = data_spec
    self.capacity = capacity
    self.checkpoint_dir = checkpoint_dir
    self.sequence_length = sequence_length
    self._is_initialized = False
    self.replay_buffer: Optional[tf_uniform_replay_buffer.TFUniformReplayBuffer] = None
    self._observer: Optional[_UniformObserver] = None
    self._ckpt: Optional[tf.train.Checkpoint] = None
    self._ckpt_manager: Optional[tf.train.CheckpointManager] = None

  # ------------------------------------------------------------------
  # Private helpers
  # ------------------------------------------------------------------

  def _build_buffer(self) -> tf_uniform_replay_buffer.TFUniformReplayBuffer:
    return tf_uniform_replay_buffer.TFUniformReplayBuffer(
        data_spec=self.data_spec,
        batch_size=1,
        max_length=self.capacity,
    )

  def _setup_checkpoint(
      self, replay_buffer: tf_uniform_replay_buffer.TFUniformReplayBuffer
  ) -> None:
    os.makedirs(self.checkpoint_dir, exist_ok=True)
    self._ckpt = tf.train.Checkpoint(replay_buffer=replay_buffer)
    self._ckpt_manager = tf.train.CheckpointManager(
        self._ckpt,
        directory=self.checkpoint_dir,
        max_to_keep=3,
    )

  # ------------------------------------------------------------------
  # Public API
  # ------------------------------------------------------------------

  def create_replay_buffer(
      self,
  ) -> Tuple[tf_uniform_replay_buffer.TFUniformReplayBuffer, _UniformObserver]:
    """Create a fresh replay buffer and set up checkpointing."""
    rb = self._build_buffer()
    self._setup_checkpoint(rb)
    observer = _UniformObserver(rb)
    self.replay_buffer = rb
    self._observer = observer
    self._is_initialized = True
    logger.info(
        'Created TFUniformReplayBuffer (capacity=%d) at %s',
        self.capacity, self.checkpoint_dir,
    )
    return rb, observer

  def load_replay_buffer(
      self,
  ) -> Tuple[tf_uniform_replay_buffer.TFUniformReplayBuffer, _UniformObserver]:
    """Load a replay buffer from a checkpoint directory.

    If no checkpoint exists, starts with an empty buffer (matching behaviour
    of the Reverb version when the checkpoint directory is new).
    """
    rb = self._build_buffer()
    self._setup_checkpoint(rb)

    latest = self._ckpt_manager.latest_checkpoint
    if latest:
      self._ckpt.restore(latest).expect_partial()
      logger.info('Restored replay buffer checkpoint from %s', latest)
    else:
      logger.info(
          'No checkpoint found at %s — starting with empty buffer.',
          self.checkpoint_dir,
      )

    observer = _UniformObserver(rb)
    self.replay_buffer = rb
    self._observer = observer
    self._is_initialized = True
    return rb, observer

  def get_replay_buffer_and_observer(
      self,
  ) -> Tuple[tf_uniform_replay_buffer.TFUniformReplayBuffer, _UniformObserver]:
    """Return the buffer and observer, creating them if needed."""
    if not self._is_initialized:
      return self.create_replay_buffer()
    return self.replay_buffer, self._observer

  def get_dataset(
      self, batch_size: int = 64, num_steps: Optional[int] = None
  ) -> tf.data.Dataset:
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

  def num_frames(self) -> int:
    if not self._is_initialized:
      return 0
    return int(self.replay_buffer.num_frames())

  def save(self) -> None:
    """Persist the current buffer state to disk."""
    if self._ckpt_manager is not None:
      path = self._ckpt_manager.save()
      logger.info('Replay buffer checkpoint saved to %s', path)

  def clear(self) -> None:
    """Discard all data and recreate an empty buffer."""
    if not self._is_initialized:
      return
    self.create_replay_buffer()
    logger.info('Replay buffer cleared and recreated.')

  def close(self) -> None:
    """No-op for API compatibility (Reverb needs to stop its server)."""
    self._is_initialized = False
    logger.info('ReplayBufferManager closed.')
