"""64-step incremental controller; each acoustic candidate resets the physics."""
import gymnasium as gym
import numpy as np
from .issue29_data import (LOW, DELTA, HORIZON, high, from_normalized,
                           initial_pool, target_audio, array_sha)


class NativeRenderer:
    def __init__(self):
        from .model import BirdModel
        self.model = BirdModel('A')
        self.target = target_audio()
        self.scale = max(float(np.max(abs(self.target))), 1e-8)
        self.sounds = self.blocks = self.completed_blocks = self.failures = 0

    def __call__(self, theta):
        from .model_env import AudioDecimator
        from .acoustics import distance
        from .issue27_native import snapshot
        # No Target parameters are consulted. Right controls are protocol constants.
        controls = np.array([theta[0], 3.5e7, theta[1], theta[2], 49000.])
        self.model.reset(controls)  # state and complete delay history are zero
        snapshot(self.model, expect_B=False, reset=True)
        decimator = AudioDecimator()
        chunks = []
        failed = False
        for _ in range(20):
            self.blocks += 1
            try:
                wave = decimator.process(self.model.advance(.01))
                if not np.isfinite(wave).all():
                    raise FloatingPointError('Nonfinite filtered output')
            except FloatingPointError:
                self.failures += 1
                failed = True
                break
            self.completed_blocks += 1
            chunks.append(wave)
        if failed:
            chunks.extend([np.zeros(500)] * (20 - len(chunks)))
        audio = np.concatenate(chunks)
        comp = distance(self.target, audio, 50000, scale=self.scale)
        spec, env = float(comp['log_spectral']), float(comp['envelope'])
        if not np.isfinite([spec, env]).all():
            raise FloatingPointError('No rescue for nonfinite acoustic observations')
        # Identical failed-candidate sentinel and padding as SumOneEnv.
        J, E = (1e6, 1e6) if failed else (.75 * spec + .25 * env, spec + env)
        self.sounds += 1
        return dict(E_spec=spec, E_env=env, E_total=E, J=J, failed=failed,
                    generated_silent=bool(comp['generated_silent']),
                    voiced=bool(np.std(audio[-1000:]) / self.scale > .05) and not failed,
                    late_ac_ratio=float(np.std(audio[-1000:]) / self.scale),
                    audio=audio)

    def accounting(self):
        return dict(sounds=self.sounds, native_blocks_attempted=self.blocks,
                    native_blocks_completed=self.completed_blocks,
                    native_steps_attempted=self.blocks * 100000,
                    native_steps_completed=self.completed_blocks * 100000,
                    generated_audio_s=self.sounds * .2, failed_sounds=self.failures)

    def close(self):
        self.model.close()


class IncrementalEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, condition, seed=0, *, renderer=None, fixed_initial=None,
                 budget=None, pool=None):
        self.condition = condition
        self.lower, self.upper = LOW.copy(), high(condition)
        self.renderer = NativeRenderer() if renderer is None else renderer
        self.pool = initial_pool(seed) if pool is None else np.asarray(pool, np.float64).copy()
        self.fixed_initial = None if fixed_initial is None else np.asarray(fixed_initial, np.float64).copy()
        self.budget = budget
        self.action_space = gym.spaces.Box(-1., 1., (3,), np.float32)
        self.observation_space = gym.spaces.Box(
            np.array([-1, -1, -1, 0, 0, 0], np.float32),
            np.array([1, 1, 1, np.inf, np.inf, 1], np.float32), dtype=np.float32)
        self.cursor = self.actions_taken = self.episodes_completed = 0
        self.initial_sounds = self.action_sounds = self.suppressed_resets = 0
        self.initial_log = []
        self.last = self.last_initial = self.best_training = None
        self.best_training_audio = None
        self.done = True

    def observation(self):
        controls = 2 * (self.theta - self.lower) / (self.upper - self.lower) - 1
        obs = np.r_[controls, self.current['E_spec'], self.current['E_env'], self.t / HORIZON].astype(np.float32)
        if not np.isfinite(obs).all() or not self.observation_space.contains(obs):
            raise FloatingPointError('Nonfinite/out-of-protocol observation; no replacement')
        return obs

    def point(self, reward=None, **extra):
        return dict(step=self.t, theta=self.theta.tolist(),
                    **{k: v for k, v in self.current.items() if k != 'audio'},
                    audio_sha256=array_sha(self.current['audio']),
                    observation=self.observation().tolist(), reward=reward, **extra)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.action_space.seed(seed)
        # SB3 auto-resets after action4096. There is no 65th training episode.
        # Return its finite terminal observation without consuming a new initial
        # value or rendering unused audio. Replay keeps terminal_observation.
        if self.budget is not None and self.actions_taken >= self.budget:
            self.suppressed_resets += 1
            return self.observation(), {'budget_exhausted': True, 'generated_initial_sound': False}
        if self.fixed_initial is None:
            if self.cursor >= len(self.pool):
                raise RuntimeError('Preregistered initial sequence exhausted')
            self.theta = from_normalized(self.pool[self.cursor], self.condition)
        else:
            self.theta = self.fixed_initial.copy()
        if np.any(self.theta < self.lower) or np.any(self.theta > self.upper):
            raise ValueError('Initial controls outside condition')
        self.cursor += 1
        self.t = 0
        self.current = self.renderer(self.theta)
        self.initial_sounds += 1
        self.done = False
        self.last_initial = self.point()
        self.initial_log.append(self.last_initial)
        return self.observation(), {'initial': self.last_initial, 'generated_initial_sound': True}

    def step(self, action):
        if self.done:
            raise RuntimeError('Reset before a new 64-action episode')
        a = np.asarray(action, np.float32)
        if a.shape != (3,) or not np.isfinite(a).all() or np.max(abs(a)) > 1:
            raise ValueError('Expected three finite normalized increment commands')
        previous, before_obs, J_before = self.theta.copy(), self.observation(), self.current['J']
        proposed = previous + DELTA * a.astype(np.float64)
        self.theta = np.clip(proposed, self.lower, self.upper)
        self.current = self.renderer(self.theta)
        self.action_sounds += 1
        self.actions_taken += 1
        self.t += 1
        self.done = self.t == HORIZON
        self.episodes_completed += int(self.done)
        reward = -self.current['J'] if self.condition.startswith('A') else J_before - self.current['J']
        if not np.isfinite(reward):
            raise FloatingPointError('Nonfinite reward; no rescue')
        self.last = self.point(float(reward), action=a.tolist(), theta_before=previous.tolist(),
                               delta_requested=(DELTA * a).tolist(),
                               delta_applied=(self.theta - previous).tolist(),
                               clipped=(proposed != self.theta).tolist(),
                               J_before=float(J_before), observation_before=before_obs.tolist(),
                               terminal=self.done, truncated=False)
        if self.best_training is None or self.current['J'] < self.best_training['J']:
            self.best_training = dict(self.last, trial=self.actions_taken)
            self.best_training_audio = self.current['audio'].copy()
        return self.observation(), float(reward), self.done, False, self.last

    def state_signature(self):
        from .issue14 import _state_digest
        return _state_digest(dict(cursor=self.cursor, actions=self.actions_taken,
                                  episodes=self.episodes_completed, initial=self.initial_log,
                                  theta=getattr(self, 'theta', None), last=self.last,
                                  initial_sounds=self.initial_sounds, action_sounds=self.action_sounds,
                                  action_rng=self.action_space.np_random.bit_generator.state))

    def accounting(self):
        r = self.renderer.accounting() if hasattr(self.renderer, 'accounting') else {}
        return dict(actions=self.actions_taken, episodes=self.episodes_completed,
                    initial_sounds=self.initial_sounds, action_sounds=self.action_sounds,
                    suppressed_unused_autoresets=self.suppressed_resets, **r)

    def close(self):
        if hasattr(self.renderer, 'close'):
            self.renderer.close()
