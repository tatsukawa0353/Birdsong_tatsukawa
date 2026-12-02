"""Stock SAC updates with observed, command-valued Replay transitions."""
import numpy as np
from stable_baselines3 import SAC
from .issue29_data import CONFIG


class AuditedSAC(SAC):
    def __init__(self, *args, mapping_env, **kwargs):
        self.mapping_env = mapping_env
        self.transition_log = []
        self.after_update = None
        super().__init__(*args, **kwargs)

    def _store_transition(self, replay_buffer, buffer_action, new_obs, reward, dones, infos):
        row = {k: v for k, v in infos[0].items()
               if k not in ('terminal_observation', 'TimeLimit.truncated', 'episode')}
        a = np.asarray(row['action'], np.float32)
        np.testing.assert_array_equal(buffer_action[0], a)
        np.testing.assert_array_equal(self._last_obs[0], np.asarray(row['observation_before'], np.float32))
        pos = replay_buffer.pos
        super()._store_transition(replay_buffer, buffer_action, new_obs, reward, dones, infos)
        np.testing.assert_array_equal(replay_buffer.actions[pos, 0], a)
        np.testing.assert_array_equal(replay_buffer.observations[pos, 0], np.asarray(row['observation_before'], np.float32))
        np.testing.assert_array_equal(replay_buffer.next_observations[pos, 0], np.asarray(row['observation'], np.float32))
        assert float(replay_buffer.rewards[pos, 0]) == float(np.float32(row['reward']))
        assert bool(replay_buffer.dones[pos, 0]) == row['terminal']
        assert replay_buffer.timeouts[pos, 0] == 0  # genuine finite-horizon terminal
        self.transition_log.append(dict(row, trial=self.num_timesteps, replay_position=pos,
                                        replay_action=replay_buffer.actions[pos, 0].tolist(),
                                        replay_reward=float(replay_buffer.rewards[pos, 0])))

    def train(self, gradient_steps, batch_size=64):
        super().train(gradient_steps, batch_size)
        if self.after_update is not None:
            self.after_update(self.num_timesteps)


def make_agent(condition, seed, env, config=CONFIG, audited=True):
    cls = AuditedSAC if audited else SAC
    extra = dict(mapping_env=env) if audited else {}
    return cls('MlpPolicy', env=env, seed=seed, device='cpu', verbose=0,
               policy_kwargs=dict(net_arch=[128, 128]),
               learning_rate=config['learning_rate'], gamma=config['gamma'],
               batch_size=config['batch_size'], buffer_size=config['buffer_size'],
               learning_starts=config['learning_starts'], train_freq=config['train_freq'],
               gradient_steps=config['gradient_steps'], tau=config['tau'],
               target_update_interval=config['target_update_interval'],
               ent_coef=config['ent_coef'], target_entropy=config['target_entropy'], **extra)


def observer_signature(agent, env):
    from .issue14 import learner_signature, _state_digest
    return dict(learner=learner_signature(agent), environment=env.state_signature(),
                last_obs=_state_digest(agent._last_obs),
                modes={name: module.training for name, module in agent.policy.named_modules()},
                transitions=len(getattr(agent, 'transition_log', [])))
