import gymnasium as gym
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.evaluation import evaluate_policy
import numpy as np

class MyAgent:
    def __init__(self, env: gym.Env, device='cpu'):

        if isinstance(env.action_space, gym.spaces.Discrete) or isinstance(env.action_space, gym.spaces.MultiBinary):
            self.env = IntrinsicRewardWrapper(env)
        else:
            self.env = env
        
        self.device = device

        # Decide the algorithm based on action space type
        if isinstance(self.env.action_space, gym.spaces.Discrete):
            # PPO for discrete
            self.algo_type = 'discrete'
            self.model = PPO(
                "MlpPolicy",
                self.env,
                learning_rate=3e-4,
                n_steps=2048,
                batch_size=64,
                n_epochs=10,
                gamma=0.99,
                gae_lambda=0.95,
                clip_range=0.2,
                ent_coef=0.01,
                max_grad_norm=0.5,
                policy_kwargs=dict(net_arch=[dict(pi=[32,32], vf=[32,32])]),
                verbose=0,
                device=device,
            )

        elif isinstance(self.env.action_space, gym.spaces.Box):
            # SAC for continuous
            self.algo_type = 'continuous'
            self.model = SAC(
                "MlpPolicy",
                self.env,
                learning_rate=3e-4,
                buffer_size=100000,
                learning_starts=1000,
                batch_size=256,
                tau=0.02,
                gamma=0.99,
                train_freq=1,
                gradient_steps=1,
                ent_coef='auto',  # entropy tuning
                policy_kwargs=dict(net_arch=[64, 64]),
                verbose=0,
                device=device,
            )

        elif isinstance(self.env.action_space, gym.spaces.MultiBinary):
            # PPO rounding the output for multibinary
            self.algo_type = 'multibinary'
            self.model = PPO(
                "MlpPolicy",
                self.env,
                learning_rate=3e-4,
                n_steps=2048,
                batch_size=64,
                n_epochs=10,
                gamma=0.99,
                gae_lambda=0.95,
                clip_range=0.2,
                ent_coef=0.01,
                max_grad_norm=0.5,
                policy_kwargs=dict(net_arch=[dict(pi=[32,32], vf=[32,32])]),
                verbose=0,
                device=device,
            )
        else:
            raise NotImplementedError(f"Unsupported action space: {self.env.action_space}")

    def learn(self, total_timesteps: int):
        """Train the model."""
        self.model.learn(total_timesteps=total_timesteps)

    def act(self, observation):
        """Select action from policy."""
        action, _ = self.model.predict(observation, deterministic=False)
        if self.algo_type == 'multibinary':
            action = np.round(action).astype(int)
            action = np.clip(action, 0, 1)
        return action

    def evaluate(self, n_episodes=5):
        """Evaluate the trained model."""
        mean_reward, std_reward = evaluate_policy(self.model, self.env, n_eval_episodes=n_episodes)
        print(f"Mean reward: {mean_reward:.2f} +/- {std_reward:.2f}")
        return mean_reward, std_reward

class IntrinsicRewardWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.visited_states = {}

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        state_key = tuple(np.round(obs, 1))
        count = self.visited_states.get(state_key, 0)
        intrinsic_reward = 1.0 / (np.sqrt(count + 1)) 
        self.visited_states[state_key] = count + 1

        reward += intrinsic_reward * 0.01
        return obs, reward, terminated, truncated, info


if __name__ == "__main__":
    # Tests
    #env = gym.make("CartPole-v1")
    #env = gym.make("Pendulum-v1")
    env = gym.make("MountainCarContinuous-v0")
    #env = gym.make("MultiBinary-5")  # esempio multibinary
    env = IntrinsicRewardWrapper(env)
    agent = MyAgent(env, device='cpu')
    agent.learn(total_timesteps=10000)
    print(env)
    agent.evaluate(n_episodes=5)
