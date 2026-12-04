import gymnasium as gym
from collections import defaultdict
import numpy as np
from dataclasses import dataclass
from tqdm import tqdm
from matplotlib import pyplot as plt

class TaxiAgent:
  def __init__(
      self,
      env: gym.Env,
      epsilon: float,
      lr: float,
      epsilon_decay: float,
      gamma: float
  ):
    self.env= env
    self.epsilon= epsilon
    self.lr=lr
    self.epsilon_decay= epsilon_decay
    self.gamma= gamma
    self.q_table= defaultdict(lambda: np.zeros(self.env.action_space.n))
    self.td_errors= []
    self.td_errors_abs= []
    
    # Track metrics internally to avoid RecordEpisodeStatistics issues
    self.episode_rewards = []
    self.episode_lengths = []


  def get_action(self, obs):
    if np.random.random()<self.epsilon:
      return self.env.action_space.sample()
    else:
      return int(np.argmax(self.q_table[obs]))


  def update(self, obs, action, reward, next_obs, completed):
    next_q= 0 if completed else np.max(self.q_table[next_obs])

    td_target= reward+self.gamma*next_q
    td= td_target-self.q_table[obs][action]

    self.q_table[obs][action]= self.q_table[obs][action]+ self.lr*td
    self.td_errors.append(td)
    self.td_errors_abs.append(abs(td))

  def decay_epsilon(self):
    self.epsilon= max(self.epsilon-self.epsilon_decay, 0.01)

  def train(self, episodes):

    for _ in tqdm(range(episodes)):
      obs, _= self.env.reset()
      episode_reward = 0
      episode_length = 0

      while True:
        action= self.get_action(obs)
        next_obs, reward, terminated, truncated, _= self.env.step(action)
        
        episode_reward += reward
        episode_length += 1
        completed= terminated or truncated
        self.update(obs, action, reward, next_obs, completed)
        obs= next_obs

        if completed:
          break
      self.episode_rewards.append(episode_reward)
      self.episode_lengths.append(episode_length)
      self.decay_epsilon() ## decay once per episode

  def plot(self):

    def get_moving_avgs(arr, window, convolution_mode):
        """Compute moving average to smooth noisy data."""
        return np.convolve(
            np.array(arr).flatten(),
            np.ones(window),
            mode=convolution_mode
        ) / window

    # Smooth over a 500-episode window
    rolling_length = 500
    fig, axs = plt.subplots(ncols=4, figsize=(16, 5))

    # Episode rewards
    axs[0].set_title("Episode rewards")
    reward_moving_average = get_moving_avgs(
        self.episode_rewards,
        rolling_length,
        "valid"
    )
    axs[0].plot(range(len(reward_moving_average)), reward_moving_average)
    axs[0].set_ylabel("Average Reward")
    axs[0].set_xlabel("Episode")

    # Episode lengths
    axs[1].set_title("Episode lengths")
    length_moving_average = get_moving_avgs(
        self.episode_lengths,
        rolling_length,
        "valid"
    )
    axs[1].plot(range(len(length_moving_average)), length_moving_average)
    axs[1].set_ylabel("Average Episode Length")
    axs[1].set_xlabel("Episode")

    # Training error
    axs[2].set_title("Training Error")
    training_error_moving_average = get_moving_avgs(
        self.td_errors,
        rolling_length,
        "same"
    )
    axs[2].plot(range(len(training_error_moving_average)), training_error_moving_average)
    axs[2].set_ylabel("Temporal Difference Error")
    axs[2].set_xlabel("Step")

    # Training error Abs
    axs[3].set_title("Training Error Abs")
    training_error_abs_moving_average = get_moving_avgs(
        self.td_errors_abs,
        rolling_length,
        "same"
    )
    axs[3].plot(range(len(training_error_abs_moving_average)), training_error_abs_moving_average)
    axs[3].set_ylabel("Temporal Difference Error Abs")
    axs[3].set_xlabel("Step")

    plt.tight_layout()
    plt.savefig("./taxi-plot.jpg", bbox_inches='tight')
    #plt.show()

  def test(self, episodes):
    original_epsilon= self.epsilon
    self.epsilon= 0.0

    success= 0
    total_reward= 0.0
    successful_lengths= []

    for _ in tqdm(range(episodes)):
      obs, _= self.env.reset()
      episode_reward= 0.0
      episode_length= 0

      while True:
        action= self.get_action(obs)
        next_obs, reward, terminated, truncated, _= self.env.step(action)
        episode_reward += reward
        episode_length += 1
        obs= next_obs

        if terminated or truncated:
          if terminated and reward == 20:
            success += 1
            successful_lengths.append(episode_length)
          break

      total_reward += episode_reward

    self.epsilon= original_epsilon
    success_rate= (success/episodes)*100
    avg_reward= total_reward/episodes
    avg_steps= np.mean(successful_lengths) if successful_lengths else float('nan')
    print(f"\n--- Evaluation Results ---")
    print(f"Success Rate (Win-Rate): {success_rate:.2f}%")
    print(f"Average Reward: {avg_reward:.2f}")
    print(f"Average Steps per Successful Episode: {avg_steps:.2f}")


def main(args):
  agent= TaxiAgent(
      env= gym.wrappers.RecordEpisodeStatistics(args.env),
      epsilon= args.epsilon,
      lr= args.lr,
      epsilon_decay= args.epsilon_decay,
      gamma= args.gamma
  )
  
  agent.train(episodes= args.episodes)

  ## plotting
  agent.plot()

  # test
  agent.test(episodes= 500)

@dataclass
class TrainingArgs:
  env: gym.Env
  epsilon: float
  lr: float
  epsilon_decay: float
  gamma: float
  episodes: int

if __name__=='__main__':
  args= TrainingArgs(
      env= gym.make("Taxi-v4"),
      epsilon= 0.1,
      lr= 0.1,
      epsilon_decay= 0.001,
      gamma= 0.9,
      episodes= 10000
  )

  main(args)