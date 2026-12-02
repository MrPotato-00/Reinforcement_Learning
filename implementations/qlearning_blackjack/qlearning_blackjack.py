from collections import defaultdict
import numpy as np
import gymnasium as gym
from tqdm import tqdm
from matplotlib import pyplot as plt
from dataclasses import dataclass


class BlackjackAgent:
  def __init__(
      self,
      env: gym.Env,
      learning_rate: float,
      initial_epsilon: float,
      epsilon_decay: float,
      final_epsilon: float,
      discount_factor: float= 0.95,
  ):

    self.env= env
    self.lr= learning_rate
    self.epsilon= initial_epsilon
    self.epsilon_decay= epsilon_decay
    self.final_epsilon= final_epsilon
    self.discount_factor= discount_factor

    self.q_values= defaultdict(lambda: np.zeros(env.action_space.n))

    self.training_error= []
    self.training_error_abs= []


  def get_action(self, obs: tuple[int, int, bool])->int:

    ## with prob epsilon: explore (random choice)
    if np.random.random()<self.epsilon:
      return self.env.action_space.sample()  ## random action sample

    else:
      return int(np.argmax(self.q_values[obs]))


  def update(
      self,
      obs: tuple[int, int, bool],
      action: int,
      reward: float,
      terminated: bool,
      next_obs: tuple[int, int, bool]
  ):

    '''
    obs (current state): gives information regarding the following:
    - player's current card sum: int
    - dealer's face up card: int
    - whether or not the player holds a usable ace: bool

    '''

    '''
    We are here following the Bellman-optimality equation:

    Q*(s_t,a)= E[R_(t+1) + gammax*max(Q*_(t+1)(s_(t+1), a'))]

    which upon iterative form becomes:

    Q(s,a)= Q(s,a)+ alpha[R_(t+1) + gamma*max(Q_(t+1)) - Q(s,a)]

    '''

    ## Q_(t+1)
    future_q_value= 0 if terminated else np.max(self.q_values[next_obs])

    ## bellman equation- R_(t+1) + gamma*Q_(t+1)
    target= reward+ self.discount_factor*future_q_value

    temporal_difference= target-self.q_values[obs][action]


    ## compare the Bellman action-value equation here. 
    self.q_values[obs][action]= self.q_values[obs][action]+ self.lr*temporal_difference
    
    
    self.training_error.append(temporal_difference)
    self.training_error_abs.append(abs(temporal_difference))
    
  def decay_epsilon(self):
    self.epsilon= max(self.final_epsilon, self.epsilon-self.epsilon_decay)


## training-loop
def run_train(args):
    for episode in tqdm(range(args.n_episodes)):
      obs, info= args.env.reset()
      done= False
    
      while not done:
        action= args.agent.get_action(obs)
    
        next_obs, reward, terminated, truncated, info= args.env.step(action)
        args.agent.update(obs, action, reward, terminated, next_obs)
    
        done= terminated or truncated
        obs= next_obs
    
      args.agent.decay_epsilon()

def plot_(args):
    def get_moving_avgs(arr, window, convolution_mode):
        """Compute moving average to smooth noisy data."""
        return np.convolve(
            np.array(arr).flatten(),
            np.ones(window),
            mode=convolution_mode
        ) / window
    
    # Smooth over a 500-episode window
    rolling_length = 500
    fig, axs = plt.subplots(ncols=4, figsize=(12, 5))
    
    # Episode rewards (win/loss performance)
    axs[0].set_title("Episode rewards")
    reward_moving_average = get_moving_avgs(
        args.env.return_queue,
        rolling_length,
        "valid"
    )
    axs[0].plot(range(len(reward_moving_average)), reward_moving_average)
    axs[0].set_ylabel("Average Reward")
    axs[0].set_xlabel("Episode")
    
    # Episode lengths (how many actions per hand)
    axs[1].set_title("Episode lengths")
    length_moving_average = get_moving_avgs(
        args.env.length_queue,
        rolling_length,
        "valid"
    )
    axs[1].plot(range(len(length_moving_average)), length_moving_average)
    axs[1].set_ylabel("Average Episode Length")
    axs[1].set_xlabel("Episode")
    
    # Training error (how much we're still learning)
    axs[2].set_title("Training Error")
    training_error_moving_average = get_moving_avgs(
        args.agent.training_error,
        rolling_length,
        "same"
    )
    axs[2].plot(range(len(training_error_moving_average)), training_error_moving_average)
    axs[2].set_ylabel("Temporal Difference Error")
    axs[2].set_xlabel("Step")

    axs[3].set_title("Training Error Abs")
    training_error_abs_moving_average= get_moving_avgs(
        args.agent.training_error_abs,
        rolling_length,
        "same"
    )

    axs[3].plot(range(len(training_error_abs_moving_average)), training_error_abs_moving_average)
    axs[3].set_ylabel("Temporal Difference Error Abs")
    axs[3].set_xlabel("Step")
    
    plt.tight_layout()
    plt.savefig('./foo.png', bbox_inches='tight')
    #plt.show()

# Test the trained agent
def test_agent(agent, env, num_episodes=1000):
    """Test agent performance w/o learning or exploration."""
    total_rewards = []

    # Temporarily disable exploration for testing
    old_epsilon = agent.epsilon
    agent.epsilon = 0.0  # Exploitation from the learned experience

    for _ in range(num_episodes):
        obs, _ = env.reset()
        episode_reward = 0
        done = False

        while not done:
            action = agent.get_action(obs)
            obs, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward
            done = terminated or truncated

        total_rewards.append(episode_reward)

    # Restore original epsilon
    agent.epsilon = old_epsilon

    win_rate = np.mean(np.array(total_rewards) > 0)
    average_reward = np.mean(total_rewards)

    print(f"Test Results over {num_episodes} episodes:")
    print(f"Win Rate: {win_rate:.1%}")
    print(f"Average Reward: {average_reward:.3f}")
    print(f"Standard Deviation: {np.std(total_rewards):.3f}")


@dataclass
class TrainingArgs:
    n_episodes: int
    agent: BlackjackAgent
    env: gym.Env

@dataclass
class PlotArgs:
    agent: BlackjackAgent
    env: gym.Env



def main():
    ## training the agent- hyperparameters and env initialisation
    
    learning_rate= 0.03
    n_episodes= 100000
    start_epsilon= 1.0
    epsilon_decay= start_epsilon/(n_episodes/2)
    final_epsilon= 0.01


    env= gym.make("Blackjack-v1")
    env= gym.wrappers.RecordEpisodeStatistics(env, buffer_length= n_episodes)
    
    agent= BlackjackAgent(
        env= env,
        learning_rate= learning_rate,
        initial_epsilon= start_epsilon,
        epsilon_decay= epsilon_decay,
        final_epsilon= final_epsilon
    )

    training_args= TrainingArgs(
        n_episodes= n_episodes,
        agent= agent,
        env= env

    )

    run_train(training_args)

    plot_args= PlotArgs(
        agent= agent,
        env= env
    )
    plot_(plot_args)

    test_agent(agent, env)

if __name__=='__main__':
    main()