import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical

from collections import deque

class Actor(nn.Module):
  def __init__(self, state_dim, action_dim):
    '''
    Actor component is the part that based on the given state,
    predicts probability for the set of possible actions

    '''

    super().__init__()

    self.network= nn.Sequential(
        nn.Linear(state_dim, 128),
        nn.ReLU(),
        nn.Linear(128, action_dim),
        nn.Softmax(dim= -1)
    )

  def forward(self,state):
    return self.network(state)

  def act(self, state):
    x= self.forward(state)
    cat_= Categorical(x)
    action= cat_.sample().detach()
    return action.item(), cat_.log_prob(action)

class Critic(nn.Module):
  def __init__(self, state_dim):
    '''
    This is the parameteric network that is responsible for evaluating
    the value of a given state.

    '''
    super().__init__()

    self.network= nn.Sequential(
        nn.Linear(state_dim, 128),
        nn.ReLU(),
        nn.Linear(128, 128),
        nn.ReLU(),
        nn.Linear(128, 1)
    )

  def forward(self, state):
    return self.network(state)

class RolloutBuffer:
  def __init__(self):
    '''
    This is a data-structure we created to store the data variables that
    we are going to use when we are going to find the advantages and returns.
    Advantages and returns are crucial because they are going to help our objective
    function to make decision whether the learning signal is good or not.

    '''
    self.clear()

  def append(self, state, action, log_prob, reward, state_value, next_value, done):
    self.states.append(state)
    self.actions.append(action)
    self.log_probs.append(log_prob)
    self.rewards.append(reward)
    self.state_values.append(state_value)
    self.next_values.append(next_value)
    self.dones.append(done)

  def clear(self):
    self.states= []
    self.actions= []
    self.log_probs= []
    self.rewards= []
    self.state_values= []
    self.next_values= []
    self.dones= []

class GAE:
  def __init__(self, gamma, lmbda):
    '''
    This is Generalized Advantage Estimation (GAE). It is going to give us a signal
    that whether the Q-value of an action is good with-respect-to the expected value of the state.
    This is a better signal to increase or decrease the learning signal.

    Note: Also important to note that no gradient flow happens here
    '''
    self.gamma= gamma
    self.lmbda= lmbda

  def __call__(self, buffer):
    rewards= torch.tensor(buffer.rewards, dtype= torch.float32)
    next_values= torch.tensor(buffer.next_values, dtype= torch.float32)
    state_values= torch.tensor(buffer.state_values, dtype= torch.float32)
    done= torch.tensor(buffer.dones, dtype= torch.float32)

    advantages= torch.zeros_like(rewards)
    gae= 0.0

    for t in reversed(range(len(rewards))):
      '''
      delta= r_t + gamma * V(s_{t+1}) - V(s_t)
      gae= delta + gamma * lambda * (rollout terminated ??) * gae

      '''
      delta= rewards[t] + self.gamma*next_values[t] - state_values[t]
      gae= delta+ self.gamma*self.lmbda*(1-done[t])*gae

      advantages[t]= gae

    returns= advantages+state_values ## element-wise addition
    advantages= (advantages-advantages.mean())/(advantages.std()+1e-8) ## normalization; for better gradient flow and learning

    return advantages, returns

class LossFn(nn.Module):
  def __init__(self, c1= 0.5, c2= 0.01, eps= 0.2):
    '''
    Really important definition present here. We are going to find the actor loss,
    critic loss and the entropy loss. All three are required for the final loss calculation.
    Critic loss is just trying to correct the prediction of the value function for a state.
    Actor loss is just trying to tune the correct spitting of the action.
    Entropy loss is here since we still want to keep a balance between the exploration and exploitation and
    avoiding the premature convergence to local minima.


    An interesting idea:
    Initially we have randomised initialisation of the actor parameters and this makes the probability assignment
    against the actions random, with some initialisation bias. If the agent starts reinforcing the sub-optimal signals
    without much exploration then that leads the agent to a suboptimal solution or rather "poor local optimum". To avoid this,
    we introduces the entropy entity. It pushes for uniform weighting against the actions that the agent shall take promoting
    exploration for the agent. As the agent gather strong, undeniable evidences (larger advantages) on the actions as the
    agent goes deeper into learning, it rather chooses to exploit instead.

    '''
    super().__init__()

    self.c1= c1
    self.c2= c2
    self.eps= eps

  def forward(
      self,
      new_log_probs,
      old_log_probs,
      advantages,
      state_values,
      returns,
      dist_entropy
  ):

    ratio= torch.exp(new_log_probs-old_log_probs)

    unclipped_obj= ratio*advantages
    clipped_obj= torch.clamp(ratio, 1-self.eps, 1+self.eps)*advantages
    actor_loss= -torch.min(unclipped_obj, clipped_obj).mean()

    critic_loss= F.mse_loss(state_values.squeeze(dim= -1), returns)
    entropy= dist_entropy.mean()

    # Total loss to minimize: actor loss + c1 * critic loss - c2 * entropy loss
    total_loss= actor_loss + self.c1*critic_loss - self.c2*entropy

    return total_loss, actor_loss, critic_loss, entropy

class PPO(nn.Module):
  def __init__(
      self,
      env,
      state_dim,
      action_dim,
      lr,
      gamma,
      lmbda,
      eps,
      c1,
      c2,
      n_episodes,
      max_t,
      device,
      threshold_steps,
      n_epochs,
      batch_size,
      max_grad_norm
    ):
    super().__init__()

    self.actor= Actor(state_dim, action_dim)
    self.critic= Critic(state_dim)
    self.buffer= RolloutBuffer()
    self.gae= GAE(gamma, lmbda)
    self.lossfn= LossFn(c1, c2, eps)
    self.optimizer= optim.Adam(self.parameters(), lr= lr)
    self.env= env
    self.n_episodes= n_episodes
    self.max_t= max_t
    self.device= device
    self.threshold_steps= threshold_steps
    self.n_epochs= n_epochs
    self.batch_size= batch_size
    self.max_grad_norm= max_grad_norm

    self.total_loss= []
    self.actor_loss= []
    self.critic_loss= []
    self.entropy= []
    self.agent_reward= []
    self.to(self.device)

  def update(self):
    advantages, returns= self.gae(self.buffer) ## Calculate the gae and get the relevant data variables- advantage, returns
    advantages, returns= advantages.to(self.device), returns.to(self.device)

    states= torch.tensor(self.buffer.states, dtype= torch.float32, device= self.device)
    actions= torch.tensor(self.buffer.actions, dtype= torch.long, device= self.device)
    old_log_probs= torch.stack(self.buffer.log_probs).to(self.device).detach()

    '''
    Important to note:
    We have our old_log_probs detached from the computation graph, we keep it away from the autograd engine.
    We repeatedly find the log_prob of our actor network and the old_log_probs are fixated and
    help assign importance relavtively to the advantage value, giving us the vital signal important to tweak the parameters.

    Without the old_log_probs we would not have a baseline to compare our policy with. Without new_log_probs,
    we would not have an active gradient path to optimize. They help gives us a relative performance of the policy.
    '''

    T= states.shape[0]

    # Lists to accumulate losses across all batches and epochs
    epoch_actor_losses = []
    epoch_critic_losses = []
    epoch_entropy = []
    epoch_total_losses = []

    for _ in range(self.n_epochs):
      perm= torch.randperm(T, device= self.device) ## returns a random permutation of 0 to T-1
      for start in range(0, T, self.batch_size):
        idx= perm[start: start+self.batch_size]  ## find the required index.

        dist= Categorical(self.actor(states[idx]))
        new_log_probs= dist.log_prob(actions[idx])
        dist_entropy= dist.entropy()
        state_values= self.critic(states[idx])

        total_loss, actor_loss, critic_loss, entropy= self.lossfn(
            new_log_probs,
            old_log_probs[idx],
            advantages[idx],
            state_values,
            returns[idx],
            dist_entropy
        )

        self.optimizer.zero_grad()
        total_loss.backward()
        nn.utils.clip_grad_norm_(self.parameters(), self.max_grad_norm)
        self.optimizer.step()

        # Track performance of each batch
        epoch_actor_losses.append(actor_loss.item())
        epoch_critic_losses.append(critic_loss.item())
        epoch_entropy.append(entropy.item())
        epoch_total_losses.append(total_loss.item())

    self.buffer.clear()

    # Return the mean of all losses over the entire update cycle
    return (
        np.mean(epoch_actor_losses),
        np.mean(epoch_critic_losses),
        np.mean(epoch_entropy),
        np.mean(epoch_total_losses)
    )

  def forward(self):
    steps_since_update= 0 ## might have small steps which might not be enough for updating the weights and thus keeps track the steps for the updation
    recent_returns= deque(maxlen= 100)

    for i in range(self.n_episodes): ## start with the episode
      state, _= self.env.reset()
      episode_return= 0.0

      ''''
      Important:
      Rollout data is is treated as fixed data points. We want to keep the
      log_prob out of the gradient path, so that it can used as a reference line
      during the loss function calculation. This ensures that the gradient flows
      only through the designated gradient path intended in the update block.

      '''
      with torch.no_grad():
        ## episode roll-out
        for t in range(self.max_t):
          steps_since_update+= 1

          ## This is the state-tensor data
          state_tensor= torch.tensor(state, dtype= torch.float32, device= self.device)

          action, log_prob= self.actor.act(state_tensor)
          state_value= self.critic(state_tensor).item()
          next_state, reward, terminated, truncated, _= self.env.step(action)
          truncated= truncated or (t== self.max_t-1)

          if terminated: ## if terminated then the next state has value- 0
            next_value= 0.0
          else:         ## else we specifically calculate the next_state value using the critic network- useful during the GAE calculation
            next_state_tensor= torch.tensor(next_state, dtype= torch.float32, device= self.device)
            next_value= self.critic(next_state_tensor).item()

          self.buffer.append(state, action, log_prob, reward, state_value, next_value, terminated or truncated)

          episode_return+= reward
          state= next_state

          if terminated or truncated:
            break

      recent_returns.append(episode_return)
      self.agent_reward.append(episode_return)

      ## this is the check that allows the parameter updation,
      #after a specific number of steps the agent has taken during the environment rollout
      if steps_since_update>=self.threshold_steps:
        actor_loss, critic_loss, entropy, total_loss= self.update()
        self.actor_loss.append(actor_loss)
        self.critic_loss.append(critic_loss)
        self.entropy.append(entropy)
        self.total_loss.append(total_loss)
        steps_since_update= 0

        print(f"Episode {i+1}: Recent 100 Episode Average Return: {np.mean(recent_returns):.2f} ")


def plot_training_results(ppo_agent):
    fig, axs = plt.subplots(3, 2, figsize=(14, 15))

    rewards = ppo_agent.agent_reward
    axs[0, 0].plot(rewards, label='Episode Reward', color='blue', alpha=0.4)
    if len(rewards) >= 100:
        moving_avg = np.convolve(rewards, np.ones(100)/100, mode='valid')
        axs[0, 0].plot(range(99, len(rewards)), moving_avg, label='100-Ep Moving Avg', color='red')
    axs[0, 0].set_title('Episode Rewards')
    axs[0, 0].set_xlabel('Episode')
    axs[0, 0].set_ylabel('Reward')
    axs[0, 0].legend()
    axs[0, 0].grid(True)

    axs[0, 1].plot(ppo_agent.total_loss, label='Total Loss', color='purple')
    axs[0, 1].set_title('Total Loss')
    axs[0, 1].set_xlabel('Update Step')
    axs[0, 1].set_ylabel('Loss')
    axs[0, 1].legend()
    axs[0, 1].grid(True)


    axs[1, 0].plot(ppo_agent.actor_loss, label='Actor Loss', color='green')
    axs[1, 0].set_title('Actor Loss')
    axs[1, 0].set_xlabel('Update Step')
    axs[1, 0].set_ylabel('Loss')
    axs[1, 0].legend()
    axs[1, 0].grid(True)

    axs[1, 1].plot(ppo_agent.critic_loss, label='Critic Loss', color='orange')
    axs[1, 1].set_title('Critic Loss')
    axs[1, 1].set_xlabel('Update Step')
    axs[1, 1].set_ylabel('Loss')
    axs[1, 1].legend()
    axs[1, 1].grid(True)

    axs[2, 0].plot(ppo_agent.entropy, label='Entropy', color='teal')
    axs[2, 0].set_title('Policy Entropy')
    axs[2, 0].set_xlabel('Update Step')
    axs[2, 0].set_ylabel('Entropy')
    axs[2, 0].legend()
    axs[2, 0].grid(True)

    axs[2, 1].axis('off')

    plt.tight_layout()
    plt.savefig("./ppo-cartpole-plot.png")

def test_agent(ppo_agent, n_episodes=10):
    """
    Evaluates the trained agent deterministically over several episodes.
    """
    test_env = ppo_agent.env
    print(f"\nEvaluating agent over {n_episodes} test episodes...")

    test_returns = []
    for ep in range(n_episodes):
        state, _ = test_env.reset()
        episode_return = 0.0
        done = False

        while not done:
            state_tensor = torch.tensor(state, dtype=torch.float32, device=ppo_agent.device)
            with torch.no_grad():
                # For testing, we can act deterministically by selecting the highest probability action
                action_probs = ppo_agent.actor(state_tensor)
                action = torch.argmax(action_probs).item()

            next_state, reward, terminated, truncated, _ = test_env.step(action)
            episode_return += reward
            state = next_state
            done = terminated or truncated

        test_returns.append(episode_return)
        print(f"Test Episode {ep+1}: Total Reward = {episode_return}")

    print(f"Average Test Return: {np.mean(test_returns):.2f}\n")
    return test_returns

def main():
  env= gym.make('CartPole-v1')
  ppo= PPO(
      env= env,
      state_dim= env.observation_space.shape[0],
      action_dim= env.action_space.n,
      lr= 3e-4,
      gamma= 0.99,
      lmbda= 0.95,
      eps= 0.2,
      c1= 0.5,
      c2= 0.01,
      n_episodes= 1000,
      max_t= 500,
      device= torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
      threshold_steps= 2000,
      n_epochs= 10,
      batch_size= 64,
      max_grad_norm= 0.5
  )

  ppo.forward()
  plot_training_results(ppo)
  test_agent(ppo)

if __name__== '__main__':
  main()

