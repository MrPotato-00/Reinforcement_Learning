## Setup:
- Environment: CartPole-v1
- Algorithm: PPO
- Hyperparams: 
  - lr: 3e-4
  - gamma: 0.99
  - lambda: 0.95
  - epsilon: 0.2
  - c1: 0.5
  - c2: 0.01
  - mini-batch: 64


## Result:
The agent has successfully solved the CartPole-v1. The reward initially started small but as the episode deepened and the agent learnt to make more confident decision, the reward significantly rose to avg of 490-500. 

Lets now talk about the different loss plots present.

- Actor loss:\
It stays within [-0.03, 0.03] and slightly below zero. Not a convergence signal.

- Critic loss:\
Large early but as the training deepens the loss nears 0, a good indicator of the learning by the critic network. Possible hypothesis is reward dip, a possible explanation of the spikes in the plot, since it coincide with the reward dip in the reward plot. 

- Entropy:\
It falls and plateaus near 0.5 indicating that uniform distribution of the entropy and consistent with the entropy bonus preserving some exploration. 

- Total loss:\
Total loss is dominated by the 0.5-weighted critic term, because MSE is computed in raw return units, whereas the actor loss uses normalized advantages and the entropy term is small.

## Agent Evaluation:
The agent evaluation also gives the mean reward as 500, indicating that the agent has learnt the decision-making exceptionally well. 

## Some gaps:
- No seed is used for reproducibility
- No hyper-parameter tuning has been used
- single-run, no estimate of variation across runs