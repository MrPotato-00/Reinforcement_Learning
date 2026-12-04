The findings on the Taxi experiment using Q-Learning:

1. Episode rewards:\
The episode reward plot is great indicator to start our interpretation of the experiment. The Episode rewards start with a large negative value but progressively goes towards lesser negative and test results show that it stabilised around 8. Also the plot shows the curve plateaued as we go deeper into the training episodes and thus indicate relatively stable performace of the agent and success on its goal to maximise the cumulative reward while reducing unnecessary actions.

2. Episode lengths:\
The episode lengths is another great indicator to interpret. The Episode lengths starts with large value of around 140, this means that the agent takes many random states/decision to arrive the destination. This goes hand-to-hand with the initial exploration by the agent to find the destination. As the training deepens the steps taken goes down gradually to around 13 steps as found in the test. This indicate that the agent has found more efficient path to the destination and is able to reach the destination in lesser steps.

3. Training error and Training error abs:\
Both are great indicators to interpret the performance of the agent. Starting of the training, we notice that the variance in the error is high because of its inaccurate estimation of the Q-values. But later on as the training progresses the error values plateau and reach about the 0 as the performance of the agent stabilies, so does the error of the agent and the Q-values.

4. Evaluation result:\
It indicate that the success-rate is 100% with positive avg. reward of 8 and avg. steps taken to be 13. This is a great indicator that the agent is able to successfully reach the destination in all instance of the test and with lesser steps than the initial exploration value reported in the plot.