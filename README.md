# REINFORCE for Thrust Vector Control (TVC)
The goal for this project was to use the policy gradient method, REINFORCE, to train a policy that learns to keep a finless model rocket stable throughout powered flight. Training was done completely in this simulator, which uses 4th order Runge-Kutta numerical integration, a stochastic wind turbulence model, gyro noise model, domain randomization, quaternions for rotation, and raylib for visualization.

A two-layer feed-forward neural network was used to output the parameters of a Gaussian distribution that serves as the policy and is sampled in training to obtain actions. The weights and biases were updated with the REINFORCE rule using vanilla stochastic gradient descent as the optimizer. 

After about 70,000 episodes of training, the model rocket obtained stable flight within a 1 degree margin of error on both axes, with the ability to fly stably under various wind and sensor noise conditions, due to the usage of domain randomization in training. 

# State 
In general for a Reinforcement Learning(RL) problem, the state should capture relevant data of the agent, in relation to the goal. In this project, that would mean capturing the rockets angular position relative to vertical, and its time derivative.

For a coordinate system of

$$\hat z=\hat x \times \hat y$$

The x angular position of the model rocket, relative to vertical is defined as $\theta$, and the y angular position also relative to vertical is defined as $\phi$

The state vector used is then as follows:

$$\vec S = (\theta, \phi, \dot{\theta}, \dot{\phi})^T$$ 

