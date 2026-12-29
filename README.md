# REINFORCE for Thrust Vector Control (TVC)

### Introduction
The goal for this project was to use the policy gradient method, REINFORCE, to train a policy that learns to keep a finless model rocket stable throughout powered flight. Training was done completely in this simulator, which uses 4th order Runge-Kutta numerical integration, a stochastic wind turbulence model, gyro noise model, domain randomization, quaternions for rotation, and raylib for visualization.

A two-layer feed-forward neural network was used to output the parameters of a Gaussian distribution that serves as the policy and is sampled in training to obtain actions. The weights and biases were updated with the REINFORCE rule using vanilla stochastic gradient descent as the optimizer.

After about 70,000 episodes of training, the model rocket obtained stable flight within a 1 degree margin of error on both axes, with the ability to fly stably under various wind and sensor noise conditions, due to the usage of domain randomization in training.

### Problem Overview
In general a model rocket is said to be stable if the center of pressure, which is the point where all the aerodynamics forces seem to concentrate, is behind the center of gravity, since the torques generated from the forces at the CP would restore the model rockets orientation if it deviated from vertical, allowing it fly stable. 

Due to some aerodynamics, model rockets with **fins** typically get the CP behind the CG. But if you have a model rocket with no fins then typically the CP wont be behind the CG, and thus you will not have that aerodynamic restoring force and the model rocket won't fly stable naturally.

Therefore for finless model rockets, one must rely upon some other method for keeping the rocket stable in flight. The method I will use is Thrust Vector Control(TVC), which like the name implies, is a method that controls the thrust vector to produce restoring forces whenever the model rocket deviates from vertical. 

The way this is done is by mounting the motor to a gimbal, so that the thrust vector can be moved around to desired angles.

### Solution
The question is then for some angle that the model rocket is at with respect to vertical, which angles must the agent move the thrust vector to, such that it heads back to vertical? 

The typical answer is to simply use a classical controller, that looks at the current error, the future error, and the past error, multiples each one by some constant, then adds them up, to produce a control signal. This is known as a PID controller, where it is given by 

$$u(t) = k_pe(t) + k_d\frac{de(t)}{dt}+k_i\int_0^t dt'e(t')$$

The function e(t) is the error at some time t, and it is how far the agent is from its goal, which is the current error, taking the derivative of this, with respect to time, allows a future insight into where the error is headed, by seeing its rate of change, then the integral of the error, from the start at t=0, to the time t, gives the accumulation of the error up to t, which allows a insight into the past error. 

The bread and butter here is to find the correct gains(constant for each term), such that the agent achieves the goal. 

The problem with this is that it does not automatically update its constant values after flights to minimize the error, meaning it has to be done by a person manually. It also generalizes very poorly, meaning tuned gains for one flight condition, might be useless for another. 

But for the most part, flight conditions are fairly constant for model rockets at this scale, so the reason I chose to use policy gradient methods and neural nets, was to apply the concepts I recently learned after finishing some books on the subject, rather than it being a practical need. 

# State
In general for a Reinforcement Learning(RL) problem, the state should capture relevant data of the agent, in relation to the goal. In this project, that would mean capturing the rockets angular position relative to vertical, and its time derivative.

Given a coordinate system where,

$$\hat z=\hat x \times \hat y$$

Then the $x$ angular position of the model rocket, relative to vertical is defined as $\theta$, and the $y$ angular position also relative to vertical is defined as $\phi$. So the state for the model rocket would then be: 

$$\vec s = (\theta, \phi, \dot{\theta}, \dot{\phi})$$

The issue with this state is that the agent would be trained on the exact angles and their derivatives in the simulator, but in real world flights, the state it receives are from sensors, and therefore not exact. So in order to train the policy in the sim, such that it transfers to the real world, the sensor noise must be modeled and applied to angular terms, then the agent should be given a state with those noisy angular readings for training.

Roughly speaking how a gyroscope work is it has a variable plate in between two fixed plates and when the sensor rotates the Coriolis force is imposed on the variable plate, causing it to move, and thus a change in capacitance. This change is what the sensor measures in order to determine the angular velocity. 

Due to thermal effects, manufacturing errors, and other real world headaches for sensors, the plate is not always going to be centered when at rest, and will get bumped around from time to time, also the electrical components reading the change in capacitance are not perfect, and will also contribute to some noise. Thus what the sensor actually produces is

$$\dot{\psi}_{meas}(t)=\dot{\psi}_{true}(t)+N(t)$$

Where $N(t)$ represents the sensor noise at time $t$.

 Therefore, the state the agent receives, will use the above representation for the angular velocity components, and integrate that expression for the angular position components, giving the state of

$$\vec s = (\theta_{meas}, \phi_{meas}, \dot{\theta}_{meas}, \dot{\phi}_{meas})^T$$

# Actions 
An action for the agent is simply defined as a gimbal angle on a particular axis to move the motor gimbal to. 

There are two axes, both $x$ and $y$, for the mount being used, and thus two components for the action that the agent takes at some time step $t$, that is 

$$\vec a_t =(a_{x}, a_{y}) $$

Though for the gimbal, each axis is approximately independent of the other and will thus be treated as so, therefore the policy can use the rule of 

$$P(X_1, X_2|Y) = P(X_1|Y)P(X_2|Y)$$

to then be written as

$$\pi(\vec a|\vec S, \vec\theta)= \pi(a_x,a_y|\vec S, \vec\theta) = \pi(a_x|\vec S, \vec\theta) \pi(a_y|\vec S, \vec\theta)$$

where $\vec S$ is the state vector and $\theta$ are the parameters of the network, both technically at some time $t$.

Also since the actions are gimbal angles, then the action space is continuous and whose limits are defined by the physical limits of the motor gimbal. Which for the gimbal I am using, its limits per axis are $\pm5^\circ$, thus for either axis each action is defined within the space of: 

$$a_i \in [-5^\circ, 5^\circ], i \in {\{x,y\}}$$

# Reward
