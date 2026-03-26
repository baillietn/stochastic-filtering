# Stochastic Filtering and Data Assimilation

A comprehensive collection of Jupyter notebooks exploring stochastic filtering techniques, data assimilation methods, and their applications. This project covers fundamental concepts from signal processing and machine learning with practical implementations in Python.

## 📚 Contents

### 1. **Kalman.ipynb** - Kalman Filter for Harmonic Oscillators
An in-depth exploration of the Kalman filter applied to damped harmonic oscillators.

**Topics covered:**
- System modeling: continuous differential equations → discrete state-space representation
- Euler explicit discretization
- Process noise and measurement noise
- Kalman filter design and implementation
- Estimation error analysis
- State feedback control and LQG (Linear Quadratic Gaussian) control
- Effect of initialization on filter convergence
- Perfect observations scenario (V_ψ = 0, C = I)
- Optimal control with state estimation

**Key equations:**
- Discrete dynamics: $X_{n+1} = AX_n + \phi_n$
- Measurement model: $y_{n+1} = CX_{n+1} + \psi_{n+1}$
- Kalman gain: $K_{n+1} = (AP_nA^T + V_\phi)C^T(CAP_nA^TC^T + CV_\phi + V_\psi)^{-1}$
- Error covariance update: $P_{n+1} = (I_d - K_{n+1}C)(AP_nA^T + V_\phi)$

**Questions:**
- Q1-Q2: Matrix formulation and discretization
- Q3-Q5: System simulation with deterministic and stochastic dynamics
- Q6-Q10: Kalman filter implementation and convergence analysis
- Q11-Q15: Advanced topics (perfect observations, LQG control, stabilization)

---

### 2. **ENKF.ipynb** - Ensemble Kalman Filter
Implementation and analysis of the Ensemble Kalman Filter for nonlinear systems.

**Topics covered:**
- Ensemble-based filtering approach
- Lorenz system dynamics (chaotic behavior)
- Ensemble propagation and analysis steps
- Covariance localization
- Comparison with standard Kalman filter
- Data assimilation for nonlinear models

**Key concepts:**
- Ensemble members representing probability distributions
- Perturbed observation method
- Localization techniques for high-dimensional problems
- Uncertainty quantification through ensemble spread

---

### 3. **Diffusion_models.ipynb** - Score-Based Diffusion Models
Exploration of diffusion models combined with data assimilation techniques.

**Topics covered:**
- Diffusion process and reverse-time SDE
- Score function estimation
- Score-based generative modeling
- Neural network architecture (ScoreNet)
- Variance preserving SDE
- Integration with Kalman filtering
- Data assimilation with diffusion models
- Reverse diffusion process for sampling

**Technologies:**
- JAX for automatic differentiation
- Flax for neural network definitions
- Optax for optimization

---

### 4. **Page_rank.ipynb** - Markov Chains and PageRank Algorithm
Implementation of PageRank algorithm using Markov chain theory.

**Topics covered:**
- Markov chain simulation
- Transition matrices and stochastic processes
- Stationary distributions
- PageRank algorithm implementation
- Web graph modeling
- Perron-Frobenius theorem
- Graph ranking and importance metrics

**Key algorithms:**
- `markov_step()`: Single step of Markov chain
- `markov_trajectory()`: Trajectory simulation
- `markov_trajectories()`: Multiple parallel trajectories
- Stationary distribution computation via matrix algebra

---

## 🛠️ Requirements

- Python 3.8+
- NumPy: numerical computing
- JAX: automatic differentiation and compiled code
- Flax: neural network library
- Optax: optimization library
- Matplotlib: visualization
- Jupyter: interactive notebooks

## 🔬 Key Concepts

### Filtering & Estimation
- **Kalman Filter**: Optimal linear filter for linear systems with Gaussian noise
- **Ensemble Kalman Filter**: Monte Carlo approach for nonlinear systems
- **Bayesian Filtering**: Probabilistic framework for state estimation

### Control Theory
- **LQG Control**: Linear Quadratic Gaussian control combining filtering and control
- **State Feedback**: Stabilization using estimated or measured state
- **Optimal Control**: Minimization of cost functions

### Stochastic Processes
- **Markov Chains**: Memoryless stochastic processes
- **Diffusion Processes**: Continuous-time stochastic processes
- **Brownian Motion**: Fundamental stochastic process model

### Data Assimilation
- Combining models with observations
- Uncertainty quantification
- Sequential estimation techniques

## 📊 Applications

- **Signal Processing**: Noise filtering and state estimation
- **Navigation**: GPS-IMU fusion (Kalman filter)
- **Weather Forecasting**: Ensemble methods for atmospheric modeling
- **Machine Learning**: Generative models and uncertainty quantification
- **Information Retrieval**: PageRank for web search

