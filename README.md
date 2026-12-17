# Lunar Lander — Deep Q-Network (DQN)

> Training an AI agent to autonomously land a spacecraft on the moon using Deep Reinforcement Learning — no prior data, learning purely from trial and error.

---

## Objective

Implement and train a **Deep Q-Network (DQN)** agent on the LunarLander-v3 environment from OpenAI Gymnasium. The agent learns to control a spacecraft and land it safely between two flags, receiving rewards for good landings and penalties for crashes.

---

## Environment

- **LunarLander-v3** (OpenAI Gymnasium)
- **State space** : 8 continuous values (x/y position, x/y velocity, angle, angular velocity, leg contacts)
- **Action space** : 4 discrete actions (do nothing, left engine, main engine, right engine)
- **Success threshold** : average reward ≥ +200 over 100 episodes

### Reward System

| Event              | Reward         |
|--------------------|----------------|
| Successful landing | +100 to +140   |
| Each leg contact   | +10            |
| Crash              | -100           |
| Engine use         | -0.3 per frame |

---

## DQN Architecture

```
Input (8) → Linear(128) → ReLU → Linear(128) → ReLU → Output (4 Q-values)
```

### Key Components

- **Policy Network** — predicts Q-values for each action
- **Target Network** — stable copy, synchronized every 10 episodes
- **Replay Buffer** — stores 50,000 past experiences to break correlations
- **Epsilon-greedy** — starts at ε=1.0 (full exploration) and decays to ε=0.01

### Hyperparameters

| Parameter             | Value             |
|-----------------------|-------------------|
| Learning rate         | 0.0005            |
| Discount factor (γ)   | 0.99              |
| Epsilon decay         | 0.995 per episode |
| Batch size            | 64                |
| Replay buffer size    | 50,000            |
| Target network update | every 10 episodes |

---

## Results

Training over **600 episodes** on CPU:

| Episode | Avg Reward (100 ep) | Status                      |
|---------|---------------------|-----------------------------|
| 0       | -108                | Crashes every time          |
| 200     | -59                 | Starting to stabilize       |
| 300     | +35                 | First positive reward       |
| 450     | +111                | Learning to land            |
| 500     | +154                | Frequent landings           |
| 600     | +185                | Close to success threshold  |

**Demo performance (5 episodes after training):**

| Episode | Reward    |
|---------|-----------|
| 1       | 205.8 ✅ |
| 2       | 265.1 ✅ |
| 3       | 254.5 ✅ |
| 4       | 269.5 ✅ |
| 5       | 244.4 ✅ |
| **Average** | **247.8** |

---

## Visualizations

### Training Curve
![Training Results](images/training_results.png)

### Agent in Action
![Lunar Lander Agent](images/lunar_lander_agent.gif)

---

## Limitations

- Training was conducted on a limited number of episodes (600).
- Performance may vary depending on random initialization and environment conditions.
- The agent has not been extensively evaluated across multiple independent runs.
- The average training reward remained slightly below the target threshold.

---

## Project Structure

```
lunar-lander-dqn/
├── notebooks/
│   └── lunar_lander_dqn.ipynb   # Full experiment notebook
├── images/
│   ├── training_results.png
│   └── lunar_lander_agent.gif
├── models/
│   └── dqn_lunarlander.pth      # Trained model weights
├── README.md
└── requirements.txt
```

---

## How to Run

```bash
git clone https://github.com/ZinebYasmine/lunar-lander-dqn.git
cd lunar-lander-dqn
pip install -r requirements.txt
jupyter notebook notebooks/lunar_lander_dqn.ipynb
```

To load the pre-trained model directly:

```python
import torch
model = DQN(state_size=8, action_size=4)
model.load_state_dict(torch.load('models/dqn_lunarlander.pth'))
model.eval()
```

---

## Requirements

```
torch
gymnasium[box2d]
matplotlib
imageio
numpy
```

---

## Author

**Zineb Yasmine Benchiheub**
5th-year Software Engineering Student — ESI Algiers
[LinkedIn](https://www.linkedin.com/in/benchiheub-zinebyasmine-7b0981340) • [GitHub](https://github.com/ZinebYasmine)
