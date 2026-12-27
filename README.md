# Football RL - Reinforcement Learning Soccer Agent

A reinforcement learning project that trains DQN-based agents to play a grid-based soccer game. The project includes training code (Jupyter notebook) and a PyGame visualization tool to watch trained agents play.

## Project Structure

- `models training.ipynb` - Training notebook for DQN, Double DQN, and Dueling DQN agents
- `FB_Agent_nb.ipynb` - Additional agent notebook
- `football_visualizations.ipynb` - Visualizations of training results
- `football_rl_pygame.py` - Visualization tool to watch trained agents play
- `all_models/` - Saved model checkpoints (`.pt` format) and training history
- `Reports/` - Project reports

## Requirements

### For Training
- Python 3.8+
- PyTorch
- NumPy
- Matplotlib
- Gymnasium

### For Visualization
- Python 3.8+
- PyTorch
- NumPy
- PyGame

Install dependencies:
```bash
pip install torch numpy matplotlib gymnasium pygame
```

## Training

The training notebook implements a 4-stage curriculum with increasing difficulty:

**Stage 1**: 1 defender, 1 teammate, defender skill 0.15  
**Stage 2**: 1 defender, 1 teammate, defender skill 0.40  
**Stage 3**: 2 defenders, 1 teammate, defender skill 0.55  
**Stage 4**: 2 defenders, 2 teammates, defender skill 0.75

Three DQN variants are trained:
- **DQN** - Standard Deep Q-Network
- **DoubleDQN** - Double DQN (reduces overestimation)
- **DuelingDQN** - Dueling architecture (separate value/advantage streams)

Each model saves two checkpoints per stage:
- `{MODEL}_stage{N}_best.pt` - Best performing checkpoint
- `{MODEL}_stage{N}_final.pt` - Final checkpoint after all episodes

Total: 24 checkpoint files (3 models × 4 stages × 2 variants)

## Running the Visualization

Place checkpoint files in the same directory as `football_rl_pygame.py`, then run:

```bash
python football_rl_pygame.py
```

The script will automatically detect and load available checkpoints.

### Controls

- **M** - Cycle through available model checkpoints
- **1** - Slow speed (2 FPS)
- **2** - Normal speed (4 FPS)
- **3** - Fast speed (16 FPS)
- **R** - Restart current episode
- **ESC / Q** - Quit

### What You'll See

- **Green player** - Your DQN agent (autonomous)
- **Blue players** - Teammates (AI-controlled)
- **Red players** - Defenders (AI-controlled, stochastic based on defender_skill)
- **White ball** - Ball possession indicator
- **Right panel** - Live statistics, Q-values, reward graph

The terminal prints Q-values for every action at every step, showing the agent's decision-making process.

## Game Rules

**Objective**: Score a goal by reaching the goal area on the right side of the field while holding the ball.

**Actions**:
- Up / Down / Left / Right - Move one grid cell
- Shoot - Attempt to score (succeeds if in goal area)
- Pass - Pass to nearby teammate

**Rewards**:
- +170 for scoring a goal
- -10 for getting caught by a defender
- Small positive reward for moving toward goal
- Small negative reward for being near defenders
- Penalty for failed shoot/pass attempts

**Episode ends when**:
- Agent scores (goal)
- Defender catches the ball holder (caught)
- Maximum steps reached (truncated)

## Environment Details

**Grid**: 20x20 cells  
**Observation size**: 14-dimensional vector (fixed across all stages)
- Player position (2)
- Teammate positions (4, padded to 2 teammates)
- Defender positions (4, padded to 2 defenders)
- Goal information (3)
- Possession flag (1)

**Action space**: 6 discrete actions  
**Max steps per episode**: 200-350 (varies by stage)

## Checkpoint Naming Convention

Filenames follow this pattern:
```
{ARCHITECTURE}_stage{STAGE}_{VARIANT}.pt
```

Examples:
- `DQN_stage1_best.pt`
- `DoubleDQN_stage3_final.pt`
- `DuelingDQN_stage4_best.pt`

The visualization tool automatically parses these filenames to:
- Load the correct neural network architecture
- Configure the environment with the right curriculum settings
- Display stage information in the UI

## Technical Notes

### Observation Padding
All models were trained with a fixed observation size of 14, regardless of the actual number of defenders/teammates in each stage. The environment pads unused entity slots with zeros. This ensures checkpoint compatibility across all stages.

### Defender Behavior
Defenders use a stochastic policy controlled by `defender_skill`:
- With probability `defender_skill`: move greedily toward the ball holder
- Otherwise: move randomly

Higher stages have more skilled defenders that are harder to evade.

### Network Architectures

**DQN / DoubleDQN**:
```
Linear(14 -> 128) -> ReLU
Linear(128 -> 256) -> ReLU
Linear(256 -> 128) -> ReLU
Linear(128 -> 6)
```

**DuelingDQN**:
```
Feature layer: Linear(14 -> 128) -> ReLU -> Linear(128 -> 256) -> ReLU
Value stream: Linear(256 -> 128) -> ReLU -> Linear(128 -> 1)
Advantage stream: Linear(256 -> 128) -> ReLU -> Linear(128 -> 6)
Q(s,a) = V(s) + (A(s,a) - mean(A(s,:)))
```