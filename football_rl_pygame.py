"""
⚽ Football RL — Evaluation Viewer
====================================
Watch your trained DQN / DoubleDQN / DuelingDQN agent play autonomously.
Supports all 24 checkpoints across 3 model types × 4 stages × 2 variants.

Controls
--------
  M            →  Cycle through available models in current directory
  1 / 2 / 3   →  Speed: SLOW / NORMAL / FAST
  R            →  Restart episode
  ESC / Q      →  Quit

Speed levels
------------
  1 = 2 FPS   (SLOW)
  2 = 4 FPS   (NORMAL)
  3 = 16 FPS  (FAST)

MODEL FILE NAMES EXPECTED
--------------------------
  DQN_stage1_best.pt        DQN_stage1_final.pt
  DQN_stage2_best.pt        DQN_stage2_final.pt
  DQN_stage3_best.pt        DQN_stage3_final.pt
  DQN_stage4_best.pt        DQN_stage4_final.pt
  DoubleDQN_stage1_best.pt  DoubleDQN_stage1_final.pt
  ...
  DuelingDQN_stage4_best.pt DuelingDQN_stage4_final.pt

Place checkpoints in the same directory as this script (or set MODEL_PATH).
"""

import sys, os, math, random, re
from collections import deque
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pygame
import pygame.gfxdraw

# ── PyTorch ──────────────────────────────────────────────────────────────────
try:
    import torch
    import torch.nn as nn
    TORCH_OK = True
except ImportError:
    TORCH_OK = False
    print("[!] PyTorch not installed  →  pip install torch")
    print("    Agent will run as RANDOM (no model).")


# ============================================================================
# ███  CONFIGURATION  ████████████████████████████████████████████████████████
# ============================================================================

# Set to a specific checkpoint path, or None to auto-detect from script directory.
# Example: MODEL_PATH = r"C:\Users\you\models\DoubleDQN_stage4_best.pt"
MODEL_PATH: Optional[str] = r"C:\Users\nselg\Desktop\New folder\RL_project\code\all_models\DuelingDQN_stage3_final.pt"

# Speed presets  (key → FPS)
SPEED_LEVELS = {pygame.K_1: 2, pygame.K_2: 4, pygame.K_3: 16}
SPEED_LABELS = {2: "SLOW", 4: "NORMAL", 16: "FAST"}
DEFAULT_FPS  = 4

# Action names
ACTION_NAMES = {0: "up", 1: "down", 2: "left", 3: "right", 4: "shoot", 5: "pass"}

# ============================================================================
# OBSERVATION SIZE — FIXED AT 14 (matches training: MAX_DEF=2, MAX_TMM=2)
# obs = 2 (player) + 2*2 (teammates) + 2*2 (defenders) + 3 (goal) + 1 (poss)
# ============================================================================
OBS_SIZE   = 14   # NEVER changes — all checkpoints were trained with this
N_ACTIONS  = 6
MAX_DEF    = 2    # padding constant used during training
MAX_TMM    = 2    # padding constant used during training
GRID_SIZE  = 20

# ============================================================================
# CURRICULUM STAGES  (mirrors notebook exactly)
# ============================================================================
CURRICULUM = {
    1: dict(n_def=1, n_tmm=1, defender_skill=0.15, max_steps=200,
            name="Stage 1 — 1 def, 1 tmm, skill=0.15"),
    2: dict(n_def=1, n_tmm=1, defender_skill=0.40, max_steps=250,
            name="Stage 2 — 1 def, 1 tmm, skill=0.40"),
    3: dict(n_def=2, n_tmm=1, defender_skill=0.55, max_steps=300,
            name="Stage 3 — 2 def, 1 tmm, skill=0.55"),
    4: dict(n_def=2, n_tmm=2, defender_skill=0.75, max_steps=350,
            name="Stage 4 — 2 def, 2 tmm, skill=0.75"),
}


# ============================================================================
# CHECKPOINT REGISTRY — maps filename patterns → (arch, stage)
# ============================================================================
CHECKPOINT_PATTERN = re.compile(
    r"(DQN|DoubleDQN|DuelingDQN)_stage(\d)_(best|final)\.pt$",
    re.IGNORECASE,
)

def parse_checkpoint_name(path: str):
    """
    Returns (arch_type, stage_int) from a filename like DoubleDQN_stage3_best.pt
    arch_type is one of: 'DQN', 'DoubleDQN', 'DuelingDQN'
    Returns (None, None) if the filename doesn't match.
    """
    fname = os.path.basename(path)
    m = CHECKPOINT_PATTERN.match(fname)
    if not m:
        return None, None
    raw_arch = m.group(1)
    stage    = int(m.group(2))
    # Normalise capitalisation
    arch_map = {"dqn": "DQN", "doubledqn": "DoubleDQN", "duelingdqn": "DuelingDQN"}
    arch = arch_map.get(raw_arch.lower(), raw_arch)
    return arch, stage


def discover_checkpoints(directory: str) -> List[str]:
    """Return sorted list of recognised .pt checkpoint files in *directory*."""
    found = []
    try:
        for fname in os.listdir(directory):
            if fname.endswith(".pt") or fname.endswith(".pth"):
                arch, stage = parse_checkpoint_name(fname)
                if arch is not None:
                    found.append(os.path.join(directory, fname))
    except OSError:
        pass
    # Sort by arch, then stage, then variant
    found.sort(key=lambda p: (
        ["DQN", "DoubleDQN", "DuelingDQN"].index(parse_checkpoint_name(p)[0])
        if parse_checkpoint_name(p)[0] in ["DQN", "DoubleDQN", "DuelingDQN"] else 99,
        parse_checkpoint_name(p)[1] or 0,
        os.path.basename(p),
    ))
    return found


# ============================================================================
# ENVIRONMENT  (mirrors notebook exactly, with defender_skill support)
# ============================================================================

@dataclass
class Entity:
    row: int
    col: int


class FootballEnv:
    N_ACTIONS = 6
    STEP_SIZE = 1

    def __init__(self,
                 grid_size:      int   = 20,
                 n_def:          int   = 2,
                 n_tmm:          int   = 2,
                 max_steps:      int   = 300,
                 defender_skill: float = 0.75,
                 pass_cooldown:  int   = 3):
        self.H = self.W      = grid_size
        # Actual counts used in a given episode
        self.n_def           = n_def
        self.n_tmm           = n_tmm
        # Padding counters — ALWAYS set to MAX to keep obs_size=14
        self.max_def         = MAX_DEF
        self.max_tmm         = MAX_TMM
        self.max_steps       = max_steps
        self.defender_skill  = float(np.clip(defender_skill, 0.0, 1.0))
        self.pass_cooldown   = pass_cooldown
        self.step_count      = 0
        self._pass_cooldown_counter = 0

    @property
    def obs_size(self) -> int:
        # Fixed at 14 regardless of actual n_def / n_tmm
        return 2 + 2 * self.max_tmm + 2 * self.max_def + 3 + 1

    # ── reset ──────────────────────────────────────────────────────────────
    def reset(self, seed=None):
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        self.step_count = 0
        self._pass_cooldown_counter = 0

        goal_half         = 3
        self._goal_center = self.H // 2
        self._goal_half_w = goal_half
        self.goal_rows    = list(range(self._goal_center - goal_half,
                                       self._goal_center + goal_half + 1))
        self.goal_col     = self.W - 1

        self.player = self._rand_pos('left')

        self.teammates: List[Entity] = []
        for _ in range(self.n_tmm):
            while True:
                t = self._rand_pos('left')
                if self._dist(t, self.player) > 2:
                    self.teammates.append(t)
                    break

        self.defenders: List[Entity] = []
        for _ in range(self.n_def):
            while True:
                d = self._rand_pos('right')
                if self._dist(d, self.player) > 5:
                    self.defenders.append(d)
                    break

        self.possession = 'player'
        return self._get_obs(), {}

    # ── helpers ────────────────────────────────────────────────────────────
    def _rand_pos(self, half='full') -> Entity:
        if   half == 'left':  cr = (0, self.W // 2)
        elif half == 'right': cr = (self.W // 2, self.W)
        else:                 cr = (0, self.W)
        return Entity(random.randint(0, self.H - 1),
                      random.randint(cr[0], cr[1] - 1))

    def _clamp(self, v, lo, hi):  return max(lo, min(hi, v))

    def _dist(self, a: Entity, b: Entity) -> float:
        return abs(a.row - b.row) + abs(a.col - b.col)

    def _dist_to_goal_region(self, e: Entity) -> float:
        cd = abs(e.col - self.goal_col)
        rd = 0 if e.row in self.goal_rows \
               else min(abs(e.row - r) for r in self.goal_rows)
        return cd + rd

    def _potential(self, holder: Entity) -> float:
        return -self._dist_to_goal_region(holder) / (self.H + self.W)

    def _move(self, entity: Entity, action: int):
        dr, dc = [(-1,0),(1,0),(0,-1),(0,1)][action]
        entity.row = self._clamp(entity.row + dr, 0, self.H - 1)
        entity.col = self._clamp(entity.col + dc, 0, self.W - 1)

    def _defender_step(self, defender: Entity, holder: Entity):
        """Stochastic defender exactly as in notebook training."""
        if random.random() > self.defender_skill:
            dr, dc = [(-1,0),(1,0),(0,-1),(0,1)][random.randint(0, 3)]
            defender.row = self._clamp(defender.row + dr, 0, self.H - 1)
            defender.col = self._clamp(defender.col + dc, 0, self.W - 1)
            return
        best, best_s = None, float('inf')
        for a in range(4):
            dr, dc = [(-1,0),(1,0),(0,-1),(0,1)][a]
            nr = self._clamp(defender.row + dr, 0, self.H - 1)
            nc = self._clamp(defender.col + dc, 0, self.W - 1)
            s  = (abs(nr - holder.row) + abs(nc - holder.col)
                  + 0.3 * (abs(nr - self._goal_center) + abs(nc - self.goal_col)))
            if s < best_s:
                best_s = s; best = (nr, nc)
        if best:
            defender.row, defender.col = best

    def _teammate_step(self, t: Entity):
        THREAT = 3
        nd, md = None, float('inf')
        if self.defenders:
            nd = min(self.defenders, key=lambda d: self._dist(t, d))
            md = self._dist(t, nd)
        if nd is not None and md <= THREAT:
            dr = int(np.sign(t.row - nd.row))
            dc = int(np.sign(t.col - nd.col))
            if dr == 0 and dc == 0:
                dr, dc = random.choice([(-1,0),(1,0),(0,-1),(0,1)])
            elif dr == 0: dr = random.choice([-1, 1])
            elif dc == 0: dc = random.choice([-1, 1])
            if abs((t.row+dr) - nd.row) >= abs((t.col+dc) - nd.col):
                t.row = self._clamp(t.row + dr, 0, self.H - 1)
            else:
                t.col = self._clamp(t.col + dc, 0, self.W - 1)
        else:
            dr = int(np.sign(self._goal_center - t.row))
            dc = int(np.sign(self.goal_col     - t.col))
            if abs(self._goal_center - t.row) >= abs(self.goal_col - t.col):
                t.row = self._clamp(t.row + dr, 0, self.H - 1)
            else:
                t.col = self._clamp(t.col + dc, 0, self.W - 1)

    def _get_obs(self) -> np.ndarray:
        """
        Always returns a vector of length OBS_SIZE (14).
        Unused teammate/defender slots are padded with 0.0.
        """
        feats = [self.player.row / self.H, self.player.col / self.W]
        for i in range(self.max_tmm):           # always max_tmm=2 iterations
            if i < len(self.teammates):
                feats += [self.teammates[i].row / self.H,
                          self.teammates[i].col / self.W]
            else:
                feats += [0., 0.]
        for i in range(self.max_def):           # always max_def=2 iterations
            if i < len(self.defenders):
                feats += [self.defenders[i].row / self.H,
                          self.defenders[i].col / self.W]
            else:
                feats += [0., 0.]
        feats += [self._goal_center / self.H,
                  self.goal_col     / self.W,
                  self._goal_half_w / self.H]
        feats += [1. if self.possession == 'player' else 0.]
        return np.array(feats, dtype=np.float32)

    def step(self, action: int):
        self.step_count += 1
        if self._pass_cooldown_counter > 0:
            self._pass_cooldown_counter -= 1

        reward     = -0.1
        terminated = False
        truncated  = False
        info       = {"goal": False, "caught": False}

        holder     = (self.player if self.possession == 'player'
                      else self.teammates[self.possession])
        phi_before = self._potential(holder)

        if action < 4:
            self._move(holder, action)
        elif action == 4:   # shoot
            if holder.row in self.goal_rows and holder.col >= self.W - 4:
                reward += 170.; terminated = True; info["goal"] = True
            else:
                reward -= 7.
        elif action == 5:   # pass
            if self._pass_cooldown_counter > 0:
                reward -= 1.
            else:
                PASS_RANGE = 4; valid = []
                if (self.possession != 'player'
                        and self._dist(holder, self.player) <= PASS_RANGE):
                    valid.append(('player', self.player))
                for i, t in enumerate(self.teammates):
                    if (self.possession != i
                            and self._dist(holder, t) <= PASS_RANGE):
                        valid.append((i, t))
                if valid:
                    cid, _ = random.choice(valid)
                    self.possession = 'player' if cid == 'player' else int(cid)
                    reward += 1.; self._pass_cooldown_counter = self.pass_cooldown
                else:
                    reward -= 2.

        new_holder = (self.player if self.possession == 'player'
                      else self.teammates[self.possession])
        reward += 5. * (self._potential(new_holder) - phi_before)

        order = list(range(len(self.teammates))); random.shuffle(order)
        for i in order:
            if self.possession != i:
                self._teammate_step(self.teammates[i])
        if self.possession != 'player':
            self._teammate_step(self.player)

        for d in self.defenders:
            self._defender_step(d, new_holder)

        for d in self.defenders:
            if d.row == new_holder.row and d.col == new_holder.col:
                reward -= 10.; terminated = True; info["caught"] = True; break

        if not terminated:
            for d in self.defenders:
                reward -= 0.3 / (1. + self._dist(new_holder, d))

        if self.step_count >= self.max_steps:
            truncated = True

        return self._get_obs(), reward, terminated, truncated, info


# ============================================================================
# NEURAL NETWORK ARCHITECTURES (exact copies from notebook)
# ============================================================================
if TORCH_OK:

    class DQNNetwork(nn.Module):
        """Standard DQN — fully-connected."""
        def __init__(self, state_dim: int, action_dim: int):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(state_dim, 128), nn.ReLU(),
                nn.Linear(128, 256),       nn.ReLU(),
                nn.Linear(256, 128),       nn.ReLU(),
                nn.Linear(128, action_dim),
            )
        def forward(self, x):
            return self.net(x)

    class DoubleDQNNetwork(nn.Module):
        """Double DQN — same architecture as DQN; difference is in update rule."""
        def __init__(self, state_dim: int, action_dim: int):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(state_dim, 128), nn.ReLU(),
                nn.Linear(128, 256),       nn.ReLU(),
                nn.Linear(256, 128),       nn.ReLU(),
                nn.Linear(128, action_dim),
            )
        def forward(self, x):
            return self.net(x)

    class DuelingDQNNetwork(nn.Module):
        """Dueling DQN — separate Value and Advantage streams."""
        def __init__(self, state_dim: int, action_dim: int):
            super().__init__()
            self.feature_layer = nn.Sequential(
                nn.Linear(state_dim, 128), nn.ReLU(),
                nn.Linear(128, 256),       nn.ReLU(),
            )
            self.value_stream = nn.Sequential(
                nn.Linear(256, 128), nn.ReLU(),
                nn.Linear(128, 1),
            )
            self.advantage_stream = nn.Sequential(
                nn.Linear(256, 128), nn.ReLU(),
                nn.Linear(128, action_dim),
            )
        def forward(self, x):
            features   = self.feature_layer(x)
            values     = self.value_stream(features)
            advantages = self.advantage_stream(features)
            return values + (advantages - advantages.mean(dim=1, keepdim=True))

    ARCH_MAP = {
        "DQN":       DQNNetwork,
        "DoubleDQN": DoubleDQNNetwork,
        "DuelingDQN": DuelingDQNNetwork,
    }

else:
    ARCH_MAP = {}


# ============================================================================
# MODEL LOADING
# ============================================================================

def _infer_arch_from_state_dict(sd: dict) -> Optional[str]:
    """
    Guess architecture from state-dict keys when filename doesn't tell us.
    DQN / DoubleDQN both have 'net.*' keys.
    DuelingDQN has 'feature_layer.*', 'value_stream.*', 'advantage_stream.*'.
    """
    keys = set(sd.keys())
    if any(k.startswith("feature_layer") for k in keys):
        return "DuelingDQN"
    if any(k.startswith("net.") for k in keys):
        # Both DQN and DoubleDQN look identical; default to DQN
        return "DQN"
    return None


def load_agent(path: str, arch_hint: Optional[str] = None):
    """
    Load a policy network from *path*.
    Returns (net, arch_type, stage, loaded_ok).

    Handles:
    - Raw state-dict checkpoints
    - Wrapped dicts with 'policy_net' key  (as saved by the training notebook)
    - Wrapped dicts with 'state_dict' key  (alternative convention)
    - Observation-size mismatches  (auto-detected & reported)
    - Architecture mismatches      (auto-inferred from state-dict keys)
    - strict=False loading with full key diagnostics
    """
    print("\n" + "="*62)
    print("  MODEL LOADING DIAGNOSTICS")
    print("="*62)

    if not TORCH_OK:
        print("  [FAIL] PyTorch is not installed.")
        print("         Install it:  pip install torch")
        print("="*62 + "\n")
        return None, None, None, False

    print(f"  PyTorch version : {torch.__version__}")
    print(f"  Path            : {path}")

    if not os.path.isfile(path):
        print(f"  [FAIL] File does not exist: {path}")
        print("="*62 + "\n")
        return None, None, None, False

    print(f"  File size       : {os.path.getsize(path):,} bytes")

    # ── Parse filename for arch + stage ─────────────────────────────────────
    arch_from_name, stage_from_name = parse_checkpoint_name(path)
    arch  = arch_from_name or arch_hint
    stage = stage_from_name

    print(f"  Arch (filename) : {arch_from_name or '(not detected)'}")
    print(f"  Stage (filename): {stage_from_name or '(not detected)'}")

    # ── torch.load ───────────────────────────────────────────────────────────
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        # weights_only not supported in older PyTorch versions
        try:
            ckpt = torch.load(path, map_location="cpu")
        except Exception as e:
            print(f"  [FAIL] torch.load error: {e}")
            print("="*62 + "\n")
            return None, None, None, False
    except Exception as e:
        print(f"  [FAIL] torch.load error: {e}")
        print("="*62 + "\n")
        return None, None, None, False

    # ── Unwrap checkpoint dict ────────────────────────────────────────────────
    if isinstance(ckpt, dict):
        top_keys = list(ckpt.keys())
        print(f"  Checkpoint keys : {top_keys}")

        if "policy_net" in ckpt:
            sd = ckpt["policy_net"]
            print("  Using           : ckpt['policy_net']")
        elif "state_dict" in ckpt:
            sd = ckpt["state_dict"]
            print("  Using           : ckpt['state_dict']")
        elif any(k.startswith("net.") or k.startswith("feature_layer")
                  or k.startswith("value_stream") or k.startswith("advantage_stream")
                  for k in top_keys):
            # It IS the state-dict itself
            sd = ckpt
            print("  Using           : raw state_dict (top-level dict)")
        else:
            # Unknown structure — try as raw state-dict anyway
            sd = ckpt
            print("  Using           : raw state_dict (unrecognised wrapper; trying anyway)")

        for info_key in ("epsilon", "steps_done", "stage"):
            if info_key in ckpt:
                print(f"  {info_key:<15} : {ckpt[info_key]}")
    else:
        # Not a dict → probably an OrderedDict / module saved directly
        sd = ckpt
        print("  Checkpoint type : non-dict (OrderedDict or raw module)")

    # ── Infer arch from state-dict if still unknown ───────────────────────────
    if arch is None:
        arch = _infer_arch_from_state_dict(sd)
        print(f"  Arch (inferred) : {arch or '(unknown — defaulting to DQN)'}")
        arch = arch or "DQN"

    # ── Validate obs_size from first Linear layer ─────────────────────────────
    # Find the weight of the first linear layer
    first_weight_key = None
    for k in sd.keys():
        if k.endswith(".weight") or k == "weight":
            first_weight_key = k
            break

    if first_weight_key is not None:
        saved_obs = sd[first_weight_key].shape[1]
        print(f"  Saved obs_size  : {saved_obs}  (expected {OBS_SIZE})")
        if saved_obs != OBS_SIZE:
            print(f"  [WARN] Obs-size mismatch!  saved={saved_obs}  runtime={OBS_SIZE}")
            print(f"         This checkpoint was trained with a different obs_size.")
            print(f"         Loading will proceed with strict=False (partial load).")

    # ── Build network ─────────────────────────────────────────────────────────
    NetClass = ARCH_MAP.get(arch)
    if NetClass is None:
        print(f"  [FAIL] Unknown architecture: {arch}")
        print("="*62 + "\n")
        return None, arch, stage, False

    print(f"  Building net    : {arch}(state_dim={OBS_SIZE}, action_dim={N_ACTIONS})")
    net = NetClass(OBS_SIZE, N_ACTIONS)

    # ── load_state_dict with diagnostics ─────────────────────────────────────
    try:
        missing, unexpected = net.load_state_dict(sd, strict=False)
        if missing:
            print(f"  Missing keys    : {missing}")
        if unexpected:
            print(f"  Unexpected keys : {unexpected}")
        if not missing and not unexpected:
            print("  State-dict      : PERFECT match ✓")
        elif missing and not unexpected:
            print(f"  State-dict      : {len(missing)} missing keys (partial load)")
        else:
            print(f"  State-dict      : {len(missing)} missing, "
                  f"{len(unexpected)} unexpected (partial load)")
    except Exception as e:
        print(f"  [FAIL] load_state_dict: {e}")
        print("="*62 + "\n")
        return None, arch, stage, False

    net.eval()

    # ── Sanity forward pass ───────────────────────────────────────────────────
    try:
        dummy = torch.zeros(1, OBS_SIZE)
        with torch.no_grad():
            out = net(dummy)
        print(f"  Forward check   : {tuple(dummy.shape)} → {tuple(out.shape)}  ✓")
        print(f"  Q (zero obs)    : {out.numpy().round(3)}")
    except Exception as e:
        print(f"  [FAIL] Forward pass error: {e}")
        print("="*62 + "\n")
        return None, arch, stage, False

    print(f"\n  ✅  {arch} stage {stage} LOADED SUCCESSFULLY")
    print("="*62 + "\n")
    return net, arch, stage, True


def agent_action_with_qvalues(net, obs: np.ndarray):
    """Returns (action_int, q_values_np). Falls back to random if net is None."""
    if net is None or not TORCH_OK:
        return random.randint(0, N_ACTIONS - 1), None
    with torch.no_grad():
        t  = torch.FloatTensor(obs).unsqueeze(0)
        qv = net(t)
    return int(qv.argmax().item()), qv.numpy()[0]


# ============================================================================
# COLOURS
# ============================================================================
C = {
    "bg":           (15,  20,  30),
    "panel_bg":     (20,  26,  40),
    "panel_border": (50,  65, 100),
    "grass_dark":   (28,  85,  28),
    "grass_light":  (38, 120,  38),
    "line":         (220, 220, 220),
    "net_post":     (235, 235, 235),
    "net_string":   (180, 180, 180),
    "agent":        ( 40, 220, 100),
    "teammate":     ( 30, 160, 220),
    "defender_ai":  (220,  60,  60),
    "white":        (255, 255, 255),
    "text_hi":      (200, 240, 255),
    "text_lo":      (110, 140, 180),
    "reward_pos":   ( 80, 220, 130),
    "reward_neg":   (220,  80,  80),
    "accent":       ( 80, 140, 255),
    "gold":         (255, 210,  60),
    "graph_zero":   ( 70,  80, 100),
    "red_flash":    (255,  50,  50),
    "green_flash":  ( 50, 255, 100),
    "speed_on":     ( 80, 220, 130),
    "speed_off":    ( 55,  70,  95),
    "qval_pos":     ( 80, 200, 120),
    "qval_neg":     (200,  80,  80),
    "qval_best":    (255, 220,  50),
    "random_warn":  (255, 100,  50),
    "cycle_hi":     (180, 100, 255),
}


# ============================================================================
# DRAWING HELPERS
# ============================================================================

def draw_rounded_rect(surf, rect, color, radius=8, border=0, border_color=None):
    pygame.draw.rect(surf, color, rect, border_radius=radius)
    if border:
        pygame.draw.rect(surf, border_color or color, rect, border,
                         border_radius=radius)


def lerp_color(a, b, t):
    return tuple(int(a[i] + (b[i]-a[i])*t) for i in range(3))


def draw_grass(surf, x, y, w, h, grid_h):
    sh = max(1, h // grid_h)
    for row in range(grid_h):
        ry  = y + row * sh
        rh  = min(sh, y + h - ry)
        col = C["grass_dark"] if row % 2 == 0 else C["grass_light"]
        pygame.draw.rect(surf, col, (x, ry, w, rh))


def draw_field_lines(surf, x, y, w, h):
    cx = x + w // 2
    pygame.draw.line(surf, C["line"], (cx, y), (cx, y+h), 2)
    r = min(w, h) // 10
    pygame.draw.circle(surf, C["line"], (cx, y+h//2), r, 2)
    pygame.draw.circle(surf, C["line"], (cx, y+h//2), 3)
    pbw = w // 5; pbh = h * 7 // 20
    pygame.draw.rect(surf, C["line"], (x+w-pbw, y+h//2-pbh//2, pbw, pbh), 2)
    pygame.draw.rect(surf, C["line"], (x,        y+h//2-pbh//2, pbw, pbh), 2)
    pygame.draw.rect(surf, C["line"], (x, y, w, h), 2)


def draw_goal_and_net(surf, x, y, w, h, grid_size, goal_rows, goal_col):
    cell_w = w / grid_size
    cell_h = h / grid_size
    goal_x    = x + goal_col * cell_w
    goal_y    = y + goal_rows[0] * cell_h
    goal_h_px = len(goal_rows) * cell_h
    net_depth = cell_w * 1.3
    POST      = 4

    nw = int(net_depth) + 2
    nh = int(goal_h_px) + 2
    net = pygame.Surface((nw, nh), pygame.SRCALPHA)
    SC  = (*C["net_string"], 155)
    H_STRINGS = 10; V_STRINGS = 6
    for i in range(H_STRINGS + 1):
        ny = int(i * nh / H_STRINGS)
        pygame.draw.line(net, SC, (0, ny), (nw-1, ny), 1)
    for i in range(V_STRINGS + 1):
        frac  = i / V_STRINGS
        nx    = int(frac * nw)
        taper = int(frac * goal_h_px * 0.15)
        pygame.draw.line(net, SC, (nx, taper), (nx, nh - taper), 1)
    taper_top = int(1 * goal_h_px * 0.15)
    pygame.draw.line(net, SC, (0, 0),    (nw-1, taper_top),       1)
    pygame.draw.line(net, SC, (0, nh-1), (nw-1, nh-1-taper_top),  1)
    surf.blit(net, (int(goal_x + cell_w - 1), int(goal_y)))

    pc         = C["net_post"]
    back_taper = int(goal_h_px * 0.15)
    pygame.draw.rect(surf, pc,
                     (int(goal_x + cell_w - POST//2), int(goal_y),
                      POST, int(goal_h_px)))
    pygame.draw.rect(surf, pc,
                     (int(goal_x + cell_w + net_depth - POST//2),
                      int(goal_y + back_taper), POST,
                      int(goal_h_px - 2*back_taper)))
    pygame.draw.line(surf, pc,
                     (int(goal_x + cell_w), int(goal_y)),
                     (int(goal_x + cell_w + net_depth), int(goal_y + back_taper)), POST)
    pygame.draw.line(surf, pc,
                     (int(goal_x + cell_w), int(goal_y + goal_h_px)),
                     (int(goal_x + cell_w + net_depth),
                      int(goal_y + goal_h_px - back_taper)), POST)


def draw_player_figure(surf, cx, cy, jersey_color, label,
                        has_ball=False, font_sm=None, scale=1.0):
    s = scale
    sh = pygame.Surface((int(24*s), int(8*s)), pygame.SRCALPHA)
    pygame.draw.ellipse(sh, (0,0,0,55), sh.get_rect())
    surf.blit(sh, (int(cx-12*s), int(cy+18*s)))

    lg = (30, 30, 70)
    pygame.draw.line(surf, lg, (int(cx-4*s), int(cy+8*s)),
                     (int(cx-7*s), int(cy+20*s)), max(1, int(3*s)))
    pygame.draw.line(surf, lg, (int(cx+4*s), int(cy+8*s)),
                     (int(cx+7*s), int(cy+20*s)), max(1, int(3*s)))
    bt = (20, 20, 50)
    pygame.draw.ellipse(surf, bt, (int(cx-10*s), int(cy+18*s), int(8*s), int(4*s)))
    pygame.draw.ellipse(surf, bt, (int(cx+3*s),  int(cy+18*s), int(8*s), int(4*s)))

    body = pygame.Rect(int(cx-7*s), int(cy-5*s), int(14*s), int(14*s))
    draw_rounded_rect(surf, body, jersey_color, radius=int(4*s))
    pygame.draw.rect(surf, (0,0,0), body, 1, border_radius=int(4*s))
    stripe  = pygame.Rect(int(cx-7*s), int(cy), int(14*s), int(4*s))
    brighter = tuple(min(255, c+50) for c in jersey_color)
    pygame.draw.rect(surf, brighter, stripe)

    if has_ball:
        pygame.draw.line(surf, jersey_color, (int(cx-7*s), int(cy+2*s)),
                         (int(cx-16*s), int(cy+10*s)), max(1, int(3*s)))
        pygame.draw.line(surf, jersey_color, (int(cx+7*s), int(cy+2*s)),
                         (int(cx+16*s), int(cy+10*s)), max(1, int(3*s)))
    else:
        pygame.draw.line(surf, jersey_color, (int(cx-7*s), int(cy+2*s)),
                         (int(cx-13*s), int(cy-5*s)),  max(1, int(3*s)))
        pygame.draw.line(surf, jersey_color, (int(cx+7*s), int(cy+2*s)),
                         (int(cx+13*s), int(cy-5*s)),  max(1, int(3*s)))

    pygame.draw.circle(surf, (255,210,165), (int(cx), int(cy-13*s)), int(8*s))
    pygame.draw.circle(surf, (0,0,0),       (int(cx), int(cy-13*s)), int(8*s), 1)
    pygame.draw.arc(surf, (70,45,15),
                    pygame.Rect(int(cx-8*s), int(cy-21*s), int(16*s), int(12*s)),
                    0, math.pi, max(1, int(3*s)))

    if font_sm:
        lbl  = font_sm.render(label, True, (255,255,255))
        bw, bh = lbl.get_size()
        badge = pygame.Rect(int(cx-bw//2-3), int(cy-30*s-bh), bw+6, bh+2)
        draw_rounded_rect(surf, badge, (0,0,0), radius=3)
        surf.blit(lbl, (badge.x+3, badge.y+1))


def draw_ball(surf, cx, cy, r=6):
    gl = pygame.Surface((r*4, r*4), pygame.SRCALPHA)
    pygame.draw.circle(gl, (255,255,200,55), (r*2, r*2), r*2)
    surf.blit(gl, (cx-r*2, cy-r*2))
    pygame.draw.circle(surf, C["white"],  (cx, cy), r)
    pygame.draw.circle(surf, (30,30,30), (cx, cy), r, 1)
    for deg in [0, 72, 144, 216, 288]:
        ang = math.radians(deg)
        px  = int(cx + r*0.55*math.cos(ang))
        py  = int(cy + r*0.55*math.sin(ang))
        pygame.draw.circle(surf, (40,40,40), (px,py), max(2, r//3))


# ============================================================================
# STATUS PANEL
# ============================================================================

class StatusPanel:
    GRAPH_LEN = 80

    def __init__(self, x, y, w, h, fonts, model_ok: bool,
                 arch: Optional[str], stage: Optional[int],
                 checkpoint_list: List[str], current_idx: int):
        self.x = x; self.y = y; self.w = w; self.h = h
        self.fonts        = fonts
        self.model_ok     = model_ok
        self.arch         = arch or "?"
        self.stage        = stage
        self.ckpt_list    = checkpoint_list
        self.ckpt_idx     = current_idx

        self.reward_history: deque = deque([0.], maxlen=self.GRAPH_LEN)
        self.total_reward = 0.; self.step = 0
        self.last_action  = "—"; self.last_qvals = None
        self.goals = 0; self.caught = 0; self.episode = 1
        self.current_fps  = DEFAULT_FPS

    def update(self, reward, step, action_name, qvals,
               goal=False, caught=False):
        self.total_reward += reward
        self.reward_history.append(self.total_reward)
        self.step = step; self.last_action = action_name; self.last_qvals = qvals
        if goal:   self.goals   += 1
        if caught: self.caught  += 1

    def new_episode(self):
        self.total_reward = 0.; self.reward_history.clear()
        self.reward_history.append(0.); self.step = 0; self.episode += 1

    def refresh_model(self, model_ok, arch, stage, ckpt_idx):
        self.model_ok  = model_ok
        self.arch      = arch or "?"
        self.stage     = stage
        self.ckpt_idx  = ckpt_idx
        self.goals = 0; self.caught = 0; self.episode = 1
        self.new_episode()

    def _hdr(self, surf, txt, rx, ry):
        lbl = self.fonts['sm'].render(txt, True, C["text_lo"])
        surf.blit(lbl, (rx, ry))
        pygame.draw.line(surf, C["panel_border"],
                         (rx, ry+lbl.get_height()+2),
                         (rx+self.w-24, ry+lbl.get_height()+2), 1)
        return ry + lbl.get_height() + 8

    def draw(self, surf):
        draw_rounded_rect(surf, pygame.Rect(self.x, self.y, self.w, self.h),
                          C["panel_bg"], radius=12, border=1,
                          border_color=C["panel_border"])
        px = self.x + 12; py = self.y + 10

        # title
        t = self.fonts['title'].render("⚽  LIVE STATS", True, C["accent"])
        surf.blit(t, (px, py)); py += t.get_height() + 4

        # model status badge
        if self.model_ok:
            mb_col = C["reward_pos"]
            stage_name = (CURRICULUM[self.stage]['name']
                          if self.stage and self.stage in CURRICULUM
                          else f"stage {self.stage}")
            mb_txt = f"✓ {self.arch}  {stage_name}"
        else:
            mb_col = C["random_warn"]
            mb_txt = "⚠ RANDOM AGENT — no model loaded"
        mb = self.fonts['xs'].render(mb_txt, True, mb_col)
        surf.blit(mb, (px, py)); py += mb.get_height() + 2

        # checkpoint cycle hint
        if self.ckpt_list:
            fname = os.path.basename(self.ckpt_list[self.ckpt_idx])
            cyc   = self.fonts['xs'].render(
                f"[M] cycle  {self.ckpt_idx+1}/{len(self.ckpt_list)}: {fname}",
                True, C["cycle_hi"])
            surf.blit(cyc, (px, py)); py += cyc.get_height() + 6
        else:
            py += 6

        # obs size reminder
        obs_lbl = self.fonts['xs'].render(f"obs_size={OBS_SIZE}  actions={N_ACTIONS}",
                                           True, C["text_lo"])
        surf.blit(obs_lbl, (px, py)); py += obs_lbl.get_height() + 10

        # session
        py = self._hdr(surf, "SESSION", px, py)
        for line in [f"Episode  {self.episode}", f"Step     {self.step}"]:
            t2 = self.fonts['md'].render(line, True, C["text_hi"])
            surf.blit(t2, (px, py)); py += t2.get_height() + 4
        py += 8

        # reward
        py = self._hdr(surf, "REWARD", px, py)
        rcol = C["reward_pos"] if self.total_reward >= 0 else C["reward_neg"]
        rt   = self.fonts['big'].render(f"{self.total_reward:+.1f}", True, rcol)
        surf.blit(rt, (px, py)); py += rt.get_height() + 10

        # last action
        py = self._hdr(surf, "AGENT ACTION", px, py)
        surf.blit(self.fonts['md'].render(self.last_action.upper(), True, C["gold"]),
                  (px, py)); py += self.fonts['md'].get_height() + 10

        # Q-values
        py = self._hdr(surf, "Q-VALUES  (current step)", px, py)
        if self.last_qvals is not None:
            best_a   = int(np.argmax(self.last_qvals))
            bar_max_w = self.w - 80
            q_min    = float(self.last_qvals.min())
            q_max    = float(self.last_qvals.max())
            q_span   = max(q_max - q_min, 1e-6)
            for ai, qv in enumerate(self.last_qvals):
                a_name  = ACTION_NAMES[ai].ljust(6)
                is_best = (ai == best_a)
                lbl_col = C["qval_best"] if is_best else C["text_lo"]
                lbl     = self.fonts['xs'].render(f"{a_name}", True, lbl_col)
                surf.blit(lbl, (px, py))
                bar_fill = int((qv - q_min) / q_span * bar_max_w)
                bar_col  = (C["qval_best"] if is_best
                             else (C["qval_pos"] if qv >= 0 else C["qval_neg"]))
                pygame.draw.rect(surf, (30,35,50),
                                 (px+45, py+2, bar_max_w, 9), border_radius=3)
                if bar_fill > 0:
                    pygame.draw.rect(surf, bar_col,
                                     (px+45, py+2, bar_fill, 9), border_radius=3)
                qv_lbl = self.fonts['xs'].render(f"{qv:+.2f}", True, lbl_col)
                surf.blit(qv_lbl, (px+45+bar_max_w+4, py))
                py += 14
        else:
            surf.blit(self.fonts['xs'].render("(random agent — no Q-values)",
                                               True, C["random_warn"]), (px, py))
            py += 14
        py += 6

        # scoreboard
        py = self._hdr(surf, "SCOREBOARD", px, py)
        surf.blit(self.fonts['md'].render(f"Goals    {self.goals}", True, C["agent"]),
                  (px, py)); py += 20
        surf.blit(self.fonts['md'].render(f"Catches  {self.caught}", True, C["defender_ai"]),
                  (px, py)); py += 22

        # speed
        py = self._hdr(surf, "SPEED  ( 1 / 2 / 3 )", px, py)
        for fps_v, lbl in [(2, "1 – SLOW"), (4, "2 – NORMAL"), (16, "3 – FAST")]:
            col = C["speed_on"] if fps_v == self.current_fps else C["speed_off"]
            surf.blit(self.fonts['xs'].render(lbl, True, col), (px, py)); py += 15
        py += 6

        # reward graph
        py = self._hdr(surf, "REWARD HISTORY", px, py)
        gw = self.w - 24; gh = 60
        pygame.draw.rect(surf, (10,14,22), (px, py, gw, gh), border_radius=6)
        pygame.draw.rect(surf, C["panel_border"], (px, py, gw, gh), 1, border_radius=6)
        hist = list(self.reward_history)
        if len(hist) >= 2:
            mn = min(hist); mx = max(hist); span = max(mx-mn, 1.)
            zy = int(py + gh - gh*(0.-mn)/span)
            zy = max(py+1, min(py+gh-1, zy))
            pygame.draw.line(surf, C["graph_zero"], (px, zy), (px+gw, zy), 1)
            pts = []
            for i, v in enumerate(hist):
                lx = int(px + i/(len(hist)-1)*gw)
                ly = int(py + gh - (v-mn)/span*gh)
                pts.append((lx, max(py+1, min(py+gh-1, ly))))
            for i in range(len(pts)-1):
                col = lerp_color(C["accent"], C["reward_pos"],
                                  i / max(1, len(pts)-2))
                pygame.draw.line(surf, col, pts[i], pts[i+1], 2)
        py += gh + 10

        # controls
        py = self._hdr(surf, "CONTROLS", px, py)
        for line in ["M  →  Cycle model", "1/2/3  →  Speed",
                     "R  →  Restart",    "ESC/Q  →  Quit"]:
            surf.blit(self.fonts['xs'].render(line, True, C["text_lo"]),
                      (px, py)); py += 14
        py += 4

        # legend
        for col, txt in [(C["agent"],       "Agent (DQN/model)"),
                          (C["teammate"],    "Teammate (AI)"),
                          (C["defender_ai"], "Defender (AI — stochastic)")]:
            pygame.draw.circle(surf, col, (px+7, py+7), 6)
            surf.blit(self.fonts['xs'].render(txt, True, C["text_lo"]),
                      (px+18, py+1))
            py += 18


# ============================================================================
# FLASH OVERLAY
# ============================================================================

class FlashOverlay:
    def __init__(self): self.alpha = 0; self.color = (255,255,255); self.msg = ""

    def trigger(self, color, msg, strength=180):
        self.alpha = strength; self.color = color; self.msg = msg

    def update(self): self.alpha = max(0, self.alpha - 12)

    def draw(self, surf, fonts, w, h):
        if self.alpha <= 0: return
        ov = pygame.Surface((w, h), pygame.SRCALPHA)
        ov.fill((*self.color, self.alpha // 3)); surf.blit(ov, (0, 0))
        if self.msg:
            txt = fonts['flash'].render(self.msg, True,
                                         (*self.color, min(255, self.alpha*2)))
            surf.blit(txt, (w//2 - txt.get_width()//2,
                             h//2 - txt.get_height()//2))


# ============================================================================
# LAYOUT
# ============================================================================
GRID    = 20
CELL    = 38
FIELD_W = GRID * CELL
FIELD_H = GRID * CELL
PANEL_W = 315
MARGIN  = 10
WIN_W   = FIELD_W + PANEL_W + MARGIN * 3
WIN_H   = FIELD_H + MARGIN * 2


# ============================================================================
# MAIN
# ============================================================================

def make_env_for_stage(stage: int) -> FootballEnv:
    """
    Create a FootballEnv for *stage* with correct curriculum settings.
    max_def / max_tmm are ALWAYS overridden to MAX_DEF / MAX_TMM so that
    the obs vector stays at OBS_SIZE=14, matching training.
    """
    cfg = CURRICULUM[stage]
    env = FootballEnv(
        grid_size      = GRID_SIZE,
        n_def          = cfg["n_def"],
        n_tmm          = cfg["n_tmm"],
        max_steps      = cfg["max_steps"],
        defender_skill = cfg["defender_skill"],
    )
    # Critical: force padding to match training
    env.max_def = MAX_DEF
    env.max_tmm = MAX_TMM
    return env


def main():
    pygame.init()
    pygame.display.set_caption("⚽ Football RL — Evaluation Viewer")
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    clock  = pygame.time.Clock()
    fps    = DEFAULT_FPS

    # fonts
    def font(sz, bold=False):
        try:    return pygame.font.SysFont("segoeui", sz, bold=bold)
        except: return pygame.font.Font(None, sz)

    fonts = {
        'title': font(18, bold=True),
        'big':   font(28, bold=True),
        'md':    font(15),
        'sm':    font(13),
        'xs':    font(11),
        'badge': font(11, bold=True),
        'flash': font(52, bold=True),
    }

    # ── Checkpoint discovery ──────────────────────────────────────────────────
    script_dir = os.path.dirname(os.path.abspath(__file__))

    if MODEL_PATH is not None:
        # User specified a single path — wrap it as a one-item list
        ckpt_list = [MODEL_PATH]
    else:
        ckpt_list = discover_checkpoints(script_dir)
        if not ckpt_list:
            # Fall back: any .pt / .pth in directory
            ckpt_list = sorted(
                os.path.join(script_dir, f)
                for f in os.listdir(script_dir)
                if f.endswith(".pt") or f.endswith(".pth")
            )
        if not ckpt_list:
            print("[WARN] No checkpoint files found in:", script_dir)
            print("       Place .pt files next to this script or set MODEL_PATH.")
            ckpt_list = []

    print(f"[i] Found {len(ckpt_list)} checkpoint(s):")
    for i, p in enumerate(ckpt_list):
        print(f"     {i+1:>3}. {os.path.basename(p)}")

    ckpt_idx = 0

    # ── Load first checkpoint (or run random) ─────────────────────────────────
    def load_checkpoint(idx: int):
        if not ckpt_list:
            return None, None, None, False
        path = ckpt_list[idx]
        return load_agent(path)

    net, arch, stage, model_ok = load_checkpoint(ckpt_idx)

    # Determine stage for env (default 4 = hardest if unknown)
    active_stage = stage if (stage and stage in CURRICULUM) else 4

    env = make_env_for_stage(active_stage)
    print(f"\n[i] Env: stage={active_stage}  n_def={env.n_def}  n_tmm={env.n_tmm}"
          f"  defender_skill={env.defender_skill}  obs_size={env.obs_size}")
    assert env.obs_size == OBS_SIZE, \
        f"obs_size mismatch: env={env.obs_size}  expected={OBS_SIZE}"

    # Panel
    panel = StatusPanel(
        x=FIELD_W + MARGIN*2, y=MARGIN, w=PANEL_W, h=WIN_H - MARGIN*2,
        fonts=fonts, model_ok=model_ok,
        arch=arch, stage=active_stage,
        checkpoint_list=ckpt_list, current_idx=ckpt_idx,
    )
    flash = FlashOverlay()

    obs, _ = env.reset()
    done = False; ep_reward = 0.

    grass_surf = pygame.Surface((FIELD_W, FIELD_H))
    draw_grass(grass_surf, 0, 0, FIELD_W, FIELD_H, GRID)
    draw_field_lines(grass_surf, 0, 0, FIELD_W, FIELD_H)
    field_surf = pygame.Surface((FIELD_W, FIELD_H))

    cell_w = FIELD_W / GRID
    cell_h = FIELD_H / GRID

    def g2px(row, col):
        return (int(col*cell_w + cell_w/2), int(row*cell_h + cell_h/2))

    episode_num = 1

    def log_episode_start():
        print(f"\n{'='*62}")
        print(f"  EPISODE {episode_num} START")
        arch_tag = arch or "RANDOM"
        print(f"  Agent  : {arch_tag}  stage={active_stage}")
        print(f"  Env    : n_def={env.n_def}  n_tmm={env.n_tmm}"
              f"  skill={env.defender_skill}  obs={env.obs_size}")
        print(f"{'='*62}\n")

    log_episode_start()

    # ── Helper: reload a new checkpoint ──────────────────────────────────────
    def cycle_model(direction=1):
        nonlocal net, arch, stage, model_ok, active_stage, env, obs, done
        nonlocal ep_reward, episode_num, grass_surf
        if not ckpt_list:
            print("[WARN] No checkpoints to cycle through.")
            return
        new_idx = (ckpt_idx + direction) % len(ckpt_list)
        panel.ckpt_idx = new_idx
        _net, _arch, _stage, _ok = load_checkpoint(new_idx)
        net, arch, stage, model_ok = _net, _arch, _stage, _ok
        active_stage = stage if (stage and stage in CURRICULUM) else 4
        env = make_env_for_stage(active_stage)
        obs, _ = env.reset()
        done = False; ep_reward = 0.; episode_num = 1
        panel.refresh_model(model_ok, arch, active_stage, new_idx)
        grass_surf = pygame.Surface((FIELD_W, FIELD_H))
        draw_grass(grass_surf, 0, 0, FIELD_W, FIELD_H, GRID)
        draw_field_lines(grass_surf, 0, 0, FIELD_W, FIELD_H)
        log_episode_start()
        return new_idx

    running = True
    while running:
        clock.tick(fps)

        # ── Events ───────────────────────────────────────────────────────────
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif ev.key == pygame.K_r:
                    obs, _ = env.reset(); panel.new_episode()
                    done = False; ep_reward = 0.; episode_num += 1
                    print(f"\n{'='*62}")
                    print(f"  EPISODE {episode_num} START  (manual restart)")
                    print(f"{'='*62}\n")
                elif ev.key in SPEED_LEVELS:
                    fps = SPEED_LEVELS[ev.key]; panel.current_fps = fps
                    print(f"[i] Speed → {SPEED_LABELS[fps]}  ({fps} FPS)")
                elif ev.key == pygame.K_m:
                    new_i = cycle_model(+1)
                    if new_i is not None:
                        ckpt_idx_ref = new_i
                        # update panel reference
                        panel.ckpt_idx = new_i

        # ── Agent step ───────────────────────────────────────────────────────
        if not done:
            action, qvals = agent_action_with_qvalues(net, obs)

            if qvals is not None:
                best_a = int(np.argmax(qvals))
                q_str  = "  ".join(
                    f"{'>>>' if i == best_a else '   '}"
                    f"{ACTION_NAMES[i]:<6}:{qvals[i]:+7.3f}"
                    for i in range(len(qvals))
                )
                print(f"  Ep{episode_num:>3} Step{env.step_count+1:>4} | "
                      f"{q_str}  →  {ACTION_NAMES[action].upper()}")
            else:
                print(f"  Ep{episode_num:>3} Step{env.step_count+1:>4} | "
                      f"RANDOM → {ACTION_NAMES[action].upper()}")

            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            done = terminated or truncated

            panel.update(reward, env.step_count, ACTION_NAMES[action], qvals,
                         goal=info["goal"], caught=info["caught"])

            if info["goal"]:
                print(f"\n  🥅  GOAL!  Episode reward: {ep_reward:.2f}\n")
                flash.trigger(C["green_flash"], "GOAL! 🥅", 200)
            elif info["caught"]:
                print(f"\n  🛑  CAUGHT!  Episode reward: {ep_reward:.2f}\n")
                flash.trigger(C["red_flash"], "CAUGHT! 🛑", 200)
            elif done:
                print(f"\n  ⏱  TIME UP  Episode reward: {ep_reward:.2f}\n")
                flash.trigger((160,160,255), "TIME UP", 120)

            if done:
                obs, _ = env.reset(); panel.new_episode()
                ep_reward = 0.; episode_num += 1
                print(f"\n{'='*62}")
                print(f"  EPISODE {episode_num} START  (auto-restart)")
                print(f"{'='*62}\n")
                done = False

        flash.update()

        # ── DRAW ─────────────────────────────────────────────────────────────
        screen.fill(C["bg"])
        field_surf.blit(grass_surf, (0, 0))

        draw_goal_and_net(field_surf, 0, 0, FIELD_W, FIELD_H, GRID,
                          env.goal_rows, env.goal_col)

        # Teammates
        for i, t in enumerate(env.teammates):
            cx, cy = g2px(t.row, t.col); hb = (env.possession == i)
            draw_player_figure(field_surf, cx, cy, C["teammate"],
                               f"T{i+1}", hb, fonts['badge'], cell_w/38)
            if hb:
                draw_ball(field_surf,
                          cx + int(cell_w*0.36), cy - int(cell_h*0.2),
                          r=max(4, int(cell_w*0.16)))

        # Agent
        cx, cy = g2px(env.player.row, env.player.col)
        hb = (env.possession == 'player')
        draw_player_figure(field_surf, cx, cy, C["agent"],
                           arch[:3] if arch else "RND",
                           hb, fonts['badge'], cell_w/38)
        if hb:
            draw_ball(field_surf,
                      cx + int(cell_w*0.36), cy - int(cell_h*0.2),
                      r=max(4, int(cell_w*0.16)))

        # Defenders
        for i, d in enumerate(env.defenders):
            dx, dy = g2px(d.row, d.col)
            draw_player_figure(field_surf, dx, dy, C["defender_ai"],
                               f"D{i+1}", False, fonts['badge'], cell_w/38)

        screen.blit(field_surf, (MARGIN, MARGIN))
        flash.draw(screen, fonts, FIELD_W, WIN_H)
        panel.draw(screen)

        # Top HUD
        hud = pygame.Surface((FIELD_W, 32), pygame.SRCALPHA)
        hud.fill((0,0,0,120)); screen.blit(hud, (MARGIN, MARGIN))
        model_tag = f"{arch} ✓" if model_ok else "RANDOM ⚠"
        hud_col   = C["text_hi"] if model_ok else C["random_warn"]
        stage_info = (CURRICULUM[active_stage]['name']
                      if active_stage in CURRICULUM else f"stage {active_stage}")
        hud_t = fonts['sm'].render(
            f"  Step {env.step_count}/{env.max_steps}  │  "
            f"Reward {ep_reward:+.1f}  │  "
            f"Ep {episode_num}  │  "
            f"{SPEED_LABELS.get(fps, '?')}  │  "
            f"{stage_info}  │  {model_tag}  │  "
            f"[M]=cycle model",
            True, hud_col)
        screen.blit(hud_t, (MARGIN + 8, MARGIN + 7))

        pygame.display.flip()

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()
