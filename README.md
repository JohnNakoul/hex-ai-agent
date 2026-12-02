# Hex AI Agent

> 🥈 **2nd place out of 100+ agents** in a Hex AI tournament.

A game-playing agent for **Hex** (the connection board game) written in Python. The bot, *Skinner*, searches the game tree with minimax and alpha-beta pruning, and scores positions by computing each player's shortest remaining connection path.

## How it works

| Component | What it does |
|---|---|
| **Search** | Minimax with alpha-beta pruning under a time budget for the whole match |
| **Tactical checks** | Plays an immediate win, blocks an immediate opponent win, and completes a virtually-won path before searching |
| **Transposition table** | Zobrist hashing caches positions already evaluated (exact / lower / upper bounds) |
| **Evaluation** | Dijkstra over the hex grid computes the cost for each side to connect its edges; the score is the difference |
| **Bridges & edge templates** | Recognizes two-bridge patterns and cells one step from the edge as virtually connected, so it doesn't waste moves "filling" safe links |
| **Move ordering** | Candidates on/near both shortest paths are tried first; immediate threats are filtered before the deeper search |

## Project layout

```
Hex/
├── my_player.py         # the AI agent (search + evaluation)
├── main_hex.py          # game runner (human vs human, agent vs agent, networked matches)
├── board_hex.py         # board representation
├── game_state_hex.py    # game rules / state transitions
├── random_player_hex.py # baseline opponents
├── greedy_player_hex.py
└── GUI/                 # web board viewer
```

## Run it

Requires **Python 3.11**.

```bash
cd Hex
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt

# play against the agent
python main_hex.py -t human_vs_computer my_player.py

# agent vs a baseline
python main_hex.py -t local my_player.py greedy_player_hex.py
```

## Rules in one line

Red connects top to bottom, Blue connects left to right; the second player may swap colors after the first move (pie rule). There are no draws in Hex.

---
Built with Python · game engine framework: [seahorse](https://pypi.org/project/seahorse/)
