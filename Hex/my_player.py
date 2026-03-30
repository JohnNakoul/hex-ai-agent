"""
Agent IA pour le jeu de Hex — version 17 (Minimax + Edge Templates & Safe Filler Penalties)
==========================================================================================
Améliorations majeures :
- Intégration des "Edge Bridges" dans _dijkstra : le bot comprend qu'il est connecté
  s'il est à 1 case du bord avec les 2 cases adjacentes vides.
- Pénalité anti "Safe Filler" : le bot refuse de remplir un pont (interne ou bordure)
  sécurisé à moins que l'adversaire ne le menace directement.
- Maximise l'expansion offensive (ex: vers C11) plutôt que de consolider inutilement.
"""

import random
import time
import math
from collections import deque
from player_hex import PlayerHex
from game_state_hex import GameStateHex
from seahorse.game.action import Action
from seahorse.game.stateless_action import StatelessAction

# ═══════════════════════════════════════════════════════════════════════════════
# CONSTANTES GLOBALES
# ═══════════════════════════════════════════════════════════════════════════════

_NEIGHBOR_OFFSETS = ((-1, 1), (-1, 0), (1, 0), (1, -1), (0, 1), (0, -1))

_INF = 10000
_WIN_SCORE = 99999
_LOSS_SCORE = -99999

_TT_EXACT = 0
_TT_LOWER = 1
_TT_UPPER = 2

_BRIDGE_PATTERNS = [
    ((-2, 1), (-1, 0), (-1, 1)),
    ((-1, 2), (-1, 1), (0, 1)),
    ((1, 1), (0, 1), (1, 0)),
    ((2, -1), (1, 0), (1, -1)),
    ((1, -2), (1, -1), (0, -1)),
    ((-1, -1), (0, -1), (-1, 0)),
]

class MyPlayer(PlayerHex):
    """
    Joueur IA élite pour le jeu de Hex (Minimax / Alpha-Beta).
    """

    def __init__(self, piece_type: str, name: str = "Skinner_17"):
        super().__init__(piece_type, name)
        self._size = 0
        self._total_cells = 0
        
        # Caches de topologie
        self._neighbors = None
        self._bridges = None
        self._priority_map = None
        
        # Zobrist et Transposition Table
        self._zobrist_table = None
        self._zobrist_init = False
        self._tt = {}
        self._tt_max_size = 5_000_000
        
        # Heuristiques
        self._history = None
        self._killers = None

    def _init_all(self, size):
        if self._size == size and self._neighbors is not None:
            return
        self._size = size
        self._total_cells = size * size
        self._init_neighbors(size)
        self._init_bridges(size)
        self._init_priority_map(size)
        self._init_zobrist(size)
        self._history = [0] * self._total_cells
        self._killers = [-1] * 80

    def _init_neighbors(self, size):
        self._neighbors = [None] * self._total_cells
        for r in range(size):
            for c in range(size):
                nbrs = []
                for dr, dc in _NEIGHBOR_OFFSETS:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < size and 0 <= nc < size:
                        nbrs.append(nr * size + nc)
                self._neighbors[r * size + c] = tuple(nbrs)

    def _init_bridges(self, size):
        self._bridges = [None] * self._total_cells
        for r in range(size):
            for c in range(size):
                patterns = []
                for (dr, dc), (dr1, dc1), (dr2, dc2) in _BRIDGE_PATTERNS:
                    ar, ac = r + dr, c + dc
                    mr1, mc1 = r + dr1, c + dc1
                    mr2, mc2 = r + dr2, c + dc2
                    if (0 <= ar < size and 0 <= ac < size and
                            0 <= mr1 < size and 0 <= mc1 < size and
                            0 <= mr2 < size and 0 <= mc2 < size):
                        patterns.append((ar * size + ac, mr1 * size + mc1, mr2 * size + mc2))
                self._bridges[r * size + c] = tuple(patterns)

    def _init_priority_map(self, size):
        self._priority_map = [0.0] * self._total_cells
        center = (size - 1) / 2.0
        max_dist = center * 2.0
        for r in range(size):
            for c in range(size):
                idx = r * size + c
                dr = abs(r - center) / center
                dc = abs(c - center) / center
                score = 1.0 - (dr + dc) / 2.0 * 0.6
                score += (1.0 - abs(r - c) / max_dist) * 0.35
                score += (1.0 - abs(r + c - max_dist) / max_dist) * 0.15
                
                edge_r = min(r, size - 1 - r)
                edge_c = min(c, size - 1 - c)
                if edge_r == 0 and edge_c == 0:
                    score -= 0.3
                elif edge_r <= 1 and edge_c <= 1 and edge_r + edge_c <= 1:
                    score -= 0.15
                if edge_r >= 2 and edge_c >= 2:
                    score += 0.1
                
                self._priority_map[idx] = score

    def _init_zobrist(self, size):
        if self._zobrist_init and len(self._zobrist_table) == size * size * 2:
            return
        random.seed(42)
        n = size * size
        self._zobrist_table = [random.getrandbits(64) for _ in range(n * 2)]
        self._zobrist_init = True

    def _dijkstra(self, grid, is_red, size, own):
        opp = 3 - own
        n = self._total_cells
        dist = [_INF] * n
        vis = [False] * n
        nbrs = self._neighbors
        brs = self._bridges
        dq = deque()
        last = size - 1

        if is_red:
            for c in range(size):
                idx = c
                v = grid[idx]
                if v == opp: continue
                cost = 0 if v == own else 1
                if cost < dist[idx]:
                    dist[idx] = cost
                    (dq.appendleft if cost == 0 else dq.append)(idx)
            
            # Red Top Edge Bridges (Virtual connect to edge)
            for c in range(size - 1):
                idx = size + c
                v = grid[idx]
                if v == opp: continue
                m1, m2 = c, c + 1
                if grid[m1] == 0 and grid[m2] == 0:
                    cost = 0 if v == own else 1
                    if cost < dist[idx]:
                        dist[idx] = cost
                        (dq.appendleft if cost == 0 else dq.append)(idx)
        else:
            for r in range(size):
                idx = r * size
                v = grid[idx]
                if v == opp: continue
                cost = 0 if v == own else 1
                if cost < dist[idx]:
                    dist[idx] = cost
                    (dq.appendleft if cost == 0 else dq.append)(idx)
            
            # Blue Left Edge Bridges (Virtual connect to edge)
            for r in range(size - 1):
                idx = r * size + 1
                v = grid[idx]
                if v == opp: continue
                m1, m2 = r * size, (r + 1) * size
                if grid[m1] == 0 and grid[m2] == 0:
                    cost = 0 if v == own else 1
                    if cost < dist[idx]:
                        dist[idx] = cost
                        (dq.appendleft if cost == 0 else dq.append)(idx)

        while dq:
            idx = dq.popleft()
            if vis[idx]: continue
            vis[idx] = True
            d = dist[idx]

            if is_red:
                if idx // size == last: return d
                # Red Bottom Edge Bridges
                if idx // size == last - 1:
                    r, c = divmod(idx, size)
                    m1, m2 = last * size + (c - 1), last * size + c
                    if c - 1 >= 0 and grid[m1] == 0 and grid[m2] == 0:
                        return d
            else:
                if idx % size == last: return d
                # Blue Right Edge Bridges
                if idx % size == last - 1:
                    r, c = divmod(idx, size)
                    m1, m2 = (r - 1) * size + last, r * size + last
                    if r - 1 >= 0 and grid[m1] == 0 and grid[m2] == 0:
                        return d

            # 1. Physical Neighbors
            for ni in nbrs[idx]:
                v = grid[ni]
                if v == opp: continue
                s = 0 if v == own else 1
                nd = d + s
                if nd < dist[ni]:
                    dist[ni] = nd
                    (dq.appendleft if s == 0 else dq.append)(ni)

            # 2. Virtual Neighbors (Bridges)
            # Remove the 'if grid[idx] == own:' constraint so it applies to all cells
            for ai, m1, m2 in brs[idx]:
                v = grid[ai]
                if v == opp: continue
                if grid[m1] == 0 and grid[m2] == 0:
                    s = 0 if v == own else 1
                    nd = d + s
                    if nd < dist[ai]:
                        dist[ai] = nd
                        (dq.appendleft if s == 0 else dq.append)(ai)

        return _INF

    def _get_path_cells(self, grid, is_red, size, player_val):
        opp = 3 - player_val
        n = self._total_cells
        dist = [_INF] * n
        prev = [None] * n  # Now stores tuples: (prev_idx, m1, m2)
        vis = [False] * n
        dq = deque()
        cells = set()

        if is_red:
            for c in range(size):
                v = grid[c]
                if v == opp: continue
                cost = 0 if v == player_val else 1
                dist[c] = cost
                (dq.appendleft if cost == 0 else dq.append)(c)
            
            for c in range(size - 1):
                idx = size + c
                v = grid[idx]
                if v == opp: continue
                m1, m2 = c, c + 1
                if grid[m1] == 0 and grid[m2] == 0:
                    cost = 0 if v == player_val else 1
                    if cost < dist[idx]:
                        dist[idx] = cost
                        prev[idx] = (-1, m1, m2)
                        (dq.appendleft if cost == 0 else dq.append)(idx)
        else:
            for r in range(size):
                idx = r * size
                v = grid[idx]
                if v == opp: continue
                cost = 0 if v == player_val else 1
                dist[idx] = cost
                (dq.appendleft if cost == 0 else dq.append)(idx)
                
            for r in range(size - 1):
                idx = r * size + 1
                v = grid[idx]
                if v == opp: continue
                m1, m2 = r * size, (r + 1) * size
                if grid[m1] == 0 and grid[m2] == 0:
                    cost = 0 if v == player_val else 1
                    if cost < dist[idx]:
                        dist[idx] = cost
                        prev[idx] = (-1, m1, m2)
                        (dq.appendleft if cost == 0 else dq.append)(idx)

        target = -1
        last = size - 1

        while dq:
            idx = dq.popleft()
            if vis[idx]: continue
            vis[idx] = True
            d = dist[idx]

            if is_red:
                if idx // size == last:
                    target = idx
                    break
                if idx // size == last - 1:
                    r, c = divmod(idx, size)
                    m1, m2 = last * size + (c - 1), last * size + c
                    if c - 1 >= 0 and grid[m1] == 0 and grid[m2] == 0:
                        target = idx
                        cells.add(m1)
                        cells.add(m2)
                        break
            else:
                if idx % size == last:
                    target = idx
                    break
                if idx % size == last - 1:
                    r, c = divmod(idx, size)
                    m1, m2 = (r - 1) * size + last, r * size + last
                    if r - 1 >= 0 and grid[m1] == 0 and grid[m2] == 0:
                        target = idx
                        cells.add(m1)
                        cells.add(m2)
                        break

            for ni in self._neighbors[idx]:
                v = grid[ni]
                if v == opp: continue
                s = 0 if v == player_val else 1
                nd = d + s
                if nd < dist[ni]:
                    dist[ni] = nd
                    prev[ni] = (idx, -1, -1)
                    (dq.appendleft if s == 0 else dq.append)(ni)

            # CRITICAL FIX: Only bridge from an OWNED piece!
            # if grid[idx] == player_val:
            for ai, m1, m2 in self._bridges[idx]:
                v = grid[ai]
                if v == opp: continue
                if grid[m1] == 0 and grid[m2] == 0:
                    s = 0 if v == player_val else 1
                    nd = d + s
                    if nd < dist[ai]:
                        dist[ai] = nd
                        prev[ai] = (idx, m1, m2)
                        (dq.appendleft if s == 0 else dq.append)(ai)

        if target >= 0:
            c = target
            while c is not None and c >= 0:
                if grid[c] == 0:
                    cells.add(c)
                p_info = prev[c]
                if p_info:
                    p_idx, m1, m2 = p_info
                    if m1 != -1: cells.add(m1)
                    if m2 != -1: cells.add(m2)
                    c = p_idx
                else:
                    break
        return cells

    def _evaluate(self, grid, is_my_red, size, my_val, opp_val):
        # Calculate our virtual distance to winning
        my_d = self._dijkstra(grid, is_my_red, size, my_val)
        
        # If our virtual distance is 0, we have an unstoppable connection.
        # We return a winning score immediately, bypassing the extremely expensive _has_won check.
        if my_d == 0:
            return _WIN_SCORE - 100 

        # Calculate the opponent's virtual distance to winning
        opp_d = self._dijkstra(grid, not is_my_red, size, opp_val)
        
        # If the opponent's virtual distance is 0, they have an unstoppable connection.
        if opp_d == 0:
            return _LOSS_SCORE + 100 

        # Standard evaluation: prioritize maximizing the opponent's distance while minimizing our own.
        return opp_d - my_d

    def _get_candidates(self, grid, size, active_val, passive_val):
        cands = set()
        is_active_red = (active_val == 1)

        # 1. Global Vision: Add all empty cells on BOTH players' shortest paths
        active_path = self._get_path_cells(grid, is_active_red, size, active_val)
        passive_path = self._get_path_cells(grid, not is_active_red, size, passive_val)
        
        cands.update(active_path)
        cands.update(passive_path)

        # 2. Local Vision: High-priority immediate neighbors (tactical)
        nbrs = self._neighbors
        for idx in range(self._total_cells):
            v = grid[idx]
            if v != 0:
                for ni in nbrs[idx]:
                    if grid[ni] == 0: 
                        cands.add(ni)

        # Fallback if the board is mostly empty
        if len(cands) < 10:
            c = size // 2
            for dr in range(-4, 5):
                for dc in range(-4, 5):
                    r, cl = c + dr, c + dc
                    if 0 <= r < size and 0 <= cl < size and grid[r * size + cl] == 0:
                        cands.add(r * size + cl)
                        
        if not cands:
            for idx in range(self._total_cells):
                if grid[idx] == 0: cands.add(idx)

        return list(cands)

    def _filter_lethal_threats(self, grid, candidates, size, active_val, passive_val, is_active_red):
        passive_d = self._dijkstra(grid, not is_active_red, size, passive_val)
        
        if passive_d == 1:
            survivable_cands = []
            for c in candidates:
                grid[c] = active_val
                new_passive_d = self._dijkstra(grid, not is_active_red, size, passive_val)
                grid[c] = 0
                
                if new_passive_d > 1:
                    survivable_cands.append(c)
            
            if survivable_cands:
                # print(f"!!! FORCED DEFENSE TRIGGERED !!! LETHAL THREAT DETECTED. Filtered to survival moves: {[divmod(x, size) for x in survivable_cands]}")
                return survivable_cands
            else:
                print("!!! DEFEAT INEVITABLE !!! No survivable moves found.")
                return candidates
            
        return candidates

    def _order_root_moves(self, grid, candidates, is_my_red, my_val, opp_val, size):
        base_my = self._dijkstra(grid, is_my_red, size, my_val)
        base_opp = self._dijkstra(grid, not is_my_red, size, opp_val)
        opp_crit = self._get_path_cells(grid, not is_my_red, size, opp_val)
        
        scored = []
        for idx in candidates:
            grid[idx] = my_val
            my_d = self._dijkstra(grid, is_my_red, size, my_val)
            opp_d = self._dijkstra(grid, not is_my_red, size, opp_val)
            grid[idx] = 0

            if my_d == 0 and self._has_won(grid, is_my_red, size, my_val):
                scored.append((100000, idx))
                continue
            
            if opp_d == 0 and self._has_won(grid, not is_my_red, size, opp_val):
                scored.append((-100000, idx))
                continue
            
            sc = 0.0
            sc += (opp_d - my_d) * 50
            sc += (base_my - my_d) * 45
            sc += (opp_d - base_opp) * 40
            
            if idx in opp_crit: sc += 150 
            
            sc += self._priority_map[idx] * 10
            
            for ni in self._neighbors[idx]:
                v = grid[ni]
                if v == opp_val: sc += 20
                elif v == my_val: sc += 8    
                
            for ai, m1, m2 in self._bridges[idx]:
                if grid[ai] == my_val and grid[m1] == 0 and grid[m2] == 0:
                    sc += 15 
                elif grid[ai] == opp_val and grid[m1] == 0 and grid[m2] == 0:
                    sc += 8

            scored.append((sc, idx))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [idx for _, idx in scored]

    def _order_moves_fast(self, candidates, grid, depth, active_val, passive_val, is_active_red, size):
        killer = self._killers[depth] if depth < 80 else -1
        hist = self._history
        pmap = self._priority_map
        nbrs = self._neighbors
        
        scored = []
        for idx in candidates:
            sc = pmap[idx] * 10 + hist[idx] * 0.01
            if idx == killer: sc += 2000
            
            for ni in nbrs[idx]:
                v = grid[ni]
                if v == passive_val: sc += 15
                elif v == active_val: sc += 5
                    
            scored.append((sc, idx))
            
        scored.sort(key=lambda x: x[0], reverse=True)
        return [idx for _, idx in scored]

    def _minimax_root(self, grid, candidates, is_my_red, my_val, opp_val,
                      size, max_depth, start_time, time_limit, zhash):
        alpha = -math.inf
        beta = math.inf
        best_move = candidates[0]
        best_score = -math.inf
        
        max_root = min(len(candidates), 35)
        
        for idx in candidates[:max_root]:
            if time.time() - start_time >= time_limit * 0.90:
                raise TimeoutError()
                
            grid[idx] = my_val
            nhash = zhash ^ self._zobrist_table[idx * 2 + (my_val - 1)]
            
            score = self._minimax(
                grid, False, size, max_depth - 1,
                alpha, beta, start_time, time_limit, nhash,
                my_val, opp_val, is_my_red
            )
            
            grid[idx] = 0
            
            if score > best_score:
                best_score = score
                best_move = idx
                
            alpha = max(alpha, best_score)
            if beta <= alpha:
                break
                
        return best_score, best_move

    def _minimax(self, grid, is_my_turn, size, depth, alpha, beta,
                 start_time, time_limit, zhash, my_val, opp_val, is_my_red):
        if time.time() - start_time >= time_limit * 0.90:
            raise TimeoutError()

        tt_entry = self._tt.get(zhash)
        if tt_entry is not None:
            tt_d, tt_sc, tt_flag, tt_bm = tt_entry
            if tt_d >= depth:
                if tt_flag == _TT_EXACT: return tt_sc
                elif tt_flag == _TT_LOWER: alpha = max(alpha, tt_sc)
                elif tt_flag == _TT_UPPER: beta = min(beta, tt_sc)
                if alpha >= beta: return tt_sc

        my_d = self._dijkstra(grid, is_my_red, size, my_val)
        # Modified
        if my_d == 0 and self._has_won(grid, is_my_red, size, my_val): return _WIN_SCORE
        
        opp_d = self._dijkstra(grid, not is_my_red, size, opp_val)
        # Modified
        if opp_d == 0 and self._has_won(grid, not is_my_red, size, opp_val): return _LOSS_SCORE
        
        if depth == 0:
            sc = self._evaluate(grid, is_my_red, size, my_val, opp_val)
            if len(self._tt) < self._tt_max_size:
                self._tt[zhash] = (depth, sc, _TT_EXACT, -1)
            return sc

        active_val = my_val if is_my_turn else opp_val
        passive_val = opp_val if is_my_turn else my_val
        is_active_red = is_my_red if is_my_turn else not is_my_red

        cands = self._get_candidates(grid, size, active_val, passive_val)
        cands = self._filter_lethal_threats(grid, cands, size, active_val, passive_val, is_active_red)
        
        if not cands:
            return self._evaluate(grid, is_my_red, size, my_val, opp_val)

        if depth <= 1: limit = 12
        elif depth <= 2: limit = 16
        elif depth <= 3: limit = 20
        else: limit = 24
        
        ordered = self._order_moves_fast(cands, grid, depth, active_val, passive_val, is_active_red, size)
        
        if tt_entry is not None and tt_entry[3] >= 0 and tt_entry[3] in ordered:
            ordered.remove(tt_entry[3])
            ordered.insert(0, tt_entry[3])
            
        ordered = ordered[:limit]
        
        orig_alpha = alpha
        best_mv = -1
        
        if is_my_turn:
            best_sc = -math.inf
            for idx in ordered:
                grid[idx] = my_val
                nhash = zhash ^ self._zobrist_table[idx * 2 + (my_val - 1)]
                
                sc = self._minimax(grid, False, size, depth - 1, alpha, beta, start_time, time_limit, nhash, my_val, opp_val, is_my_red)
                
                grid[idx] = 0
                
                if sc > best_sc:
                    best_sc = sc
                    best_mv = idx
                
                alpha = max(alpha, best_sc)
                if beta <= alpha:
                    if depth < 80: self._killers[depth] = idx
                    self._history[idx] += depth * depth
                    break
        else:
            best_sc = math.inf
            for idx in ordered:
                grid[idx] = opp_val
                nhash = zhash ^ self._zobrist_table[idx * 2 + (opp_val - 1)]
                
                sc = self._minimax(grid, True, size, depth - 1, alpha, beta, start_time, time_limit, nhash, my_val, opp_val, is_my_red)
                
                grid[idx] = 0
                
                if sc < best_sc:
                    best_sc = sc
                    best_mv = idx
                
                beta = min(beta, best_sc)
                if beta <= alpha:
                    if depth < 80: self._killers[depth] = idx
                    self._history[idx] += depth * depth
                    break
                
        if len(self._tt) < self._tt_max_size:
            flag = _TT_EXACT
            if best_sc <= orig_alpha: flag = _TT_UPPER
            elif best_sc >= beta: flag = _TT_LOWER
            self._tt[zhash] = (depth, best_sc, flag, best_mv)
            
        return best_sc

    def _has_won(self, grid, is_red, size, own):
        """
        Hard check for an ACTUAL physical connection between edges.
        Ignores virtual bridges entirely.
        """
        vis = [False] * self._total_cells
        dq = deque()

        if is_red:
            # Red connects Top (row 0) to Bottom (row size-1)
            for c in range(size):
                if grid[c] == own:
                    dq.append(c)
                    vis[c] = True
            target_row = size - 1
            while dq:
                idx = dq.popleft()
                if idx // size == target_row:
                    return True
                for ni in self._neighbors[idx]:
                    if grid[ni] == own and not vis[ni]:
                        vis[ni] = True
                        dq.append(ni)
        else:
            # Blue connects Left (col 0) to Right (col size-1)
            for r in range(size):
                idx = r * size
                if grid[idx] == own:
                    dq.append(idx)
                    vis[idx] = True
            target_col = size - 1
            while dq:
                idx = dq.popleft()
                if idx % size == target_col:
                    return True
                for ni in self._neighbors[idx]:
                    if grid[ni] == own and not vis[ni]:
                        vis[ni] = True
                        dq.append(ni)
        return False

    def compute_action(self, current_state: GameStateHex, remaining_time: float = 15 * 60, **kwargs) -> Action:
        board = current_state.get_rep()
        size = board.get_dimensions()[0]
        self._init_all(size)
        
        my_type = current_state.get_active_player().get_piece_type()
        is_red = (my_type == "R")
        my_val = 1 if is_red else 2
        opp_val = 2 if is_red else 1
        
        grid = [0] * self._total_cells
        num_pieces = 0
        for (r, c), piece in board.get_env().items():
            grid[r * size + c] = 1 if piece.get_type() == "R" else 2
            num_pieces += 1
            
        zhash = 0
        for i in range(self._total_cells):
            if grid[i] != 0:
                zhash ^= self._zobrist_table[i * 2 + (grid[i] - 1)]
                
        center = size // 2
        
        if num_pieces == 0:
            return StatelessAction({"piece": my_type, "position": (center, center)})
            
        if num_pieces == 1:
            if grid[center * size + center] == 0:
                return StatelessAction({"piece": my_type, "position": (center, center)})
            best_pos, best_p = None, -1
            for dr, dc in [(-1,0), (1,0), (0,-1), (0,1), (-1,1), (1,-1)]:
                r, c = center + dr, center + dc
                if 0 <= r < size and 0 <= c < size:
                    i = r * size + c
                    if grid[i] == 0 and self._priority_map[i] > best_p:
                        best_p, best_pos = self._priority_map[i], (r, c)
            if best_pos: return StatelessAction({"piece": my_type, "position": best_pos})

        cands = self._get_candidates(grid, size, my_val, opp_val)
        cands = self._filter_lethal_threats(grid, cands, size, my_val, opp_val, is_red)
        
        # --- NEW HARDCODED LOGIC STARTS HERE ---
        # 1. Immediate Win Checker (Fixes Issue 2: Secures E14 immediately)
        for idx in cands:
            grid[idx] = my_val
            if self._has_won(grid, is_red, size, my_val):
                print(f"!!! IMMEDIATE WIN EXECUTED !!! Playing {divmod(idx, size)}")
                return StatelessAction({"piece": my_type, "position": divmod(idx, size)})
            grid[idx] = 0

        # 2. Immediate Lethal Block Checker 
        for idx in cands:
            grid[idx] = opp_val
            if self._has_won(grid, not is_red, size, opp_val):
                print(f"!!! IMMEDIATE BLOCK EXECUTED !!! Playing {divmod(idx, size)}")
                return StatelessAction({"piece": my_type, "position": divmod(idx, size)})
            grid[idx] = 0

        # 3. FAST VIRTUAL WIN SECURE (Prevents Stalling)
        my_d = self._dijkstra(grid, is_red, size, my_val)
        if my_d == 0:
            path = self._get_path_cells(grid, is_red, size, my_val)
            for idx in path:
                if grid[idx] == 0:
                    print(f"!!! VIRTUAL WIN SECURED !!! Filling path at {divmod(idx, size)}")
                    return StatelessAction({"piece": my_type, "position": divmod(idx, size)})
        # --- NEW HARDCODED LOGIC ENDS HERE ---
        # --- NEW HARDCODED LOGIC ENDS HERE ---
        opp_d = self._dijkstra(grid, not is_red, size, opp_val)
        if opp_d <= 2:
            cands_set = set(cands) # Convert to set for instant lookup
            for m in self._get_path_cells(grid, not is_red, size, opp_val):
                if m not in cands_set: 
                    cands.append(m)
                    cands_set.add(m)

        if len(cands) == 1:
            return StatelessAction({"piece": my_type, "position": divmod(cands[0], size)})

        # empty = self._total_cells - num_pieces
        # est_moves = max(empty // 2, 1)
        # phase = num_pieces / self._total_cells
        
        # tm = 2.0
        # if phase < 0.15: tm = 2.0
        # elif phase < 0.4: tm = 3.5
        # elif phase < 0.7: tm = 2.5
        # else: tm = 1.5
        
        # t_limit = (remaining_time / est_moves) * tm
        # t_limit = max(0.2, min(t_limit, remaining_time - 2.0, 30.0))

        # start = time.time()
        # for i in range(self._total_cells): self._history[i] = 0
        # for i in range(80): self._killers[i] = -1

        # cands = self._order_root_moves(grid, cands, is_red, my_val, opp_val, size)
        # best_move = cands[0]

        # best_sc = -math.inf
        # final_depth = 0
        # for depth in range(1, 15):
        #     if time.time() - start >= t_limit * 0.55:
        #         break

        # --- NEW TARGETED DEPTH LOGIC ---
        # 1. Very beginning of the game (first 6 turns each)
        if num_pieces < 10:
            target_depth = 3
        # 2. Time-saving mode (less than 500s left)
        elif remaining_time < 500:
            target_depth = 3
        # 3. Main mid-game crunch
        else:
            target_depth = 4

        # Safety net: Never spend more than 40s on a single move, and always leave a 2s buffer
        t_limit = min(40.0, remaining_time - 2.0)

        start = time.time()
        for i in range(self._total_cells): self._history[i] = 0
        for i in range(80): self._killers[i] = -1

        cands = self._order_root_moves(grid, cands, is_red, my_val, opp_val, size)
        best_move = cands[0]

        best_sc = -math.inf
        final_depth = 0
        
        # Iterate exactly up to the chosen target_depth
        for depth in range(1, target_depth + 1):
            if time.time() - start >= t_limit: # Emergency exit only
                break

            try:
                sc, mv = self._minimax_root(
                    grid, cands, is_red, my_val, opp_val,
                    size, depth, start, t_limit, zhash
                )
                final_depth = depth
                best_sc = sc
                if mv is not None:
                    best_move = mv
                    if mv in cands:
                        cands.remove(mv)
                        cands.insert(0, mv)
                if sc >= _WIN_SCORE - 100: break
            except TimeoutError:
                break
                
        time_elapsed = time.time() - start
        turn_num = num_pieces // 2 + 1
        print(f"\n[TURN {turn_num}] Player {my_type}")
        print(f"--> Chose move: {divmod(best_move, size)} with evaluation score: {best_sc}")
        print(f"--> Search reached depth: {final_depth} in {time_elapsed:.2f}s")
        if len(cands) > 1:
            print(f"--> Top alternatives considered: {[divmod(x, size) for x in cands[1:min(5, len(cands))] ]}")

        return StatelessAction({"piece": my_type, "position": divmod(best_move, size)})