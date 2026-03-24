"""
Agent IA pour le jeu de Hex
=================
Utilise la recherche Alpha-Beta à approfondissement itératif (Iterative Deepening) avec une heuristique du plus court chemin de Dijkstra.

Méthodes utilisées (tirées des modules du cours) :
- Minimax (M2 §3)
- Élagage Alpha-Beta (M2 §4)
- Fonction d'évaluation heuristique basée sur les plus courts chemins (M2 §5)
- Ordonnancement des coups (M2 §4, diapositive 30)
- Recherche à approfondissement itératif / IDS (M1 §5, M2 diapositive 73)
- Réduction des coups candidats / Stratégie de Type B (M2 §5, diapositive 42)
"""

import heapq
import time
import math
from player_hex import PlayerHex
from game_state_hex import GameStateHex
from seahorse.game.action import Action
from seahorse.game.game_layout.board import Piece
from seahorse.game.stateless_action import StatelessAction


# Décalages pour les voisins hexagonaux (constante partagée)
_NEIGHBOR_OFFSETS = ((-1, 1), (-1, 0), (1, 0), (1, -1), (0, 1), (0, -1))


class MyPlayer(PlayerHex):
    """
    Joueur IA pour le jeu de Hex utilisant une recherche Alpha-Beta avec
    approfondissement itératif et une heuristique de plus court chemin via Dijkstra.

    Attributs :
        piece_type (str): "R" (Rouge, connecte haut-bas) ou "B" (Bleu, connecte gauche-droite)
    """

    def __init__(self, piece_type: str, name: str = "MyPlayer"):
        super().__init__(piece_type, name)
        self._opponent_type = "B" if piece_type == "R" else "R"
        self._size = 14
        # Précalcul des listes de voisins pour chaque cellule
        self._neighbors_cache = None

    def _init_neighbors(self, size):
        """Précalcule les voisins pour toutes les cellules pour un accès rapide."""
        if self._neighbors_cache is not None and self._size == size:
            return
        self._size = size
        self._neighbors_cache = {}
        for r in range(size):
            for c in range(size):
                nbrs = []
                for dr, dc in _NEIGHBOR_OFFSETS:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < size and 0 <= nc < size:
                        nbrs.append((nr, nc))
                self._neighbors_cache[(r, c)] = tuple(nbrs)

    # =========================================================================
    # POINT D'ENTRÉE PRINCIPAL
    # =========================================================================

    def compute_action(self, current_state: GameStateHex, remaining_time: float = 15 * 60, **kwargs) -> Action:
        """
        Choisit la meilleure action en utilisant la recherche Alpha-Beta à approfondissement itératif.
        (IDS - M1 §5, recommandé dans M2 diapositive 73)
        """
        board = current_state.get_rep()
        self._size = board.get_dimensions()[0]
        self._init_neighbors(self._size)
        env = board.get_env()
        size = self._size

        my_type = current_state.get_active_player().get_piece_type()
        opp_type = "B" if my_type == "R" else "R"

        # Construction d'une grille rapide : 0=vide, 1=Rouge, 2=Bleu
        grid = [0] * (size * size)
        for (r, c), piece in env.items():
            pt = piece.get_type()
            if pt == "R":
                grid[r * size + c] = 1
            else:
                grid[r * size + c] = 2

        num_pieces = len(env)

        # Premier coup : jouer au centre
        if num_pieces == 0:
            center = size // 2
            return StatelessAction({"piece": my_type, "position": (center, center)})

        # Deuxième coup (réponse au premier) : jouer près du centre si disponible
        if num_pieces == 1:
            center = size // 2
            if grid[center * size + center] == 0:
                return StatelessAction({"piece": my_type, "position": (center, center)})
            # Sinon, jouer adjacent au centre
            for nr, nc in self._neighbors_cache[(center, center)]:
                if grid[nr * size + nc] == 0:
                    return StatelessAction({"piece": my_type, "position": (nr, nc)})

        # Obtenir les coups candidats (Stratégie de Type B - M2 diap. 42)
        candidates = self._get_candidates(grid, size)

        if len(candidates) == 1:
            return StatelessAction({"piece": my_type, "position": candidates[0]})

        # Gestion du temps
        empty_count = size * size - num_pieces
        est_moves = max(empty_count // 2, 1)
        time_for_move = remaining_time / max(est_moves, 1) * 1.5
        time_for_move = max(time_for_move, 0.05)
        time_for_move = min(time_for_move, remaining_time - 0.5)
        # Limite : ne pas dépenser plus de 30 secondes pour un seul coup
        time_for_move = min(time_for_move, 30.0)

        if time_for_move <= 0.05:
            pos = self._greedy_move(grid, candidates, my_type, size)
            return StatelessAction({"piece": my_type, "position": pos})

        start_time = time.time()
        best_move = candidates[0]
        is_red = (my_type == "R")

        # Ordonner les candidats pour la racine (M2 diap. 30)
        candidates = self._order_root_moves(grid, candidates, is_red, size)

        # Approfondissement itératif / IDS (M1 §5, M2 diap. 73)
        for depth in range(1, 50):
            elapsed = time.time() - start_time
            if elapsed >= time_for_move * 0.5:
                break

            try:
                score, move = self._search_root(
                    grid, candidates, is_red, size,
                    depth, start_time, time_for_move
                )
                if move is not None:
                    best_move = move
                    # Réordonner : mettre le meilleur coup en premier pour la prochaine itération
                    if move in candidates:
                        candidates.remove(move)
                        candidates.insert(0, move)
                if score >= 9000:
                    break
            except TimeoutError:
                break

        return StatelessAction({"piece": my_type, "position": best_move})

    # =========================================================================
    # HEURISTIQUE DU PLUS COURT CHEMIN DE DIJKSTRA (M2 §5 / M1 §6)
    # =========================================================================

    def _dijkstra(self, grid, for_player_1, size):
        """
        Plus court chemin de Dijkstra pour connecter les deux côtés d'un joueur.

        Basé sur les concepts de recherche gloutonne/A* (M1 §6) :
        - Coût 0 pour ses propres pièces, 1 pour le vide, bloqué pour l'adversaire
        - Joueur 1 (val=1) : haut en bas (lignes)
        - Joueur 2 (val=2) : gauche à droite (colonnes)

        Args:
            grid: tableau plat, 0=vide, 1=joueur1, 2=joueur2
            for_player_1: True si on calcule pour le joueur 1 (nous), False pour l'adversaire
            size: dimension du plateau

        Returns:
            int: le nombre minimum de cellules vides nécessaires pour connecter
        """
        INF = 10000
        own = 1 if for_player_1 else 2
        opp = 2 if for_player_1 else 1

        dist = [INF] * (size * size)
        pq = []

        if for_player_1:
            # Connecter le haut (r=0) au bas (r=size-1)
            for c in range(size):
                idx = c  # ligne 0
                v = grid[idx]
                if v == opp:
                    continue
                cost = 0 if v == own else 1
                if cost < dist[idx]:
                    dist[idx] = cost
                    heapq.heappush(pq, (cost, idx))
        else:
            # Connecter la gauche (c=0) à la droite (c=size-1)
            for r in range(size):
                idx = r * size  # colonne 0
                v = grid[idx]
                if v == opp:
                    continue
                cost = 0 if v == own else 1
                if cost < dist[idx]:
                    dist[idx] = cost
                    heapq.heappush(pq, (cost, idx))

        while pq:
            d, idx = heapq.heappop(pq)
            if d > dist[idx]:
                continue

            r, c = divmod(idx, size)

            # Cible atteinte ?
            if for_player_1 and r == size - 1:
                return d
            if not for_player_1 and c == size - 1:
                return d

            for nr, nc in self._neighbors_cache[(r, c)]:
                nidx = nr * size + nc
                v = grid[nidx]
                if v == opp:
                    continue
                nd = d + (0 if v == own else 1)
                if nd < dist[nidx]:
                    dist[nidx] = nd
                    heapq.heappush(pq, (nd, nidx))

        return INF

    def _evaluate(self, grid, is_red, size):
        """
        Évaluation heuristique (M2 §5, diapositive 39).
        h(s) = distance_adversaire - ma_distance

        Positif = bon pour nous (le maximisateur).
        """
        my_dist = self._dijkstra(grid, True, size)   # joueur 1 = nous
        opp_dist = self._dijkstra(grid, False, size)  # joueur 2 = adversaire

        if not is_red:
            my_dist, opp_dist = opp_dist, my_dist

        if my_dist == 0:
            return 10000
        if opp_dist == 0:
            return -10000

        return (opp_dist - my_dist) * 10

    # =========================================================================
    # COUPS CANDIDATS (Stratégie de Type B - M2 diap. 42)
    # =========================================================================

    def _get_candidates(self, grid, size):
        """Obtient les coups prometteurs : cellules proches des pièces existantes."""
        candidates = set()

        for idx in range(size * size):
            if grid[idx] != 0:
                r, c = divmod(idx, size)
                for nr, nc in self._neighbors_cache[(r, c)]:
                    nidx = nr * size + nc
                    if grid[nidx] == 0:
                        candidates.add((nr, nc))
                        # Voisins de distance 2
                        for nnr, nnc in self._neighbors_cache[(nr, nc)]:
                            if grid[nnr * size + nnc] == 0:
                                candidates.add((nnr, nnc))

        # Inclure la zone centrale
        center = size // 2
        for dr in range(-1, 2):
            for dc in range(-1, 2):
                r, c = center + dr, center + dc
                if 0 <= r < size and 0 <= c < size and grid[r * size + c] == 0:
                    candidates.add((r, c))

        if len(candidates) == 0:
            for idx in range(size * size):
                if grid[idx] == 0:
                    candidates.add(divmod(idx, size))

        return list(candidates)

    # =========================================================================
    # ORDONNANCEMENT DES COUPS (M2 §4, diap. 30)
    # =========================================================================

    def _order_root_moves(self, grid, candidates, is_red, size):
        """
        Ordonne les coups avec un score heuristique rapide pour un meilleur élagage.
        Aux noeuds MAX : étendre les actions avec le plus haut score en premier (M2 diap. 30).
        """
        my_piece = 1 if is_red else 2
        opp_piece = 2 if is_red else 1
        scored = []
        center = (size - 1) / 2.0

        for (r, c) in candidates:
            # Proximité au centre
            score = -(abs(r - center) + abs(c - center)) * 0.5

            # Évaluation rapide : simuler le placement et vérifier l'amélioration du chemin
            idx = r * size + c
            grid[idx] = my_piece  # placer temporairement notre pièce
            my_d = self._dijkstra(grid, is_red, size)
            grid[idx] = 0  # annuler

            # Moins de distance = meilleur pour nous
            score += (14 - my_d) * 2

            # Bonus d'adjacence
            for nr, nc in self._neighbors_cache[(r, c)]:
                v = grid[nr * size + nc]
                if v == my_piece:
                    score += 1.5
                elif v == opp_piece:
                    score += 0.5

            scored.append((score, r, c))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [(r, c) for (_, r, c) in scored]

    def _quick_order(self, candidates, grid, is_red, size, maximizing):
        """Ordonnancement rapide pour les noeuds internes (distance au centre + adjacence)."""
        current_piece = (1 if is_red else 2) if maximizing else (2 if is_red else 1)
        other_piece = 3 - current_piece
        center = (size - 1) / 2.0
        scored = []

        for (r, c) in candidates:
            score = -(abs(r - center) + abs(c - center))
            for nr, nc in self._neighbors_cache[(r, c)]:
                v = grid[nr * size + nc]
                if v == current_piece:
                    score += 2
                elif v == other_piece:
                    score += 1
            scored.append((score, r, c))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [(r, c) for (_, r, c) in scored]

    # =========================================================================
    # RECHERCHE ALPHA-BETA (M2 §3-4, diaps. 17 et 25)
    # =========================================================================

    def _search_root(self, grid, candidates, is_red, size,
                     max_depth, start_time, time_limit):
        """Alpha-beta au niveau racine retournant (score, meilleur_coup)."""
        alpha = -math.inf
        beta = math.inf
        best_move = candidates[0]
        best_score = -math.inf

        # Limiter les candidats à la racine en fonction du nombre de pièces sur le plateau
        max_root = min(len(candidates), 40)

        for i, (r, c) in enumerate(candidates[:max_root]):
            if time.time() - start_time >= time_limit * 0.85:
                raise TimeoutError()

            idx = r * size + c
            grid[idx] = 1 if is_red else 2  # Notre pièce

            score = self._alpha_beta(
                grid, is_red, size,
                max_depth - 1, alpha, beta, False,
                start_time, time_limit
            )

            grid[idx] = 0  # Annuler

            if score > best_score:
                best_score = score
                best_move = (r, c)

            alpha = max(alpha, best_score)
            if best_score >= beta:
                break

        return best_score, best_move

    def _alpha_beta(self, grid, is_red, size,
                    depth, alpha, beta, maximizing,
                    start_time, time_limit):
        """
        Alpha-Beta avec limite de profondeur (M2 §3-4).

        Stratégie de Type A (M2 diap. 36) : rechercher jusqu'à une profondeur
        fixée, puis évaluer avec une heuristique.
        """
        if time.time() - start_time >= time_limit * 0.85:
            raise TimeoutError()

        # Évaluer les noeuds feuilles (Stratégie Type A - M2 diap. 36)
        if depth == 0:
            return self._evaluate(grid, is_red, size)

        # Vérifier les états terminaux
        my_d = self._dijkstra(grid, is_red, size)
        if my_d == 0:
            return 10000
        opp_d = self._dijkstra(grid, not is_red, size)
        if opp_d == 0:
            return -10000

        # Obtenir et ordonner les candidats
        candidates = self._get_candidates(grid, size)
        if not candidates:
            return self._evaluate(grid, is_red, size)

        # Limiter le facteur de branchement aux niveaux profonds (Type B - M2 diap. 42)
        if depth == 1:
            limit = 12
        elif depth == 2:
            limit = 16
        else:
            limit = 20

        ordered = self._quick_order(candidates, grid, is_red, size, maximizing)
        ordered = ordered[:limit]

        piece_val = (1 if is_red else 2) if maximizing else (2 if is_red else 1)

        if maximizing:
            best = -math.inf
            for (r, c) in ordered:
                idx = r * size + c
                grid[idx] = piece_val
                score = self._alpha_beta(
                    grid, is_red, size,
                    depth - 1, alpha, beta, False,
                    start_time, time_limit
                )
                grid[idx] = 0

                best = max(best, score)
                alpha = max(alpha, best)
                if best >= beta:  # Élagage (M2 diap. 25)
                    break
            return best
        else:
            best = math.inf
            for (r, c) in ordered:
                idx = r * size + c
                grid[idx] = piece_val
                score = self._alpha_beta(
                    grid, is_red, size,
                    depth - 1, alpha, beta, True,
                    start_time, time_limit
                )
                grid[idx] = 0

                best = min(best, score)
                beta = min(beta, best)
                if best <= alpha:  # Élagage (M2 diap. 25)
                    break
            return best

    # =========================================================================
    # REPLI GLOUTON (GREEDY FALLBACK)
    # =========================================================================

    def _greedy_move(self, grid, candidates, my_type, size):
        """Coup glouton rapide lorsque le temps est critique."""
        is_red = (my_type == "R")
        best_score = -math.inf
        best_pos = candidates[0]
        my_piece = 1 if is_red else 2

        for (r, c) in candidates[:20]:
            idx = r * size + c
            grid[idx] = my_piece
            score = self._evaluate(grid, is_red, size)
            grid[idx] = 0
            if score > best_score:
                best_score = score
                best_pos = (r, c)

        return best_pos
