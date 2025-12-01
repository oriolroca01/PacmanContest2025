# my_team.py
# Two Adaptative agents (identical). Compatible with the Berkeley Capture framework.
# Saves no weights to disk by default (learning is per-execution). Add persistence if desired.

import random
from capture_agents import CaptureAgent
from game import Directions
from util import nearest_point

from util import PriorityQueue

def create_team(first_index, second_index, is_red,
                first='AdaptativeAgent', second='AdaptativeAgent', num_training=0):
    """
    Create a team of two agents: one prefers offense, one prefers defense.
    """
    return [
        AdaptativeAgent(first_index, preferred_role='offensive'),
        AdaptativeAgent(second_index, preferred_role='defensive')
    ]

class ReflexCaptureAgent(CaptureAgent):
    """
    Base agent with useful utilities to be used by AdaptativeAgent.
    """

    def __init__(self, index, time_for_computing=.1):
        super().__init__(index, time_for_computing)
        self.start = None
        self.last_positions = []
        self.loop_threshold = 3

        self.escape_mode = False
        self.escape_timer = 0
        self.escape_duration = 5  # steps to to escape
        self.escape_target = None

        self.stuck_counter = 0
        self.stuck_threshold = 3
        self.last_real_pos = None

        self.patrol_index = 0

    def register_initial_state(self, game_state):
        self.start = game_state.get_agent_position(self.index)
        super().register_initial_state(game_state)
        self.last_positions = []

    def detect_loop(self, current_pos):
        if current_pos is None:
            return False

        self.last_positions.append(current_pos)
        if len(self.last_positions) > self.loop_threshold + 1:
            self.last_positions.pop(0)

        # 1. Stuck in place: all recent positions are the same
        if len(self.last_positions) >= self.loop_threshold:
            if all(pos == self.last_positions[0] for pos in self.last_positions):
                return True

        # 2. Simple oscillation: A-B-A pattern
        seq = self.last_positions
        if len(seq) >= 4 and len(set(seq[-4:])) <= 2:
            return True

        # 3. Small cycle detection: repeating subsequence
        for size in (2, 3):
            if len(seq) >= size * 2:
                if seq[-size:] == seq[-2*size:-size]:
                    return True

        return False

    def navigate_to_target(self, game_state, target):
        """
        Navigate to the target using greedy distance minimization.
        Returns an action string.
        """
        actions = game_state.get_legal_actions(self.index)
        if not actions:
            return Directions.STOP
        if 'Stop' in actions and len(actions) > 1:
            actions.remove('Stop')

        best_action = None
        shortest_distance = float('inf')

        for action in actions:
            successor = game_state.generate_successor(self.index, action)
            successor_pos = successor.get_agent_position(self.index)
            if successor_pos is None or target is None:
                continue
            try:
                dist = self.get_maze_distance(successor_pos, target)
            except Exception:
                dist = abs(successor_pos[0] - target[0]) + abs(successor_pos[1] - target[1])
            if dist < shortest_distance:
                best_action = action
                shortest_distance = dist

        return best_action or random.choice(actions)
    
    def astar_navigate(self, game_state, target, avoid_ghosts=True):
        """
        A* pathfinding to target, optionally avoiding ghosts.
        Returns the first action in the optimal path.
        
        Args:
            game_state: Current game state
            target: Goal position (x, y)
            avoid_ghosts: If True, add penalty for positions near ghosts
        """
        
        start = game_state.get_agent_position(self.index)
        
        # If we're already at target, stop
        if start == target:
            return Directions.STOP
        
        # Get ghosts if we want to avoid them
        ghosts = []
        if avoid_ghosts:
            ghosts = self.get_visible_ghosts(game_state)
        
        # Priority queue: stores (position, path_of_actions)
        frontier = PriorityQueue()
        frontier.push((start, []), 0)
        explored = set()

        max_iterations = 300  # Prevent infinite loops
        iterations = 0
        
        while not frontier.is_empty() and iterations < max_iterations:
            iterations += 1
            current_pos, path = frontier.pop()

            # Goal test
            if current_pos == target:
                return path[0] if path else Directions.STOP

            # Skip if already explored
            if current_pos in explored:
                continue
            explored.add(current_pos)

            # Expand neighbors from the current search node using layout walls
            x, y = int(current_pos[0]), int(current_pos[1])
            layout = game_state.data.layout
            neighbor_list = []
            if not layout.is_wall((x + 1, y)):
                neighbor_list.append(((x + 1, y), Directions.EAST))
            if not layout.is_wall((x - 1, y)):
                neighbor_list.append(((x - 1, y), Directions.WEST))
            if not layout.is_wall((x, y + 1)):
                neighbor_list.append(((x, y + 1), Directions.NORTH))
            if not layout.is_wall((x, y - 1)):
                neighbor_list.append(((x, y - 1), Directions.SOUTH))

            for (next_pos, action) in neighbor_list:
                if next_pos in explored:
                    continue

                new_path = path + [action]
                g_cost = len(new_path)

                try:
                    h_cost = self.get_maze_distance(next_pos, target)
                except Exception:
                    h_cost = abs(next_pos[0] - target[0]) + abs(next_pos[1] - target[1])

                ghost_penalty = 0
                if avoid_ghosts and ghosts:
                    for ghost_pos in ghosts:
                        try:
                            dist_to_ghost = self.get_maze_distance(next_pos, ghost_pos)
                        except Exception:
                            dist_to_ghost = abs(next_pos[0] - ghost_pos[0]) + abs(next_pos[1] - ghost_pos[1])
                        if dist_to_ghost <= 1:
                            ghost_penalty += 100
                        elif dist_to_ghost == 2:
                            ghost_penalty += 40
                        elif dist_to_ghost == 3:
                            ghost_penalty += 15

                f_cost = g_cost + h_cost + ghost_penalty
                frontier.push((next_pos, new_path), f_cost)
        
        # No path found - try greedy first
        greedy_action = self.navigate_to_target(game_state, target)
        
        # If greedy also gives STOP, pick a random legal action
        if greedy_action == Directions.STOP:
            actions = game_state.get_legal_actions(self.index)
            if 'Stop' in actions and len(actions) > 1:
                actions.remove('Stop')
            return random.choice(actions) if actions else Directions.STOP
    
        return greedy_action
    
    def should_use_astar(self, game_state):
        """
        Decide whether to use A* (slower but smarter) or greedy (fast but dumb).
        Use A* when:
        - Ghosts are visible and somewhat close
        - Carrying food (more careful)
        Returns: True if should use A*, False for greedy
        """
        ghosts = self.get_visible_ghosts(game_state)
        
        # No ghosts visible: greedy is fine
        if not ghosts:
            return False
        
        my_pos = game_state.get_agent_position(self.index)
        carrying = game_state.get_agent_state(self.index).num_carrying
        
        # Check closest ghost distance
        min_ghost_dist = min(self.get_maze_distance(my_pos, g) for g in ghosts)
        
        # Use A* if ghost is close OR we're carrying food
        if min_ghost_dist <= 5 or carrying > 0:
            return True
        
        return False

    def get_escape_action(self, game_state):
        """
        Escape:
        - If enemy adjacent: pick action that maximizes min distance to enemies.
        - Otherwise: choose/commit to a safe home-side target far from enemies,
          start escape_mode for escape_duration steps and use A* to that target.
        """
        actions = game_state.get_legal_actions(self.index)
        if not actions:
            return Directions.STOP
        if 'Stop' in actions and len(actions) > 1:
            actions.remove('Stop')

        my_pos = game_state.get_agent_position(self.index)
        enemies = [game_state.get_agent_state(i) for i in self.get_opponents(game_state)]
        enemy_positions = [e.get_position() for e in enemies if e.get_position() is not None]

        # If enemy adjacent, pick local action that maximizes distance to enemies plus novelty
        if enemy_positions and any(self.get_maze_distance(my_pos, ep) <= 1 for ep in enemy_positions):
            best_action = None
            best_score = -float('inf')
            for action in actions:
                succ = game_state.generate_successor(self.index, action)
                pos = succ.get_agent_position(self.index)
                if pos is None:
                    continue
                # safety: min distance to enemies
                min_dist = min(self.get_maze_distance(pos, ep) for ep in enemy_positions)
                # novelty: prefer positions not recently visited
                novelty = 1 if pos not in self.last_positions else -0.5
                score = (min_dist * 2.0) + novelty
                if score > best_score:
                    best_score = score
                    best_action = action
            if best_action:
                # Enter escape_mode to prevent flip-flop next ticks
                self.escape_mode = True
                self.escape_timer = self.escape_duration
                self.escape_target = None
                return best_action

        # Otherwise choose a home-side safe retreat target far from enemies
        home_positions = self.get_home_boundary_positions(game_state)
        if not home_positions:
            # fallback: prefer any action not in last_positions
            unvisited = [a for a in actions if game_state.generate_successor(self.index, a).get_agent_position(self.index) not in self.last_positions]
            return random.choice(unvisited) if unvisited else random.choice(actions)

        # score boundary positions by distance to nearest enemy (want far)
        def safe_score(pos):
            if not enemy_positions:
                return 0
            return min(self.get_maze_distance(pos, ep) for ep in enemy_positions)

        # pick the boundary tile with maximum safe_score (farthest from enemies)
        best_home = max(home_positions, key=safe_score)
        self.escape_target = best_home
        self.escape_mode = True
        self.escape_timer = self.escape_duration

        # Commit to moving towards escape_target using A* (ignore light ghost penalty to ensure retreat)
        action = self.astar_navigate(game_state, self.escape_target, avoid_ghosts=False)
        # If astar fails (STOP), fall back to local selection that increases distance
        if action == Directions.STOP:
            # local safety scoring as fallback
            best_action = None
            best_score = -float('inf')
            for action in actions:
                pos = game_state.generate_successor(self.index, action).get_agent_position(self.index)
                if pos is None:
                    continue
                min_dist = min(self.get_maze_distance(pos, ep) for ep in enemy_positions) if enemy_positions else 0
                novelty = 1 if pos not in self.last_positions else -0.5
                score = (min_dist * 1.5) + novelty - (0 if pos != best_home else 0)
                if score > best_score:
                    best_score = score
                    best_action = action
            return best_action if best_action else random.choice(actions)
        return action

    def get_closest_position(self, current_pos, positions):
        """
        Find the closest position from a list of positions.
        """
        if not positions or current_pos is None:
            return None
        return min(positions, key=lambda pos: self.get_maze_distance(current_pos, pos))

    def get_home_boundary_positions(self, game_state):
        """
        Get positions along the home boundary (the vertical mid line adjacent to your side).
        """
        mid_width = game_state.data.layout.width // 2
        height = game_state.data.layout.height
        is_red = game_state.is_on_red_team(self.index)
        mid = game_state.data.layout.width // 2
        if is_red:
            boundary_x = mid - 1
        else:
            boundary_x = mid

        positions = []
        for y in range(height):
            if not game_state.has_wall(boundary_x, y):
                positions.append((boundary_x, y))

        return positions

    def get_visible_ghosts(self, game_state):
        """
        Returns positions of visible ghosts (opponents that are not pacman and have a known position).
        """
        enemies = [game_state.get_agent_state(i) for i in self.get_opponents(game_state)]
        visible = []
        for e in enemies:
            pos = e.get_position()
            if pos is not None and (not e.is_pacman):
                visible.append(pos)
        return visible


class AdaptativeAgent(ReflexCaptureAgent):
    """
    AdaptativeAgent: An agent that dynamically switches between offensive and defensive modes,
    but prefers a given role.
    """

    def __init__(self, index, time_for_computing=.1, preferred_role='offensive'):
        super().__init__(index, time_for_computing)
        self.preferred_role = preferred_role  # 'offensive' or 'defensive'
        self.mode = preferred_role
        self.returning_home = False
        # Patrol state
        self.patrol_waypoints = None
        self.patrol_index = 0
        self.patrol_linger = 3
        self.patrol_stay = 0
        self.boundary_recent = []

    ###############################################
    # CHOOSE ACTION
    ###############################################
    def choose_action(self, game_state):
        """
        Decide on an action dynamically based on current mode and situation.
        1. If carrying enough food, return home.
        2. If ghost is near and close to home, return home.
        3. If stuck in loop or not moving, use escape action and/or switch mode.
        4. Otherwise, act based on current mode (offensive/defensive).
        """
        current_pos = game_state.get_agent_position(self.index)
        carrying = game_state.get_agent_state(self.index).num_carrying

        # --- Stuck detection and forced mode switch ---
        if self.last_real_pos == current_pos:
            self.stuck_counter += 1
        else:
            self.stuck_counter = 0
        self.last_real_pos = current_pos

        if self.stuck_counter >= self.stuck_threshold:
            # Switch mode to break deadlock
            if self.mode == 'offensive':
                self.mode = 'defensive'
            else:
                self.mode = 'offensive'
            actions = game_state.get_legal_actions(self.index)
            if 'Stop' in actions and len(actions) > 1:
                actions.remove('Stop')
            self.stuck_counter = 0
            return random.choice(actions)
        # ----------------------------------------------

        # If currently in escape mode, decrement timer and continue retreating
        if getattr(self, 'escape_mode', False):
            if self.escape_timer > 0:
                self.escape_timer -= 1
                # If an escape_target was set, use A* to commit to it; otherwise use local escape
                if self.escape_target:
                    return self.astar_navigate(game_state, self.escape_target, avoid_ghosts=False)
                else:
                    return self.get_escape_action(game_state)
            else:
                # escape finished
                self.escape_mode = False
                self.escape_target = None
                self.escape_timer = 0

        # If carrying enough food, start returning home
        if carrying >= 5:
            self.returning_home = True

        # If returning home, keep doing so until food is deposited
        if self.returning_home:
            return self.return_to_base(game_state)

        # Only update mode if not returning home
        self.update_mode(game_state)

        ghosts = self.get_visible_ghosts(game_state)

        if self.is_ghost_near(current_pos, ghosts) and self.is_close_to_home(game_state, current_pos):
            return self.return_to_base(game_state)

        if self.detect_loop(current_pos):
            return self.get_escape_action(game_state)

        if self.mode == 'offensive':
            return self.offensive_action(game_state)
        else:
            return self.defensive_action(game_state)

    # -----------------------
    # Mode and behaviors
    # -----------------------
    def update_mode(self, game_state):
        """
        Update the mode dynamically based on the game state, but prefer the agent's preferred role.
        """
        score = self.get_score(game_state)
        time_left = game_state.data.timeleft
        carrying = game_state.get_agent_state(self.index).num_carrying
        is_red_team = game_state.is_on_red_team(self.index)
        score_diff = score if is_red_team else -score

        invaders = self.get_invaders(game_state)
        food_left = len(self.get_food(game_state).as_list())

        # --- NEW LOGIC: If all visible enemies are on their own side, go offensive ---
        opponents = [game_state.get_agent_state(i) for i in self.get_opponents(game_state)]
        visible_opponents = [o for o in opponents if o.get_position() is not None]
        if visible_opponents:
            all_on_enemy_side = all(not o.is_pacman for o in visible_opponents)
            if all_on_enemy_side:
                self.mode = 'offensive'
                return
            else:
                self.mode = 'defensive'
                return

        # If there are invaders, always defend
        if invaders:
            self.mode = 'defensive'
        # If no food left, defend
        elif food_left == 0:
            self.mode = 'defensive'
        # If carrying a lot, return home (defend)
        elif carrying >= 5:
            self.mode = 'defensive'
        # If time is running out and we're winning, defend
        elif time_left < 200 and score_diff > 0:
            self.mode = 'defensive'
        # Otherwise, prefer the agent's preferred role
        else:
            self.mode = self.preferred_role

    def offensive_action(self, game_state):
        """
        Collect food while avoiding ghosts.
        """
        food_list = self.get_food(game_state).as_list()
        my_pos = game_state.get_agent_position(self.index)
        carrying = game_state.get_agent_state(self.index).num_carrying

        if not food_list:
            return self.return_to_base(game_state)

        ghosts = self.get_visible_ghosts(game_state)

        # If ghost nearby, retreat
        if self.is_ghost_near(my_pos, ghosts):
            return self.retreat_from_ghosts(game_state, ghosts)

        capsules = self.get_capsules(game_state)
        if capsules and carrying >= 2:  # only if we already have food
            target = min(capsules, key=lambda c: self.get_maze_distance(my_pos, c))
            return self.astar_navigate(game_state, target, avoid_ghosts=False)

        # Default: collect food
        target = self.get_closest_position(my_pos, food_list)
        
        # Use A* when ghosts are nearby, greedy otherwise
        if self.should_use_astar(game_state):
            return self.astar_navigate(game_state, target, avoid_ghosts=True)
        else:
            return self.navigate_to_target(game_state, target)

    def defensive_action(self, game_state):
        """
        Patrol the home boundary or chase invaders.
        If stuck patrolling the same spot for too long, go attack!
        """
        invaders = self.get_invaders(game_state)
        my_pos = game_state.get_agent_position(self.index)

        # Chase invaders if any
        if invaders:
            closest_invader = self.get_closest_position(my_pos, invaders)
            return self.astar_navigate(game_state, closest_invader, avoid_ghosts=False)

        # If we detect a loop while idle, break symmetry with a random legal move
        if self.detect_loop(my_pos):
            actions = game_state.get_legal_actions(self.index)
            if 'Stop' in actions and len(actions) > 1:
                actions.remove('Stop')
            return random.choice(actions) if actions else Directions.STOP

        # Choose a single guard target on our boundary (prefer corridor-like tiles)
        if not hasattr(self, "guard_target") or self.guard_target is None:
            boundary_positions = self.get_home_boundary_positions(game_state)

            def open_neighbors(pos):
                x, y = int(pos[0]), int(pos[1])
                layout = game_state.data.layout
                cnt = 0
                if not layout.is_wall((x + 1, y)):
                    cnt += 1
                if not layout.is_wall((x - 1, y)):
                    cnt += 1
                if not layout.is_wall((x, y + 1)):
                    cnt += 1
                if not layout.is_wall((x, y - 1)):
                    cnt += 1
                return cnt

            corridor_tiles = [p for p in boundary_positions if open_neighbors(p) <= 2]
            candidates = corridor_tiles or boundary_positions

            # Prefer the candidate closest to our start position
            self.guard_target = self.get_closest_position(self.start, candidates) if candidates else None

        # If we still have no target, do a safe random move
        if not self.guard_target:
            actions = game_state.get_legal_actions(self.index)
            if 'Stop' in actions and len(actions) > 1:
                actions.remove('Stop')
            return random.choice(actions) if actions else Directions.STOP

        # Move to/hold the guard tile
        if my_pos == self.guard_target:
            # Stay put unless loop detected (handled above)
            actions = game_state.get_legal_actions(self.index)
            return Directions.STOP if Directions.STOP in actions else random.choice(actions)

        return self.astar_navigate(game_state, self.guard_target, avoid_ghosts=False)

    # -----------------------
    # Utility behavioral helpers
    # -----------------------
    def is_ghost_near(self, position, ghosts, threshold=3):
        if position is None:
            return False
        for ghost in ghosts:
            if self.get_maze_distance(position, ghost) <= threshold:
                return True
        return False

    def is_close_to_home(self, game_state, position, threshold=5):
        if position is None:
            return False
        home_positions = self.get_home_boundary_positions(game_state)
        for home_pos in home_positions:
            if self.get_maze_distance(position, home_pos) <= threshold:
                return True
        return False

    def retreat_from_ghosts(self, game_state, ghosts):
        """
        Move away from ghosts, prioritizing safety and returning home.
        """
        my_pos = game_state.get_agent_position(self.index)
        
        # If stuck in loop while retreating, use escape action
        if self.detect_loop(my_pos):
            return self.get_escape_action(game_state)
        
        # If close to home, just go home
        if self.is_close_to_home(game_state, my_pos):
            return self.return_to_base(game_state)

        # Regular retreat logic: maximize distance to all ghosts
        actions = game_state.get_legal_actions(self.index)
        if not actions:
            return Directions.STOP
        if 'Stop' in actions and len(actions) > 1:
            actions.remove('Stop')

        safest_action = None
        best_score = -float('inf')
        
        for action in actions:
            successor = game_state.generate_successor(self.index, action)
            successor_pos = successor.get_agent_position(self.index)
            
            if successor_pos is None:
                continue
            
            # Calculate total safety score based on ALL ghosts
            safety_score = 0
            for ghost in ghosts:
                dist_to_ghost = self.get_maze_distance(successor_pos, ghost)
                # Add distance to each ghost (farther = better)
                safety_score += dist_to_ghost
                
                # Extra penalty for being very close
                if dist_to_ghost <= 1:
                    safety_score -= 100  # Almost certain death
                elif dist_to_ghost <= 2:
                    safety_score -= 20
            
            # Bonus if this move gets us closer to home
            home_positions = self.get_home_boundary_positions(game_state)
            if home_positions:
                closest_home = self.get_closest_position(successor_pos, home_positions)
                dist_to_home = self.get_maze_distance(successor_pos, closest_home)
                safety_score -= dist_to_home * 0.5  # Slight preference for home direction
            
            if safety_score > best_score:
                best_score = safety_score
                safest_action = action

        return safest_action if safest_action else random.choice(actions)

    def get_invaders(self, game_state):
        """
        Identify opponent pacmen (invaders) on our side and return their positions.
        """
        opponents = [game_state.get_agent_state(i) for i in self.get_opponents(game_state)]
        invaders = []
        for o in opponents:
            pos = o.get_position()
            if pos is not None and o.is_pacman:
                invaders.append(pos)
        return invaders

    def return_to_base(self, game_state):
        my_pos = game_state.get_agent_position(self.index)
        home_positions = self.get_home_boundary_positions(game_state)
        if not home_positions or my_pos is None:
            legal = game_state.get_legal_actions(self.index)
            if legal:
                return random.choice(legal)
            return Directions.STOP
        target = self.get_closest_position(my_pos, home_positions)
        return self.astar_navigate(game_state, target, avoid_ghosts=True)
    
