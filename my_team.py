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
        self.loop_threshold = 5

    def register_initial_state(self, game_state):
        self.start = game_state.get_agent_position(self.index)
        super().register_initial_state(game_state)
        self.last_positions = []

    def detect_loop(self, current_pos):
        """
        Detects loops based on recent positions.
        Returns True if stuck in a pattern.
        """
        if current_pos is None:
            return False
        
        self.last_positions.append(current_pos)
        if len(self.last_positions) > self.loop_threshold:
            self.last_positions.pop(0)

        # Need enough history to detect pattern
        if len(self.last_positions) < self.loop_threshold:
            return False
        
        # Check for oscillation between 2 positions (A-B-A-B-A)
        unique_positions = set(self.last_positions)
        if len(unique_positions) <= 2:
            return True
        
        # Check for small cycle (A-B-C-A-B-C)
        if len(unique_positions) <= 3:
            # Count if positions repeat in pattern
            position_counts = {}
            for pos in self.last_positions:
                position_counts[pos] = position_counts.get(pos, 0) + 1
            
            # If any position appears more than once, likely a loop
            if any(count >= 2 for count in position_counts.values()):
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
                # Return first action in path
                return path[0] if path else Directions.STOP
            
            # Skip if already explored
            if current_pos in explored:
                continue
            explored.add(current_pos)
            
            # Get legal actions from current position
            # We need to temporarily move agent to current_pos in our search
            actions = game_state.get_legal_actions(self.index)
            
            for action in actions:
                if action == Directions.STOP:
                    continue
                
                # Generate successor
                successor = game_state.generate_successor(self.index, action)
                next_pos = successor.get_agent_position(self.index)
                
                # Skip if already explored
                if next_pos in explored:
                    continue
                
                # Calculate costs
                # g(n): actual cost from start (path length)
                new_path = path + [action]
                g_cost = len(new_path)
                
                # h(n): heuristic cost to goal (maze distance)
                h_cost = self.get_maze_distance(next_pos, target)
                
                # Add ghost penalty to f(n) if avoiding ghosts
                ghost_penalty = 0
                if avoid_ghosts and ghosts:
                    for ghost_pos in ghosts:
                        dist_to_ghost = self.get_maze_distance(next_pos, ghost_pos)
                        # Heavy penalty for being very close to ghosts
                        if dist_to_ghost <= 1:
                            ghost_penalty += 100  # Almost certain death
                        elif dist_to_ghost <= 2:
                            ghost_penalty += 40
                        elif dist_to_ghost <= 3:
                            ghost_penalty += 15
                
                # f(n) = g(n) + h(n) + ghost_penalty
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
        Emergency action when stuck in a loop.
        If an enemy is adjacent, step back to previous position if possible.
        Otherwise, try to move to a position we haven't been to recently.
        If all else fails, pick a random action.
        """
        actions = game_state.get_legal_actions(self.index)
        if 'Stop' in actions and len(actions) > 1:
            actions.remove('Stop')

        if not actions:
            return Directions.STOP

        current_pos = game_state.get_agent_position(self.index)
        # Find the last position that is not the current position
        prev_pos = None
        for pos in reversed(self.last_positions[:-1]):
            if pos != current_pos:
                prev_pos = pos
                break

        # Get positions we'd reach with each action
        action_positions = []
        for action in actions:
            successor = game_state.generate_successor(self.index, action)
            next_pos = successor.get_agent_position(self.index)
            action_positions.append((action, next_pos))

        # Check for adjacent enemies
        enemies = [game_state.get_agent_state(i) for i in self.get_opponents(game_state)]
        enemy_positions = [e.get_position() for e in enemies if e.get_position() is not None]
        adjacent_enemy = any(self.get_maze_distance(current_pos, ep) == 1 for ep in enemy_positions)

        # If enemy is adjacent and possible, step back to previous position
        if adjacent_enemy and prev_pos is not None:
            for action, pos in action_positions:
                if pos == prev_pos:
                    return action

        # Prefer actions that take us to positions we haven't visited recently
        unvisited_actions = [action for action, pos in action_positions if pos not in self.last_positions]
        if unvisited_actions:
            return random.choice(unvisited_actions)

        # If all positions visited, pick a random action (force movement)
        return random.choice(actions)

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

    ###############################################
    # CHOOSE ACTION
    ###############################################
    def choose_action(self, game_state):
        """
        Decide on an action dynamically based on current mode and situation.
        1. If carrying enough food, return home.
        2. If ghost is near and close to home, return home.
        3. If stuck in loop, use escape action.
        4. Otherwise, act based on current mode (offensive/defensive).
        """
        current_pos = game_state.get_agent_position(self.index)
        carrying = game_state.get_agent_state(self.index).num_carrying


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

        if invaders:
            closest_invader = self.get_closest_position(my_pos, invaders)
            return self.astar_navigate(game_state, closest_invader, avoid_ghosts=False)

        # If stuck on the same boundary position for too long, go attack!
        if self.detect_loop(my_pos):
            # Go attack: switch to offensive mode for a while
            self.mode = 'offensive'
            return self.offensive_action(game_state)

        # Patrol home boundary (move along boundary, not just to closest)
        boundary_positions = self.get_home_boundary_positions(game_state)
        # Try to pick a boundary position not recently visited
        unvisited = [pos for pos in boundary_positions if pos not in self.last_positions]
        if unvisited:
            target = self.get_closest_position(my_pos, unvisited)
        else:
            target = self.get_closest_position(my_pos, boundary_positions)
        return self.navigate_to_target(game_state, target)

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
    
