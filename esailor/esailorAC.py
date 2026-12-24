import numpy as np
import matplotlib.pyplot as plt
import random
import math
from scipy.interpolate import splprep, splev
from scipy.spatial.distance import cdist  # Add this import
from matplotlib.collections import LineCollection  # Add this import

# Constants
GRID_SIZE = 41  # Size of the local occupancy grid
GRID_RESOLUTION = 5  # Cell size in meters
NUM_ANTS = 100  # Increased number of ants
MAX_ITERATIONS = 100  # Increased iterations
PHEROMONE_DECAY = 0.6  # Adjusted decay
ALPHA = 1.0  # Reduced pheromone influence
BETA = 2.0  # Kept heuristic influence
INITIAL_PHEROMONE = 1.0
BOAT_CELL = 2
LIDAR_RANGE = 150
# 3 meters converted to grid cells
MIN_SAFETY_DISTANCE = int(3/GRID_RESOLUTION)
# Slightly larger than safety distance
OBSTACLE_BUFFER = int(6/GRID_RESOLUTION)
SEARCH_RADIUS = 4  # For obstacle detection
SMOOTHING_FACTOR = 0.5  # For path smoothing

# Add distance cache


class DistanceCache:
    def __init__(self, grid_size):
        self.cache = {}
        self.grid_size = grid_size

    def get_distance(self, point1, point2):
        key = (point1, point2)
        if key not in self.cache:
            self.cache[key] = np.sqrt(
                (point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)

        return self.cache[key]

# Class for the local occupancy grid


# Define required constants (adjust as needed)
MIN_SAFETY_DISTANCE = 2
BOAT_CELL = 2  # Set a value representing the boat cell
INITIAL_PHEROMONE = 1.0


class LocalOccupancyGridMap:
    def __init__(self, cell_size, grid_size):
        self.cell_size = cell_size
        self.grid_size = grid_size
        self.occupancy_grid = np.zeros((grid_size, grid_size), dtype=int)
        self.cell_position = (grid_size // 2, grid_size //
                              2)  # Set boat position first
        self.occupancy_grid[self.cell_position] = BOAT_CELL
        self.scatter_obstacles()  # Then add obstacles
        self.pheromones = np.full((grid_size, grid_size), INITIAL_PHEROMONE)

    def scatter_obstacles(self):
        num_obstacles = int(self.grid_size * self.grid_size * 0.1)
        for _ in range(num_obstacles):
            x = random.randint(0, self.grid_size - 1)
            y = random.randint(0, self.grid_size - 1)
            # Don't place obstacles near start (boat) position or potential goal areas
            if (abs(x - self.cell_position[0]) > 5 and abs(y - self.cell_position[1]) > 5):
                self.occupancy_grid[x, y] = 1

    def add_obstacle_buffer(self, buffer_distance, start, goal):
        """Enhanced buffer zone for safer navigation"""
        buffer_cells = max(MIN_SAFETY_DISTANCE, int(
            buffer_distance / self.cell_size))
        new_grid = np.copy(self.occupancy_grid)

        # Converter waypoints para índices da grade
        start = (min(self.grid_size - 1, max(0, start[0] // self.cell_size)),
                 min(self.grid_size - 1, max(0, start[1] // self.cell_size)))

        goal = (min(self.grid_size - 1, max(0, goal[0] // self.cell_size)),
                min(self.grid_size - 1, max(0, goal[1] // self.cell_size)))

        # Increase the safe zone around the start and destination
        safe_radius = MIN_SAFETY_DISTANCE + 1
        safe_zones = [start, goal]

        for x in range(self.grid_size):
            for y in range(self.grid_size):
                if self.occupancy_grid[x, y] == 1:
                    for i in range(max(0, x - buffer_cells), min(self.grid_size, x + buffer_cells + 1)):
                        for j in range(max(0, y - buffer_cells), min(self.grid_size, y + buffer_cells + 1)):
                            try:
                                in_safe_zone = any(
                                    math.sqrt((i - sz[0])**2 +
                                              (j - sz[1])**2) <= safe_radius
                                    for sz in safe_zones
                                )
                                if not in_safe_zone and math.sqrt((x - i)**2 + (y - j)**2) <= buffer_cells:
                                    new_grid[i, j] = 1
                            except ValueError as e:
                                print(
                                    f"Math domain error: {e}, at i={i}, j={j}, sz={sz}")

        # Ensure start and end points are clear
        for sz in safe_zones:
            if 0 <= sz[0] < self.grid_size and 0 <= sz[1] < self.grid_size:
                new_grid[sz] = 0  # Now we check if the index is valid

        # Set the boat cell correctly
        new_grid[self.cell_position] = BOAT_CELL
        self.occupancy_grid = new_grid


def get_neighbors(position, occupancy_grid, safety=True):
    """Get valid neighboring cells, with optional safety check."""
    neighbors = []
    x, y = position
    for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]:
        nx, ny = x + dx, y + dy
        if 0 <= nx < occupancy_grid.shape[0] and 0 <= ny < occupancy_grid.shape[1]:
            if occupancy_grid[nx, ny] != 1:  # Check for non-obstacle cells
                if safety:
                    # Check if position maintains minimum safety distance
                    if get_distance_to_nearest_obstacle((nx, ny), occupancy_grid) >= MIN_SAFETY_DISTANCE:
                        neighbors.append((nx, ny))
                else:
                    # Skip safety check if safety=False
                    neighbors.append((nx, ny))
    return neighbors


def get_distance_to_nearest_obstacle(point, occupancy_grid, obstacle_positions=None):
    """Optimized obstacle distance calculation"""
    if obstacle_positions is None:
        obstacle_positions = np.argwhere(occupancy_grid == 1)

    if len(obstacle_positions) == 0:
        return SEARCH_RADIUS

    distances = cdist(np.array([point]), obstacle_positions)
    return np.min(distances)


def calculate_probabilities(current, neighbors, pheromones, goal, occupancy_grid, distance_cache):
    """Enhanced probability calculation with stronger safety constraints"""
    if not neighbors:
        return []

    probabilities = []
    total = 0

    for neighbor in neighbors:
        x, y = neighbor
        # Calculate direct distance to goal
        goal_distance = np.linalg.norm(np.array(goal) - np.array([x, y]))

        # Enhanced safety consideration
        safety_distance = get_distance_to_nearest_obstacle(
            neighbor, occupancy_grid)

        # Strongly penalize paths too close to obstacles
        if safety_distance < MIN_SAFETY_DISTANCE:
            safety_factor = 0.05  # Nearly impossible to choose
        else:
            safety_factor = safety_distance / MIN_SAFETY_DISTANCE

        # Higher weight for moves that get closer to goal while maintaining safety
        if goal_distance < distance_cache.get_distance(current, goal):
            direction_bonus = 2.0 * safety_factor
        else:
            direction_bonus = 0.5 * safety_factor

        # Calculate final probability
        pheromone = pheromones[x, y] ** ALPHA
        heuristic = (1.0 / (goal_distance + 1)) ** BETA
        probability = pheromone * heuristic * \
            direction_bonus * (safety_factor ** 2)

        probabilities.append(probability)
        total += probability

    return np.array(probabilities) / total if total > 0 else np.ones(len(neighbors)) / len(neighbors)


def move_ant_zigzag(current, neighbors, probabilities, iteration):
    # Zigzag movement: alternate between horizontal and vertical moves
    if iteration % 2 == 0:
        # Horizontal move
        horizontal_neighbors = [n for n in neighbors if n[0] != current[0]]
        if horizontal_neighbors:
            return random.choices(horizontal_neighbors, weights=[probabilities[neighbors.index(n)] for n in horizontal_neighbors])[0]
    else:
        # Vertical move
        vertical_neighbors = [n for n in neighbors if n[1] != current[1]]
        if vertical_neighbors:
            return random.choices(vertical_neighbors, weights=[probabilities[neighbors.index(n)] for n in vertical_neighbors])[0]

    # If no horizontal or vertical neighbors are available, move to any neighbor
    return random.choices(neighbors, weights=probabilities)[0]


def update_pheromones(paths, pheromones):
    pheromones *= PHEROMONE_DECAY
    for path in paths:
        for x, y in path:
            pheromones[x, y] += 1.0 / len(path)


def ant_colony_optimization(start, goal, local_map):
    """Improved ACO implementation for better goal reaching"""
    distance_cache = DistanceCache(local_map.grid_size)
    best_path = None
    best_length = float('inf')

    for iteration in range(MAX_ITERATIONS):
        paths = []
        for ant in range(NUM_ANTS):
            current = start
            path = [current]
            visited = set([current])

            while current != goal:
                # Primeira tentativa: busca com segurança ativada
                neighbors = [n for n in get_neighbors(current, local_map.occupancy_grid, safety=True)
                             if n not in visited]  # Avoid revisiting

                if not neighbors:
                    # Segunda tentativa: busca sem segurança
                    neighbors = get_neighbors(
                        current, local_map.occupancy_grid, safety=False)

                if not neighbors:
                    break  # No valid neighbors, stop this ant

                probabilities = calculate_probabilities(
                    current, neighbors, local_map.pheromones,
                    goal, local_map.occupancy_grid, distance_cache
                )

                # Select next position with more randomness early on
                if iteration < MAX_ITERATIONS // 2:
                    current = random.choices(
                        neighbors, weights=probabilities)[0]
                else:
                    # More greedy selection in later iterations
                    if random.random() < 0.8:
                        current = neighbors[np.argmax(probabilities)]
                    else:
                        current = random.choices(
                            neighbors, weights=probabilities)[0]

                path.append(current)
                visited.add(current)

                # Break if path is too long or we're not getting closer to goal
                if len(path) > 2 * local_map.grid_size:
                    break

            if path[-1] == goal:
                paths.append(path)

        # Update pheromones with additional weighting for successful paths
        pheromones = local_map.pheromones * PHEROMONE_DECAY
        for path in paths:
            path_length = len(path)
            deposit = 1.0 / path_length
            for x, y in path:
                pheromones[x, y] += deposit

            # Extra pheromone for paths that reach the goal
            if path[-1] == goal:
                for x, y in path:
                    pheromones[x, y] += 2.0 * deposit

        local_map.pheromones = pheromones

        # Update best path
        for path in paths:
            if path[-1] == goal and len(path) < best_length:
                best_length = len(path)
                best_path = path
                print(
                    f"New best path found at iteration {iteration + 1} with length {best_length}")

    # Fallback: If no path is found, return a straight line path
    if best_path is None:
        print("Warning: ACO did not find a valid path. Using straight line as fallback.")
        best_path = [start, goal]

    return best_path


def smooth_path(path, occupancy_grid):
    """Simplified and more robust path smoothing"""
    if not path or len(path) < 4:
        return path

    try:
        # Convert to numpy array safely
        path = np.array([(float(p[0]), float(p[1])) for p in path])

        # Fit spline with error handling
        try:
            tck, u = splprep([path[:, 0], path[:, 1]],
                             s=SMOOTHING_FACTOR * len(path), k=2)
            u_new = np.linspace(0, 1, num=len(path))
            smooth = np.array(splev(u_new, tck)).T
        except:
            return path.tolist()  # Return original path if smoothing fails

        # Convert back to integer coordinates safely
        valid_points = []
        for p in smooth:
            point = (int(round(p[0])), int(round(p[1])))
            if (0 <= point[0] < occupancy_grid.shape[0] and
                0 <= point[1] < occupancy_grid.shape[1] and
                    get_distance_to_nearest_obstacle(point, occupancy_grid) >= MIN_SAFETY_DISTANCE):
                valid_points.append(point)

        return valid_points if valid_points else path.tolist()
    except Exception as e:
        print(f"Path smoothing failed: {e}")
        return path if isinstance(path, list) else path.tolist()


def find_safe_point(point, occupancy_grid):
    """Find nearest point that maintains safe distance from obstacles"""
    x, y = point
    search_radius = 3

    for r in range(1, search_radius + 1):
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                new_x, new_y = x + dx, y + dy
                if (0 <= new_x < occupancy_grid.shape[0] and
                    0 <= new_y < occupancy_grid.shape[1] and
                        get_distance_to_nearest_obstacle((new_x, new_y), occupancy_grid) >= MIN_SAFETY_DISTANCE):
                    return (new_x, new_y)
    return point


def visualize_path(local_map, path, goal):
    """More robust path visualization"""
    if not path:
        print("No valid path found.")
        return

    plt.figure(figsize=(10, 10))
    grid = np.copy(local_map.occupancy_grid)
    plt.imshow(grid, cmap='binary', origin='upper')

    # Convert path points to lists for safer plotting
    path_x = [float(p[0]) for p in path]
    path_y = [float(p[1]) for p in path]

    # Simple line plot instead of LineCollection
    plt.plot(path_y, path_x, 'g-', linewidth=2, label='Path')

    # Plot safety circles
    # for x, y in zip(path_x, path_y):
    # safety_circle = plt.Circle((y, x), MIN_SAFETY_DISTANCE,
    # color='yellow', alpha=0.1)
    # plt.gca().add_artist(safety_circle)

    # Plot start and goal
    plt.plot(path_y[0], path_x[0], 'bo', markersize=12, label='Start')
    plt.plot(goal[1], goal[0], 'r*', markersize=12, label='Goal')

    plt.grid(True)
    plt.legend(fontsize=10)
    plt.title('Path Planning Result', fontsize=12)
    plt.xlabel('X coordinate', fontsize=10)
    plt.ylabel('Y coordinate', fontsize=10)
    plt.colorbar(label='Occupancy (0:Free, 1:Obstacle)')
    plt.show()


# Update main section
if __name__ == "__main__":
    start = (GRID_SIZE // 2, GRID_SIZE // 2)  # Center of grid
    goal = (35, 5)  # Random goal position
    local_map = LocalOccupancyGridMap(GRID_RESOLUTION, GRID_SIZE)

    # Use larger buffer for obstacles
    local_map.add_obstacle_buffer(
        OBSTACLE_BUFFER * GRID_RESOLUTION, start, goal)

    # Verify positions are clear
    if local_map.occupancy_grid[start] == BOAT_CELL and local_map.occupancy_grid[goal] == 0:
        best_path = ant_colony_optimization(start, goal, local_map)
        if best_path and len(best_path) > 1:  # Check for valid path
            print(f"Best path found with {len(best_path)} points")
            visualize_path(local_map, best_path, goal)
        else:
            print("No valid path found")
    else:
        print("Error: Could not secure start or goal positions")
