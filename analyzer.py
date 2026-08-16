from dataclasses import dataclass, field
import cv2
import numpy as np


@dataclass
class GraphNode:
    id: int
    x: int
    y: int
    neighbors: dict[int, float] = field(default_factory=dict)


@dataclass
class PathGraph:
    nodes: dict[int, GraphNode]
    walkable: np.ndarray
    skeleton: np.ndarray
    scale: float = 1.0


def _create_thinning_tables() -> tuple[np.ndarray, np.ndarray]:
    step1 = np.zeros(256, dtype=bool)
    step2 = np.zeros(256, dtype=bool)

    for pattern in range(256):
        p2 = (pattern >> 0) & 1
        p3 = (pattern >> 1) & 1
        p4 = (pattern >> 2) & 1
        p5 = (pattern >> 3) & 1
        p6 = (pattern >> 4) & 1
        p7 = (pattern >> 5) & 1
        p8 = (pattern >> 6) & 1
        p9 = (pattern >> 7) & 1

        neighbors = (p2, p3, p4, p5, p6, p7, p8, p9)
        neighbors_sum = sum(neighbors)
        transitions = sum(neighbors[i] == 0 and neighbors[(i + 1) % 8] == 1 for i in range(8))

        if 2 <= neighbors_sum <= 6 and transitions == 1:
            step1[pattern] = (p2 * p4 * p6 == 0) and (p4 * p6 * p8 == 0)
            step2[pattern] = (p2 * p4 * p8 == 0) and (p2 * p6 * p8 == 0)

    return step1, step2


_THINNING_STEP1, _THINNING_STEP2 = _create_thinning_tables()


class MapAnalyzer:
    def __init__(self, threshold: int = 128):
        self.threshold = threshold

    def analyze(self, image_path: str, boundary_mask: np.ndarray | None = None) -> PathGraph:
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

        if image is None:
            raise ValueError(f"이미지를 불러올 수 없습니다: {image_path}")

        walkable = self._create_walkable_map(image)

        if boundary_mask is not None:
            walkable = self._apply_boundary(walkable, boundary_mask)

        skeleton = self._create_skeleton(walkable)
        nodes = self._build_graph(skeleton)

        return PathGraph(nodes=nodes, walkable=walkable, skeleton=skeleton)

    def _create_walkable_map(self, image: np.ndarray) -> np.ndarray:
        _, binary = cv2.threshold(image, self.threshold, 255, cv2.THRESH_BINARY)
        return binary == 255

    def _apply_boundary(self, walkable: np.ndarray, boundary_mask: np.ndarray) -> np.ndarray:
        if boundary_mask.shape != walkable.shape:
            raise ValueError("경계 마스크와 이미지 크기가 다릅니다.")

        result = walkable.copy()
        result[boundary_mask] = False
        return result

    def _create_skeleton(self, walkable: np.ndarray) -> np.ndarray:
        image = walkable.astype(np.uint8)
        return self._zhang_suen_thinning(image)

    def _zhang_suen_thinning(self, image: np.ndarray) -> np.ndarray:
        binary = (image > 0).astype(np.uint8)
        height, width = binary.shape
        changed = True
        iteration = 0

        while changed:
            changed = False
            iteration += 1

            for thinning_step in (_THINNING_STEP1, _THINNING_STEP2):
                padded = np.pad(binary, 1, mode="constant")

                center = padded[1:height + 1, 1:width + 1]
                p2 = padded[0:height, 1:width + 1]
                p3 = padded[0:height, 2:width + 2]
                p4 = padded[1:height + 1, 2:width + 2]
                p5 = padded[2:height + 2, 2:width + 2]
                p6 = padded[2:height + 2, 1:width + 1]
                p7 = padded[2:height + 2, 0:width]
                p8 = padded[1:height + 1, 0:width]
                p9 = padded[0:height, 0:width]

                pattern = p2 | (p3 << 1) | (p4 << 2) | (p5 << 3) | (p6 << 4) | (p7 << 5) | (p8 << 6) | (p9 << 7)
                condition = (center == 1) & thinning_step[pattern]

                ys, xs = np.nonzero(condition)

                if len(xs) > 0:
                    binary[ys, xs] = 0
                    changed = True

            if iteration > 200:
                break

        return binary.astype(bool)

    def _build_graph(self, skeleton: np.ndarray) -> dict[int, GraphNode]:
        ys, xs = np.nonzero(skeleton)

        nodes: dict[int, GraphNode] = {}
        position_to_id: dict[tuple[int, int], int] = {}

        for node_id, (x, y) in enumerate(zip(xs, ys)):
            x = int(x)
            y = int(y)
            nodes[node_id] = GraphNode(id=node_id, x=x, y=y)
            position_to_id[(x, y)] = node_id

        directions = ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1))
        straight_weight = 1.0
        diagonal_weight = np.sqrt(2.0)

        for node in nodes.values():
            for dx, dy in directions:
                neighbor_id = position_to_id.get((node.x + dx, node.y + dy))

                if neighbor_id is None:
                    continue

                if neighbor_id == node.id:
                    continue

                node.neighbors[neighbor_id] = diagonal_weight if dx and dy else straight_weight

        return nodes

    def attach_point(self, graph: PathGraph, x: float, y: float) -> int:
        cx = int(round(x))
        cy = int(round(y))
        search_radius = 50

        min_x = max(0, cx - search_radius)
        max_x = min(graph.skeleton.shape[1] - 1, cx + search_radius)
        min_y = max(0, cy - search_radius)
        max_y = min(graph.skeleton.shape[0] - 1, cy + search_radius)

        nearest = None
        nearest_connected = None

        for node_id, node in graph.nodes.items():
            if not (min_x <= node.x <= max_x and min_y <= node.y <= max_y):
                continue

            distance_squared = (node.x - x) ** 2 + (node.y - y) ** 2

            if nearest is None or distance_squared < nearest[0]:
                nearest = (distance_squared, node_id)

            if node.neighbors and (nearest_connected is None or distance_squared < nearest_connected[0]):
                nearest_connected = (distance_squared, node_id)

        if nearest is None:
            raise ValueError("클릭한 위치 근처에 통로가 없습니다.")

        return (nearest_connected or nearest)[1]

    def is_reachable(self, graph: PathGraph, start_id: int, goal_id: int) -> bool:
        if start_id not in graph.nodes:
            return False

        if goal_id not in graph.nodes:
            return False

        if start_id == goal_id:
            return True

        visited = {start_id}
        queue = [start_id]
        index = 0

        while index < len(queue):
            current_id = queue[index]
            index += 1

            current = graph.nodes.get(current_id)

            if current is None:
                continue

            for neighbor_id in current.neighbors:
                if neighbor_id in visited:
                    continue

                if neighbor_id not in graph.nodes:
                    continue

                visited.add(neighbor_id)

                if neighbor_id == goal_id:
                    return True

                queue.append(neighbor_id)

        return False