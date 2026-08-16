from dataclasses import dataclass
from analyzer import PathGraph

@dataclass
class VisualizationState:
    current_node: int | None = None
    visited_nodes: set[int] | None = None
    first_path: list[int] | None = None
    first_path_cost: float | None = None
    best_path: list[int] | None = None
    best_path_cost: float | None = None

class Visualizer:
    def __init__(self, graph: PathGraph):
        self.graph = graph
        self.state = VisualizationState(visited_nodes=set())

    def update(self, current_node: int | None, visited_node: int | None, path: list[int] | None, path_cost: float | None = None):
        if self.state.visited_nodes is None:
            self.state.visited_nodes = set()

        self.state.current_node = current_node

        if visited_node is not None:
            self.state.visited_nodes.add(visited_node)

        if path is not None:
            if self.state.first_path is None:
                self.state.first_path = path.copy()
                self.state.first_path_cost = path_cost

            if path_cost is not None and (self.state.best_path is None or self.state.best_path_cost is None or path_cost < self.state.best_path_cost):
                self.state.best_path = path.copy()
                self.state.best_path_cost = path_cost
            elif path_cost is None and self.state.best_path is None:
                self.state.best_path = path.copy()

    def reset(self):
        self.state = VisualizationState(visited_nodes=set())

    def node_position(self, node_id: int) -> tuple[int, int]:
        node = self.graph.nodes.get(node_id)

        if node is None:
            raise ValueError(f"존재하지 않는 그래프 노드입니다: {node_id}")

        return node.x, node.y

    def path_positions(self, path: list[int] | None) -> list[tuple[int, int]]:
        if not path:
            return []

        return [self.node_position(node_id) for node_id in path]

    def visited_positions(self) -> list[tuple[int, int]]:
        if not self.state.visited_nodes:
            return []

        return [self.node_position(node_id) for node_id in self.state.visited_nodes]

    @property
    def current_position(self) -> tuple[int, int] | None:
        if self.state.current_node is None:
            return None

        return self.node_position(self.state.current_node)

    @property
    def first_path_positions(self) -> list[tuple[int, int]]:
        return self.path_positions(self.state.first_path)

    @property
    def best_path_positions(self) -> list[tuple[int, int]]:
        return self.path_positions(self.state.best_path)