from __future__ import annotations
from dataclasses import dataclass
import heapq
import math
import time
from typing import Generator

@dataclass
class SearchEvent:
    node_id: int | None = None
    visited_node: int | None = None
    path: list[int] | None = None
    path_cost: float | None = None


class PathFinder:
    def __init__(self):
        self.algorithm = "A*"
        self._paused = False
        self._stopped = False
        self._extra_time = 0.0
        self._extra_started_at = None
        self._paused_at = None
        self._paused_duration = 0.0
        self._best_cost = math.inf

    def set_algorithm(self, algorithm: str):
        self.algorithm = algorithm

    def pause(self):
        if not self._paused:
            self._paused = True
            self._paused_at = time.monotonic()

    def resume(self):
        if self._paused:
            if self._paused_at is not None:
                self._paused_duration += time.monotonic() - self._paused_at
            self._paused_at = None
            self._paused = False

    def stop(self):
        self._stopped = True

    def search(self, graph, start_id: int, goal_id: int, extra_time: float = 0.0) -> Generator[SearchEvent, None, None]:
        self._paused = False
        self._stopped = False
        self._extra_time = max(0.0, float(extra_time))
        self._extra_started_at = None
        self._paused_at = None
        self._paused_duration = 0.0
        self._best_cost = math.inf

        if start_id not in graph.nodes or goal_id not in graph.nodes:
            return

        if start_id == goal_id:
            yield SearchEvent(node_id=start_id, visited_node=start_id, path=[start_id], path_cost=0.0)
            return

        algorithm = self.algorithm.lower()

        if algorithm == "bfs":
            yield from self._bfs(graph, start_id, goal_id)
        elif algorithm == "dfs":
            yield from self._dfs(graph, start_id, goal_id)
        elif algorithm == "dijkstra":
            yield from self._dijkstra(graph, start_id, goal_id)
        else:
            yield from self._bidirectional_a_star(graph, start_id, goal_id)

    def _begin_extra_time(self, cost: float):
        if self._extra_started_at is None:
            self._extra_started_at = time.monotonic()
            self._best_cost = cost
            return True

        if cost < self._best_cost:
            self._best_cost = cost
            return True

        return False

    def _extra_time_expired(self) -> bool:
        if self._extra_started_at is None or self._extra_time <= 0:
            return False

        elapsed = time.monotonic() - self._extra_started_at - self._paused_duration

        if self._paused and self._paused_at is not None:
            elapsed -= time.monotonic() - self._paused_at

        return elapsed >= self._extra_time

    def _wait_if_paused(self):
        while self._paused:
            if self._stopped:
                return False
            yield SearchEvent()
        return True

    def _handle_path(self, path: list[int], cost: float):
        improved = self._begin_extra_time(cost)
        if improved:
            return SearchEvent(node_id=path[-1], visited_node=path[-1], path=path, path_cost=cost)
        return None

    def _record_path(self, node_id: int, path: list[int], cost: float):
        improved = self._begin_extra_time(cost)
        if not improved:
            return None
        return SearchEvent(node_id=node_id, visited_node=node_id, path=path, path_cost=cost)

    def _bfs(self, graph, start_id, goal_id):
        queue = [(start_id, [start_id], 0.0, {start_id})]
        index = 0
        first_path_found = False

        while index < len(queue):
            if self._stopped:
                return

            yield from self._wait_if_paused()

            if self._stopped:
                return

            current, path, cost, path_nodes = queue[index]
            index += 1
            yield SearchEvent(node_id=current, visited_node=current)

            if current == goal_id:
                event = self._handle_path(path, cost)
                if event is not None:
                    first_path_found = True
                    yield event

                if self._extra_time_expired():
                    return
                continue

            for neighbor_id, weight in graph.nodes[current].neighbors.items():
                if neighbor_id not in graph.nodes or neighbor_id in path_nodes:
                    continue

                next_path_nodes = path_nodes | {neighbor_id}
                queue.append((neighbor_id, path + [neighbor_id], cost + float(weight), next_path_nodes))

            if first_path_found and self._extra_time_expired():
                return

    def _dfs(self, graph, start_id, goal_id):
        stack = [(start_id, [start_id], 0.0, {start_id})]
        first_path_found = False

        while stack:
            if self._stopped:
                return

            yield from self._wait_if_paused()

            if self._stopped:
                return

            current, path, cost, path_nodes = stack.pop()
            yield SearchEvent(node_id=current, visited_node=current)

            if current == goal_id:
                event = self._handle_path(path, cost)
                if event is not None:
                    first_path_found = True
                    yield event

                if self._extra_time_expired():
                    return
                continue

            neighbors = list(graph.nodes[current].neighbors.items())

            for neighbor_id, weight in reversed(neighbors):
                if neighbor_id not in graph.nodes or neighbor_id in path_nodes:
                    continue

                stack.append((neighbor_id, path + [neighbor_id], cost + float(weight), path_nodes | {neighbor_id}))

            if first_path_found and self._extra_time_expired():
                return

    def _dijkstra(self, graph, start_id, goal_id):
        distances = {start_id: 0.0}
        parent = {start_id: None}
        heap = [(0.0, start_id)]
        finalized = set()

        while heap:
            if self._stopped:
                return

            yield from self._wait_if_paused()

            if self._stopped:
                return

            distance, current = heapq.heappop(heap)

            if current in finalized:
                continue

            finalized.add(current)
            yield SearchEvent(node_id=current, visited_node=current)

            if current == goal_id:
                path = self._reconstruct_path(parent, goal_id)
                event = self._handle_path(path, distance)

                if event is not None:
                    yield event

                if self._extra_started_at is not None:
                    return

            node = graph.nodes[current]

            for neighbor_id, weight in node.neighbors.items():
                if neighbor_id not in graph.nodes or neighbor_id in finalized:
                    continue

                new_distance = distance + float(weight)
                old_distance = distances.get(neighbor_id, math.inf)

                if new_distance >= old_distance:
                    continue

                distances[neighbor_id] = new_distance
                parent[neighbor_id] = current
                heapq.heappush(heap, (new_distance, neighbor_id))

            if self._extra_started_at is not None and self._extra_time_expired():
                return

    def _bidirectional_a_star(self, graph, start_id, goal_id):
        g_forward = {start_id: 0.0}
        g_backward = {goal_id: 0.0}
        parent_forward = {start_id: None}
        parent_backward = {goal_id: None}
        open_forward = [(self._heuristic(graph, start_id, goal_id), 0.0, start_id)]
        open_backward = [(self._heuristic(graph, goal_id, start_id), 0.0, goal_id)]
        closed_forward = set()
        closed_backward = set()
        best_cost = math.inf
        best_meeting_node = None

        while open_forward and open_backward:
            if self._stopped:
                return

            yield from self._wait_if_paused()

            if self._stopped:
                return

            self._clean_heap(open_forward, g_forward)
            self._clean_heap(open_backward, g_backward)

            if not open_forward or not open_backward:
                break

            min_f_forward = open_forward[0][0]
            min_f_backward = open_backward[0][0]

            if best_cost < math.inf and max(min_f_forward, min_f_backward) >= best_cost:
                break

            if min_f_forward < min_f_backward or (math.isclose(min_f_forward, min_f_backward) and len(open_forward) <= len(open_backward)):
                direction = "forward"
            else:
                direction = "backward"

            if direction == "forward":
                _, current_g, current = heapq.heappop(open_forward)

                if current_g > g_forward.get(current, math.inf) + 1e-12 or current in closed_forward:
                    continue

                closed_forward.add(current)
                yield SearchEvent(node_id=current, visited_node=current)

                if current in g_backward:
                    candidate_cost = g_forward[current] + g_backward[current]

                    if candidate_cost < best_cost:
                        best_cost = candidate_cost
                        best_meeting_node = current
                        path = self._build_bidirectional_path(parent_forward, parent_backward, current)
                        event = self._record_path(current, path, candidate_cost)

                        if event is not None:
                            yield event

                for neighbor_id, weight in graph.nodes[current].neighbors.items():
                    if neighbor_id not in graph.nodes:
                        continue

                    weight = float(weight)
                    tentative_g = g_forward[current] + weight
                    old_g = g_forward.get(neighbor_id, math.inf)

                    if tentative_g >= old_g:
                        continue

                    g_forward[neighbor_id] = tentative_g
                    parent_forward[neighbor_id] = current
                    heapq.heappush(open_forward, (tentative_g + self._heuristic(graph, neighbor_id, goal_id), tentative_g, neighbor_id))

                    if neighbor_id in g_backward:
                        candidate_cost = tentative_g + g_backward[neighbor_id]

                        if candidate_cost < best_cost:
                            best_cost = candidate_cost
                            best_meeting_node = neighbor_id
                            path = self._build_bidirectional_path(parent_forward, parent_backward, neighbor_id)
                            event = self._record_path(neighbor_id, path, candidate_cost)

                            if event is not None:
                                yield event

            else:
                _, current_g, current = heapq.heappop(open_backward)

                if current_g > g_backward.get(current, math.inf) + 1e-12 or current in closed_backward:
                    continue

                closed_backward.add(current)
                yield SearchEvent(node_id=current, visited_node=current)

                if current in g_forward:
                    candidate_cost = g_forward[current] + g_backward[current]

                    if candidate_cost < best_cost:
                        best_cost = candidate_cost
                        best_meeting_node = current
                        path = self._build_bidirectional_path(parent_forward, parent_backward, current)
                        event = self._record_path(current, path, candidate_cost)

                        if event is not None:
                            yield event

                for neighbor_id, weight in graph.nodes[current].neighbors.items():
                    if neighbor_id not in graph.nodes:
                        continue

                    weight = float(weight)
                    tentative_g = g_backward[current] + weight
                    old_g = g_backward.get(neighbor_id, math.inf)

                    if tentative_g >= old_g:
                        continue

                    g_backward[neighbor_id] = tentative_g
                    parent_backward[neighbor_id] = current
                    heapq.heappush(open_backward, (tentative_g + self._heuristic(graph, neighbor_id, start_id), tentative_g, neighbor_id))

                    if neighbor_id in g_forward:
                        candidate_cost = g_forward[neighbor_id] + tentative_g

                        if candidate_cost < best_cost:
                            best_cost = candidate_cost
                            best_meeting_node = neighbor_id
                            path = self._build_bidirectional_path(parent_forward, parent_backward, neighbor_id)
                            event = self._record_path(neighbor_id, path, candidate_cost)

                            if event is not None:
                                yield event

            if self._extra_started_at is not None and self._extra_time_expired():
                break

        if best_cost < math.inf and best_meeting_node is not None:
            path = self._build_bidirectional_path(parent_forward, parent_backward, best_meeting_node)
            yield SearchEvent(node_id=best_meeting_node, visited_node=best_meeting_node, path=path, path_cost=best_cost)

    def _heuristic(self, graph, node_id: int, target_id: int) -> float:
        node = graph.nodes.get(node_id)
        target = graph.nodes.get(target_id)

        if node is None or target is None:
            return 0.0

        return math.hypot(node.x - target.x, node.y - target.y)

    def _clean_heap(self, heap, distances):
        while heap:
            _, g, node_id = heap[0]
            current_g = distances.get(node_id, math.inf)

            if g <= current_g + 1e-12:
                break

            heapq.heappop(heap)

    def _reconstruct_path(self, parent, goal_id) -> list[int]:
        path = []
        current = goal_id

        while current is not None:
            path.append(current)
            current = parent.get(current)

        path.reverse()
        return path

    def _build_bidirectional_path(self, parent_forward, parent_backward, meeting_node) -> list[int]:
        forward = []
        current = meeting_node

        while current is not None:
            forward.append(current)
            current = parent_forward.get(current)

        forward.reverse()

        backward = []
        current = parent_backward.get(meeting_node)

        while current is not None:
            backward.append(current)
            current = parent_backward.get(current)

        return forward + backward