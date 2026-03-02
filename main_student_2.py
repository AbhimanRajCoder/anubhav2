import heapq
import random
from collections import deque
from typing import List, Tuple


class WeightedGraph:
    def __init__(self, n: int, directed: bool = False):
        self.size = n
        self.directed = directed
        self.adj: List[List[Tuple[int, int]]] = [[] for _ in range(n)]

    def connect(self, u: int, v: int, weight: int):
        self.adj[u].append((v, weight))
        if not self.directed:
            self.adj[v].append((u, weight))

    def edges(self):
        """Edge generator (avoids duplicate undirected edges)"""
        for u in range(self.size):
            for v, w in self.adj[u]:
                if self.directed or u <= v:
                    yield u, v, w


class GraphAlgorithms:

    @staticmethod
    def dijkstra(graph: WeightedGraph, source: int):
        dist = [float("inf")] * graph.size
        dist[source] = 0
        pq = [(0, source)]

        while pq:
            current_dist, node = heapq.heappop(pq)
            if current_dist > dist[node]:
                continue

            for neighbor, weight in graph.adj[node]:
                new_cost = current_dist + weight
                if new_cost < dist[neighbor]:
                    dist[neighbor] = new_cost
                    heapq.heappush(pq, (new_cost, neighbor))

        return dist

    @staticmethod
    def bfs(graph: WeightedGraph, start: int):
        visited = [False] * graph.size
        order = []
        q = deque([start])
        visited[start] = True

        while q:
            node = q.popleft()
            order.append(node)

            for neighbor, _ in graph.adj[node]:
                if not visited[neighbor]:
                    visited[neighbor] = True
                    q.append(neighbor)

        return order

    @staticmethod
    def dfs_iterative(graph: WeightedGraph, start: int):
        visited = [False] * graph.size
        stack = [start]
        order = []

        while stack:
            node = stack.pop()
            if not visited[node]:
                visited[node] = True
                order.append(node)
                for neighbor, _ in reversed(graph.adj[node]):
                    if not visited[neighbor]:
                        stack.append(neighbor)

        return order


def generate_random_graph(vertices: int, edges: int):
    g = WeightedGraph(vertices)
    created = set()

    while len(created) < edges:
        u = random.randrange(vertices)
        v = random.randrange(vertices)
        if u != v and (u, v) not in created and (v, u) not in created:
            weight = random.randint(1, 100)
            g.connect(u, v, weight)
            created.add((u, v))

    return g


def main():
    g = generate_random_graph(10, 20)

    print("Dijkstra:", GraphAlgorithms.dijkstra(g, 0))
    print("BFS:", GraphAlgorithms.bfs(g, 0))
    print("DFS:", GraphAlgorithms.dfs_iterative(g, 0))


if __name__ == "__main__":
    main()