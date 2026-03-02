import random
from typing import Callable, List


class PSOConfig:
    def __init__(self, dim, bounds, inertia=0.7, cognitive=1.4, social=1.4):
        self.dim = dim
        self.bounds = bounds
        self.w = inertia
        self.c1 = cognitive
        self.c2 = social


class SwarmParticle:
    def __init__(self, config: PSOConfig, objective: Callable):
        self.config = config
        self.objective = objective

        low, high = config.bounds
        self.position = [random.uniform(low, high) for _ in range(config.dim)]
        self.velocity = [random.uniform(-(high-low), (high-low)) for _ in range(config.dim)]

        self.personal_best = list(self.position)
        self.best_value = self.objective(self.position)

    def step(self, global_best):
        for i in range(self.config.dim):
            r1, r2 = random.random(), random.random()

            inertia = self.config.w * self.velocity[i]
            cognitive = self.config.c1 * r1 * (self.personal_best[i] - self.position[i])
            social = self.config.c2 * r2 * (global_best[i] - self.position[i])

            self.velocity[i] = inertia + cognitive + social
            self.position[i] += self.velocity[i]

            low, high = self.config.bounds
            self.position[i] = max(low, min(high, self.position[i]))

        fitness = self.objective(self.position)
        if fitness < self.best_value:
            self.best_value = fitness
            self.personal_best = list(self.position)


class ParticleSwarmOptimizer:
    def __init__(self, num_particles: int, config: PSOConfig, objective: Callable):
        self.config = config
        self.objective = objective
        self.swarm = [SwarmParticle(config, objective) for _ in range(num_particles)]
        self.global_best = min(self.swarm, key=lambda p: p.best_value).personal_best

    def run(self, epochs: int):
        for _ in range(epochs):
            for particle in self.swarm:
                particle.step(self.global_best)

            best_particle = min(self.swarm, key=lambda p: p.best_value)
            self.global_best = list(best_particle.personal_best)

        return self.global_best


# Objective Function (Decoupled)
def sphere(vector: List[float]) -> float:
    return sum(x**2 for x in vector)


def main():
    config = PSOConfig(dim=5, bounds=(-10, 10))
    optimizer = ParticleSwarmOptimizer(num_particles=30, config=config, objective=sphere)
    best_solution = optimizer.run(epochs=100)

    print("Best solution:", best_solution)


if __name__ == "__main__":
    main()