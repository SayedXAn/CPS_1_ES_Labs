import random
import statistics

TARGET_AMOUNT = 1.84
POP_SIZE = 80
NUM_EVOLUTIONS = 100
BOUNDS = [(0, 20), (0, 30), (0, 50), (0, 80)]  # Quarters, Dimes, Nickels, Pennies
VALUES = [0.25, 0.10, 0.05, 0.01]

def evaluate(genes):
    change_amount = sum(g * v for g, v in zip(genes, VALUES))
    total_coins = sum(genes)
    change_diff = abs(TARGET_AMOUNT - change_amount)
    fitness = 300.0 * (change_diff ** 2)
    fitness += total_coins if total_coins > 1 else 0
    return fitness

def random_chromosome():
    return [random.randint(lo, hi) for lo, hi in BOUNDS]

def crossover(p1, p2):
    pt = random.randint(1, len(p1) - 1)
    return p1[:pt] + p2[pt:], p2[:pt] + p1[pt:]

def mutate(genes, rate=0.08):
    return [
        random.randint(lo, hi) if random.random() < rate else g
        for g, (lo, hi) in zip(genes, BOUNDS)
    ]

def tournament_select(pop, fitnesses, k=3):
    idxs = random.sample(range(len(pop)), k)
    return pop[min(idxs, key=lambda i: fitnesses[i])]

def run_ga(seed=None):
    if seed is not None:
        random.seed(seed)
    population = [random_chromosome() for _ in range(POP_SIZE)]
    best_chr, best_fit, last_improve_gen = None, float("inf"), 0

    for gen in range(1, NUM_EVOLUTIONS + 1):
        fitnesses = [evaluate(ind) for ind in population]
        idx = min(range(len(population)), key=lambda i: fitnesses[i])
        if fitnesses[idx] < best_fit - 1e-12:
            best_fit = fitnesses[idx]
            best_chr = population[idx][:]
            last_improve_gen = gen

        next_pop = [best_chr[:]]  # Elitism: preserve fittest individual
        while len(next_pop) < POP_SIZE:
            p1 = tournament_select(population, fitnesses, k=3)
            p2 = tournament_select(population, fitnesses, k=3)
            c1, c2 = crossover(p1, p2) if random.random() < 0.7 else (p1[:], p2[:])
            next_pop.append(mutate(c1))
            if len(next_pop) < POP_SIZE:
                next_pop.append(mutate(c2))
        population = next_pop

    amount = sum(g * v for g, v in zip(best_chr, VALUES))
    return last_improve_gen, last_improve_gen * POP_SIZE, best_fit, best_chr, amount

if __name__ == "__main__":
    results = []
    for run in range(1, 11):
        gen, evals, fit, coins, amount = run_ga(seed=42 + run)
        results.append((gen, evals, fit))
        print(
            f"Run {run:2d} | Last gen: {gen:2d} | Evals: {evals:4d} | "
            f"Fitness: {fit:6.2f} | Coins: {coins} | Amount: ${amount:.2f}"
        )

    gens = [r[0] for r in results]
    evals = [r[1] for r in results]
    print(f"\nAvg last gen: {statistics.mean(gens):.1f}, Avg evals: {statistics.mean(evals):.0f}")
