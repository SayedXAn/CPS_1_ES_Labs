import random
import statistics

N_ITEMS = 10
MAX_PER_TYPE = 5
MAX_VOLUME = 30
VOLUMES = [i for i in range(1, N_ITEMS + 1)]
VALUES = [i * i for i in range(1, N_ITEMS + 1)]

def evaluate_bounded_knapsack(genes, alpha=50.0):
    total_vol = sum(g * v for g, v in zip(genes, VOLUMES))
    total_val = sum(g * val for g, val in zip(genes, VALUES))
    overflow = max(0, total_vol - MAX_VOLUME)
    penalty = alpha * (overflow ** 2)
    return total_val - penalty  # Higher is better (maximize)

def random_chromosome():
    return [random.randint(0, MAX_PER_TYPE) for _ in range(N_ITEMS)]

def crossover(p1, p2):
    pt = random.randint(1, N_ITEMS - 1)
    return p1[:pt] + p2[pt:], p2[:pt] + p1[pt:]

def mutate(genes, rate=0.10):
    return [
        random.randint(0, MAX_PER_TYPE) if random.random() < rate else g
        for g in genes
    ]

def tournament_select(pop, scores, k=3):
    idxs = random.sample(range(len(pop)), k)
    return pop[max(idxs, key=lambda i: scores[i])]

def run_bounded_knapsack_ga(
    pop_size=120,
    num_evolutions=150,
    alpha=50.0,
    crossover_rate=0.75,
    mutation_rate=0.10,
    tournament_k=3,
    elitism=True,
    seed=None,
):
    if seed is not None:
        random.seed(seed)
    pop = [random_chromosome() for _ in range(pop_size)]
    best_chr, best_score, last_gen = None, float("-inf"), 0

    for gen in range(1, num_evolutions + 1):
        scores = [evaluate_bounded_knapsack(ind, alpha=alpha) for ind in pop]
        best_i = max(range(len(pop)), key=lambda i: scores[i])
        if scores[best_i] > best_score + 1e-12:
            best_score = scores[best_i]
            best_chr = pop[best_i][:]
            last_gen = gen

        next_pop = [best_chr[:]] if elitism else []
        while len(next_pop) < pop_size:
            p1 = tournament_select(pop, scores, k=tournament_k)
            p2 = tournament_select(pop, scores, k=tournament_k)
            if random.random() < crossover_rate:
                c1, c2 = crossover(p1, p2)
            else:
                c1, c2 = p1[:], p2[:]
            next_pop.append(mutate(c1, rate=mutation_rate))
            if len(next_pop) < pop_size:
                next_pop.append(mutate(c2, rate=mutation_rate))
        pop = next_pop

    vol = sum(g * v for g, v in zip(best_chr, VOLUMES))
    val = sum(g * c for g, c in zip(best_chr, VALUES))
    return last_gen, vol, val, best_score, best_chr

if __name__ == "__main__":
    results = []
    for run in range(1, 11):
        gen, vol, val, score, genes = run_bounded_knapsack_ga(seed=300 + run)
        results.append((gen, vol, val, score))
        print(
            f"Run {run:2d} | Last gen: {gen:3d} | Vol: {vol:2d}/{MAX_VOLUME} | "
            f"Val: {val:3d} | Score: {score:6.1f} | Counts: {genes}"
        )

    print(
        f"\nAvg last gen: {statistics.mean(r[0] for r in results):.1f} | "
        f"Avg val: {statistics.mean(r[2] for r in results):.1f}"
    )
