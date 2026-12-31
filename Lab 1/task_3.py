import random
import statistics

TARGET_AMOUNT = 1.84
BOUNDS = [(0, 20), (0, 30), (0, 50), (0, 80)]
VALUES = [0.25, 0.10, 0.05, 0.01]

def evaluate(genes, alpha=300.0, coin_weight=1.0, power=2.0):
    change_amount = sum(g * v for g, v in zip(genes, VALUES))
    total_coins = sum(genes)
    change_diff = abs(TARGET_AMOUNT - change_amount)
    fitness = alpha * (change_diff ** power)
    fitness += (coin_weight * total_coins) if total_coins > 1 else 0.0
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

def run_experiment(
    name,
    pop_size=80,
    num_evolutions=100,
    alpha=300.0,
    coin_weight=1.0,
    power=2.0,
    crossover_rate=0.7,
    mutation_rate=0.08,
    tournament_k=3,
    elitism=True,
    runs=10,
    base_seed=100,
):
    gens_list, evals_list, fits_list, amounts_list, coins_list = [], [], [], [], []
    for r in range(runs):
        random.seed(base_seed + r)
        pop = [random_chromosome() for _ in range(pop_size)]
        best_chr, best_fit, last_gen = None, float("inf"), 0

        for gen in range(1, num_evolutions + 1):
            fits = [evaluate(ind, alpha, coin_weight, power) for ind in pop]
            best_i = min(range(len(pop)), key=lambda i: fits[i])
            if fits[best_i] < best_fit - 1e-12:
                best_fit = fits[best_i]
                best_chr = pop[best_i][:]
                last_gen = gen

            next_pop = [best_chr[:]] if elitism else []
            while len(next_pop) < pop_size:
                p1 = tournament_select(pop, fits, k=tournament_k)
                p2 = tournament_select(pop, fits, k=tournament_k)
                if random.random() < crossover_rate:
                    c1, c2 = crossover(p1, p2)
                else:
                    c1, c2 = p1[:], p2[:]
                next_pop.append(mutate(c1, rate=mutation_rate))
                if len(next_pop) < pop_size:
                    next_pop.append(mutate(c2, rate=mutation_rate))
            pop = next_pop

        amount = sum(g * v for g, v in zip(best_chr, VALUES))
        gens_list.append(last_gen)
        evals_list.append(last_gen * pop_size)
        fits_list.append(best_fit)
        amounts_list.append(amount)
        coins_list.append(sum(best_chr))

    return {
        "name": name,
        "avg_gen": statistics.mean(gens_list),
        "avg_evals": statistics.mean(evals_list),
        "avg_fit": statistics.mean(fits_list),
        "avg_err": statistics.mean(abs(TARGET_AMOUNT - a) for a in amounts_list),
        "avg_coins": statistics.mean(coins_list),
    }

configs = [
    ("Baseline (pop=80, gen=100, α=300)", dict()),
    ("Pop=20 (smaller)", dict(pop_size=20)),
    ("Pop=200 (larger)", dict(pop_size=200)),
    ("Generations=250", dict(num_evolutions=250)),
    ("α=50 (lower error penalty)", dict(alpha=50.0)),
    ("α=5000 (high error penalty)", dict(alpha=5000.0)),
    ("Coin weight=5 (stronger count)", dict(coin_weight=5.0)),
    ("Power=1 (linear error)", dict(power=1.0)),
    ("Mutation=0.01 (low)", dict(mutation_rate=0.01)),
    ("Mutation=0.25 (high)", dict(mutation_rate=0.25)),
    ("Tournament k=2 (weaker)", dict(tournament_k=2)),
    ("Tournament k=6 (stronger)", dict(tournament_k=6)),
    ("Elitism=False", dict(elitism=False)),
]

results = [run_experiment(name, **kw) for name, kw in configs]
print(f"{'Experiment':34s} | {'AvgGen':>6s} | {'AvgEvals':>8s} | {'AvgFit':>8s} | {'AvgErr':>6s} | {'AvgCoins':>8s}")
print("-" * 86)
for res in results:
    print(f"{res['name']:34s} | {res['avg_gen']:6.1f} | {res['avg_evals']:8.0f} | {res['avg_fit']:8.2f} | {res['avg_err']:6.3f} | {res['avg_coins']:8.1f}")

