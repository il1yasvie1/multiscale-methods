"""Analytic periodic-corrector errors restricted to the fixed inner square."""

from experiments.correctors.experiment_metrics import compare, inner_measure


def compute_metrics(correctors, references, domain, H):
    # Config validation ensures both boundaries of the core lie on mesh lines.
    dx = inner_measure(domain, H)
    return {f"total_{name}": value for name, value in
            compare(correctors, references, dx).items()}
