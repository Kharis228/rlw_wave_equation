import polars as pl
from numeric_approximation import compute_approximation_errors

if __name__ == "__main__":
  stats = []
  # for tau, h in zip([0.1], [0.1]):
  # for N, J in zip([10], [10]):
  for J, N in zip([600], [200]):
      # args = {"N": N, "J": J, "F": "linear", "MODEL": "main"}
      args = {"N": N, "J": J, "F": "sech4", "MODEL": "zero"}
      
      res = compute_approximation_errors(args)
      stats.append(args | {k: f"{v:.3g}" for k, v in res.items()})
  print(pl.DataFrame(stats))