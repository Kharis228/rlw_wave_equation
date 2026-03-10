import polars as pl
from approximation.linear_approximation import compute_approximation
from consts import DEFAULT_SECH4_ARGS

if __name__ == "__main__":
  stats = []
  for J, N in zip([10], [10]):
      part_args = {"N": N, "J": J}
      full_args = DEFAULT_SECH4_ARGS | part_args
      print(full_args)
      
      res = compute_approximation(full_args)
      stats.append(full_args | {k: f"{v:.3g}" for k, v in res.as_dict().items()})
  print(pl.DataFrame(stats))
