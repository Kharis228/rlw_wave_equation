from typing import Any

DEFAULT_SECH4_ARGS: dict[str, Any] = {
  "INF": 1e18,
  "X_L": -40.0,
  "X_R": 80.0,
  "T": 40.0,
  "N": 200,
  "J": 600,
  "K_2": 1.0,
  "K_4": 1.0,
  "K_1": 1.0,
  "NU": 1.0,
  "MODEL": "zero",
  "F": "sech4",
  "SHOW_PROGRESS": True,
}

DEFAULT_CUSTOM_FUNCTION_ARGS: dict[str, Any] = {
  "INF": 1e18,
  "X_L": -40.0,
  "X_R": 80.0,
  "T": 40.0,
  "N": 200,
  "J": 600,
  "K_2": 1.0,
  "K_4": 1.0,
  "K_1": 1.0,
  "NU": 1.0,
  "MODEL": "main",
  "F": "custom",
  "SHOW_PROGRESS": True,
}