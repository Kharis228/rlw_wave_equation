from typing import Any

INF = 1e18

DEFAULT_SECH4_ARGS: dict[str, Any] = {
    "NAME": "default_sech4_v17",
    "X_L": -20.0,
    "X_R": 25.0,
    "T": 40,
    "N": 4000,
    "J": 900,
    "K_2": 1.0,
    "K_4": 1.0,
    "K_1": 1.0,
    "NU": 1.0,
    "MODEL": "zero",
    "F": "sech4",
    "SHOW_PROGRESS": True,
    "SAVE_EVERY": None,
    "SAVE_LAYERS": [0, 600, 1200, 1600, 1850, 3000, 3500],
    "WARM_RESTART": False,
}

DEFAULT_CUSTOM_FUNCTION_ARGS: dict[str, Any] = {
    "NAME": "default_custom",
    "X_L": -1.0,
    "X_R": 1.0,
    "T": 1.0,
    "N": 10,
    "J": 50,
    "K_2": 1.0,
    "K_4": 1.0,
    "K_1": 1.0,
    "NU": 1.0,
    "MODEL": "main",
    "F": "custom",
    "SHOW_PROGRESS": True,
    "WARM_RESTART": False,
    "SAVE_EVERY": 50,
    "SAVE_LAYERS": (),
}
