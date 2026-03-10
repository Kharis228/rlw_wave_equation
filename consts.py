from typing import Any

INF = 1e18

DEFAULT_SECH4_ARGS: dict[str, Any] = {
    "NAME": "default_sech4_v8",
    "X_L": -40.0,
    "X_R": 40.0,
    "T": 120.0,
    "N": 300,
    "J": 300,
    "K_2": 1.0,
    "K_4": 1.0,
    "K_1": 1.0,
    "NU": 1.0,
    "MODEL": "zero",
    "F": "sech4",
    "SHOW_PROGRESS": True,
    "SAVE_EVERY": 50,
    "SAVE_LAYERS": [1, 10, 30],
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
