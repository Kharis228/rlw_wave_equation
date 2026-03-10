from typing import Any

INF = 1e18

DEFAULT_SECH4_ARGS: dict[str, Any] = {
    "NAME": "default_sech4_v6",
    "X_L": -40.0,
    "X_R": 80.0,
    "T": 40.0,
    "N": 200,
    "J": 100,
    "K_2": 1.0,
    "K_4": 1.0,
    "K_1": 1.0,
    "NU": 1.0,
    "MODEL": "zero",
    "F": "sech4",
    "SHOW_PROGRESS": True,
    "SAVE_EVERY": 50,
    "SAVE_LAYERS": (),
    "WARM_RESTART": True,
}

DEFAULT_CUSTOM_FUNCTION_ARGS: dict[str, Any] = {
    "NAME": "default_custom",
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
    "WARM_RESTART": True,
    "SAVE_EVERY": None,
    "SAVE_LAYERS": (),
}
