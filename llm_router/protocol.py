"""Full-observation settings used for the paper's main experiments."""

SETTING = {
    "performance": {"k": 200, "tau": 0.05, "cost_k": 50, "cost_tau": 0.10},
    "performance_cost": {"k": 200, "tau": 0.10, "cost_k": 50, "cost_tau": 0.10},
    "routerbench": {"k": 200, "tau": 0.10, "cost_k": 50, "cost_tau": 0.10},
}

ADAPTIVE = {
    "performance": {"kappa": 4.0, "K0": 20.0, "A": 40.0, "tau_M": 0.10},
    "performance_cost": {"kappa": 0.707106781187, "K0": 60.0, "A": 10.0, "tau_M": 2.00},
    "routerbench": {"kappa": 0.707106781187, "K0": 60.0, "A": 10.0, "tau_M": 2.00},
}
