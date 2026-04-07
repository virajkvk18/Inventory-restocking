"""
validate_env.py — Pure-Python logic validation (no FastAPI/Pydantic required).

Run:  python3 validate_env.py
Confirms demand simulator, cost maths, grader formulae, and reward function
all produce correct results before the full server is started.
"""

import math
import random
import sys
import traceback

# ── tiny stand-in for numpy if absent ─────────────────────────────────────────
try:
    import numpy as np
except ImportError:
    class _NP:
        class random:
            class RandomState:
                def __init__(self, seed=0):
                    self._r = random.Random(seed)
                def normal(self, mu, sigma): return mu + self._r.gauss(0, sigma)
                def random(self): return self._r.random()
        @staticmethod
        def zeros(n): return [0.0] * n
        @staticmethod
        def maximum(a, lo): return [max(x, lo) for x in a]
        @staticmethod
        def sin(x): return math.sin(x)
        @staticmethod
        def sqrt(x): return math.sqrt(x)
        @staticmethod
        def exp(x): return math.exp(x)
    np = _NP()

# ─────────────────────────────────────────────────────────────────────────────
PASS = "✅ PASS"
FAIL = "❌ FAIL"
results = []

def test(name, fn):
    try:
        fn()
        results.append((name, True, ""))
        print(f"  {PASS}  {name}")
    except Exception as e:
        results.append((name, False, str(e)))
        print(f"  {FAIL}  {name}")
        traceback.print_exc()

# ─────────────────────────────────────────────────────────────────────────────
# 1. Demand simulator
# ─────────────────────────────────────────────────────────────────────────────

PRODUCT_CATALOGUE = {
    "PROD-001": {
        "base_demand": 45.0,
        "weekly_pattern": [1.0, 1.1, 1.1, 1.0, 1.2, 0.5, 0.1],
        "trend_per_day": 0.002,
        "noise_std": 6.0,
        "spike_probability": 0.03,
        "spike_multiplier": 2.5,
        "unit_cost": 12.0,
        "selling_price": 19.0,
        "holding_cost_per_unit_per_day": 0.04,
        "stockout_penalty_per_unit_per_day": 1.8,
        "fixed_ordering_cost": 40.0,
        "lead_time_days": 2,
        "reorder_point": 180,
        "max_capacity": 900,
        "initial_stock_range": (300, 500),
        "name": "Office Supplies Bundle",
        "category": "stationery",
    },
    "PROD-002": {
        "base_demand": 20.0,
        "weekly_pattern": [0.9, 0.9, 1.0, 1.0, 1.2, 1.5, 1.3],
        "trend_per_day": 0.0,
        "noise_std": 4.0,
        "spike_probability": 0.02,
        "spike_multiplier": 3.0,
        "unit_cost": 35.0,
        "selling_price": 60.0,
        "holding_cost_per_unit_per_day": 0.10,
        "stockout_penalty_per_unit_per_day": 4.0,
        "fixed_ordering_cost": 80.0,
        "lead_time_days": 5,
        "reorder_point": 60,
        "max_capacity": 400,
        "initial_stock_range": (80, 180),
        "name": "Winter Apparel Set",
        "category": "clothing",
    },
    "PROD-003": {
        "base_demand": 80.0,
        "weekly_pattern": [1.0, 1.0, 1.1, 1.0, 1.3, 1.5, 0.7],
        "trend_per_day": 0.001,
        "noise_std": 12.0,
        "spike_probability": 0.04,
        "spike_multiplier": 1.8,
        "unit_cost": 5.0,
        "selling_price": 9.0,
        "holding_cost_per_unit_per_day": 0.25,
        "stockout_penalty_per_unit_per_day": 1.5,
        "fixed_ordering_cost": 25.0,
        "lead_time_days": 1,
        "reorder_point": 120,
        "max_capacity": 600,
        "initial_stock_range": (150, 300),
        "name": "Fresh Produce Box",
        "category": "perishable",
    },
    "PROD-004": {
        "base_demand": 8.0,
        "weekly_pattern": [0.8, 0.9, 1.0, 1.0, 1.1, 1.3, 1.2],
        "trend_per_day": 0.003,
        "noise_std": 2.0,
        "spike_probability": 0.05,
        "spike_multiplier": 4.0,
        "unit_cost": 75.0,
        "selling_price": 130.0,
        "holding_cost_per_unit_per_day": 0.20,
        "stockout_penalty_per_unit_per_day": 10.0,
        "fixed_ordering_cost": 120.0,
        "lead_time_days": 7,
        "reorder_point": 25,
        "max_capacity": 150,
        "initial_stock_range": (30, 70),
        "name": "Wireless Headphones",
        "category": "electronics",
    },
    "PROD-005": {
        "base_demand": 30.0,
        "weekly_pattern": [0.9, 1.0, 1.0, 1.0, 1.1, 1.2, 1.1],
        "trend_per_day": 0.0015,
        "noise_std": 5.0,
        "spike_probability": 0.02,
        "spike_multiplier": 2.0,
        "unit_cost": 22.0,
        "selling_price": 38.0,
        "holding_cost_per_unit_per_day": 0.06,
        "stockout_penalty_per_unit_per_day": 3.0,
        "fixed_ordering_cost": 55.0,
        "lead_time_days": 3,
        "reorder_point": 80,
        "max_capacity": 500,
        "initial_stock_range": (120, 250),
        "name": "Premium Coffee Beans",
        "category": "grocery",
    },
}
SKUS = list(PRODUCT_CATALOGUE.keys())


class DemandSimulator:
    def __init__(self, seed=42, scenario="normal"):
        self.rng = np.random.RandomState(seed)
        self.scenario = scenario
        self._cache = {}
        self._precompute(400)

    def demand(self, sku, day):
        return float(self._cache[sku][day % len(self._cache[sku])])

    def history(self, sku, end_day, window=30):
        arr = self._cache[sku]
        start = max(0, end_day - window)
        return [float(arr[d % len(arr)]) for d in range(start, end_day)]

    def future(self, sku, start_day, horizon=7):
        arr = self._cache[sku]
        return [float(arr[d % len(arr)]) for d in range(start_day, start_day + horizon)]

    def _precompute(self, days):
        for sku, cfg in PRODUCT_CATALOGUE.items():
            demands = [0.0] * days
            for d in range(days):
                demands[d] = self._one(cfg, d)
            # clamp negatives
            self._cache[sku] = [max(0.0, v) for v in demands]

    def _one(self, cfg, day):
        base   = cfg["base_demand"]
        weekly = cfg["weekly_pattern"][day % 7]
        trend  = 1.0 + cfg["trend_per_day"] * day
        yearly, noise_scale = 1.0, 1.0
        if self.scenario == "seasonal":
            yearly = 1.0 + 0.35 * math.sin(2 * math.pi * day / 90)
        elif self.scenario == "volatile":
            noise_scale = 3.0
        elif self.scenario == "trend_up":
            trend = 1.0 + cfg["trend_per_day"] * day * 3
        noise = self.rng.normal(0.0, cfg["noise_std"] * noise_scale)
        spike = cfg["spike_multiplier"] if self.rng.random() < cfg["spike_probability"] else 1.0
        return base * weekly * trend * yearly * spike + noise


print("\n" + "=" * 60)
print("INVENTORY RESTOCKING OPENENV — VALIDATION SUITE")
print("=" * 60)

# ── Test group 1: Demand simulator ───────────────────────────────────────────
print("\n[1] Demand Simulator")

def t_demand_positive():
    sim = DemandSimulator(seed=42)
    for sku in SKUS:
        for d in range(100):
            assert sim.demand(sku, d) >= 0, f"{sku} day {d} negative demand"

def t_demand_reproducible():
    s1 = DemandSimulator(seed=99)
    s2 = DemandSimulator(seed=99)
    for sku in SKUS:
        assert s1.demand(sku, 7) == s2.demand(sku, 7)

def t_demand_varies_by_dow():
    sim = DemandSimulator(seed=42, scenario="normal")
    # Monday (day 0 mod 7=0) vs Sunday (day 6 mod 7=6) for PROD-001
    mon = sim.demand("PROD-001", 0)
    sun = sim.demand("PROD-001", 6)
    # Sunday factor is 0.1 vs 1.0 Monday → Sunday should be << Monday
    assert sun < mon, f"Sunday {sun:.1f} should be < Monday {mon:.1f}"

def t_history_length():
    sim = DemandSimulator(seed=42)
    hist = sim.history("PROD-001", end_day=30, window=30)
    assert len(hist) == 30

def t_future_length():
    sim = DemandSimulator(seed=42)
    fut = sim.future("PROD-001", start_day=30, horizon=7)
    assert len(fut) == 7

def t_scenarios_differ():
    s_normal   = DemandSimulator(seed=42, scenario="normal")
    s_volatile = DemandSimulator(seed=42, scenario="volatile")
    # Over 50 days the volatile scenario should have higher std
    n_vals = [s_normal.demand("PROD-001", d) for d in range(50)]
    v_vals = [s_volatile.demand("PROD-001", d) for d in range(50)]
    n_mean = sum(n_vals) / len(n_vals)
    v_mean = sum(v_vals) / len(v_vals)
    n_std  = math.sqrt(sum((x - n_mean)**2 for x in n_vals) / len(n_vals))
    v_std  = math.sqrt(sum((x - v_mean)**2 for x in v_vals) / len(v_vals))
    assert v_std > n_std, f"volatile std {v_std:.2f} should exceed normal std {n_std:.2f}"

test("Demand values are non-negative", t_demand_positive)
test("Demand is reproducible with same seed", t_demand_reproducible)
test("Day-of-week seasonality works", t_demand_varies_by_dow)
test("History window correct length", t_history_length)
test("Future horizon correct length", t_future_length)
test("Volatile scenario has higher variance", t_scenarios_differ)

# ── Test group 2: Cost & reward maths ────────────────────────────────────────
print("\n[2] Cost & Reward Functions")

def _clamp(v, lo=0.0, hi=1.0): return max(lo, min(hi, v))

def _compute_reward(service_level, holding_cost, ordering_cost, stockout_cost, products_data):
    svc = service_level * 0.60
    balance_scores = []
    for p in products_data:
        lo = p["reorder_point"]
        hi = 0.75 * p["max_capacity"]
        stock = p["current_stock"]
        if stock < lo:
            bal = stock / lo if lo > 0 else 0.0
        elif stock > hi:
            bal = 1.0 - (stock - hi) / (p["max_capacity"] - hi + 1)
        else:
            bal = 1.0
        balance_scores.append(_clamp(bal))
    balance = (sum(balance_scores) / len(balance_scores)) * 0.20
    budget = sum(
        PRODUCT_CATALOGUE[p["sku"]]["base_demand"]
        * PRODUCT_CATALOGUE[p["sku"]]["unit_cost"] * 0.2
        for p in products_data
    )
    cost_penalty = min((holding_cost + ordering_cost + stockout_cost) / (budget + 1), 1.0)
    cost_term = -cost_penalty * 0.20
    return svc + balance + cost_term

def t_reward_perfect():
    products_data = []
    for sku, cfg in PRODUCT_CATALOGUE.items():
        mid = (cfg["reorder_point"] + 0.75 * cfg["max_capacity"]) / 2
        products_data.append({"sku": sku, "current_stock": mid,
                               "reorder_point": cfg["reorder_point"],
                               "max_capacity": cfg["max_capacity"]})
    r = _compute_reward(1.0, 0.0, 0.0, 0.0, products_data)
    assert r >= 0.75, f"Perfect scenario reward {r:.3f} should be >= 0.75"

def t_reward_stockout():
    products_data = []
    for sku, cfg in PRODUCT_CATALOGUE.items():
        products_data.append({"sku": sku, "current_stock": 0.0,
                               "reorder_point": cfg["reorder_point"],
                               "max_capacity": cfg["max_capacity"]})
    r = _compute_reward(0.0, 0.0, 0.0, 10000.0, products_data)
    assert r < 0.1, f"All-stockout reward {r:.3f} should be < 0.1"

def t_reward_in_range():
    products_data = []
    for sku, cfg in PRODUCT_CATALOGUE.items():
        products_data.append({"sku": sku, "current_stock": cfg["reorder_point"] * 0.5,
                               "reorder_point": cfg["reorder_point"],
                               "max_capacity": cfg["max_capacity"]})
    for svc in [0.0, 0.3, 0.6, 0.9, 1.0]:
        r = _compute_reward(svc, 100.0, 50.0, 20.0, products_data)
        assert -1.0 <= r <= 1.0, f"Reward {r} out of [-1, 1]"

def t_reward_partial_progress():
    """Better service level always yields higher reward (partial progress)."""
    products_data = []
    for sku, cfg in PRODUCT_CATALOGUE.items():
        mid = (cfg["reorder_point"] + 0.75 * cfg["max_capacity"]) / 2
        products_data.append({"sku": sku, "current_stock": mid,
                               "reorder_point": cfg["reorder_point"],
                               "max_capacity": cfg["max_capacity"]})
    r_high = _compute_reward(0.9, 50.0, 50.0, 0.0, products_data)
    r_low  = _compute_reward(0.3, 50.0, 50.0, 0.0, products_data)
    assert r_high > r_low, "Higher service level should yield higher reward"

test("Perfect conditions yield high reward", t_reward_perfect)
test("Full stockout yields near-zero reward", t_reward_stockout)
test("Reward always stays in [-1, 1]", t_reward_in_range)
test("Partial progress signal works", t_reward_partial_progress)

# ── Test group 3: Easy grader (F1) ───────────────────────────────────────────
print("\n[3] Easy Grader — identify_low_stock (F1)")

def _f1(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0

def _grade_easy(agent_skus, truth_skus):
    agent_set = set(s.upper() for s in agent_skus) & set(SKUS)
    truth_set = set(truth_skus)
    tp = len(truth_set & agent_set)
    fp = len(agent_set - truth_set)
    fn = len(truth_set - agent_set) * 2   # fn penalised 2x
    return _f1(tp, fp, fn)

def t_f1_perfect():
    truth = {"PROD-001", "PROD-003"}
    score = _grade_easy(list(truth), truth)
    assert abs(score - 1.0) < 1e-6, f"Perfect score should be 1.0, got {score}"

def t_f1_all_wrong():
    truth  = {"PROD-001", "PROD-003"}
    agent  = {"PROD-002", "PROD-004"}
    score  = _grade_easy(list(agent), truth)
    assert score == 0.0, f"All-wrong should be 0.0, got {score}"

def t_f1_fn_worse_than_fp():
    # Miss one real low-stock (FN) vs flag one extra (FP)
    truth = {"PROD-001", "PROD-003"}
    fn_agent = ["PROD-001"]          # missed PROD-003
    fp_agent = ["PROD-001", "PROD-003", "PROD-002"]  # extra PROD-002
    score_fn = _grade_easy(fn_agent, truth)
    score_fp = _grade_easy(fp_agent, truth)
    assert score_fn < score_fp, "Missing a low-stock item should hurt more than a false alarm"

def t_f1_empty_truth_empty_agent():
    score = _grade_easy([], set())
    assert score == 1.0, "No low-stock, no flags → perfect"

test("Perfect identification → score 1.0", t_f1_perfect)
test("All-wrong identification → score 0.0", t_f1_all_wrong)
test("FN penalised more than FP", t_f1_fn_worse_than_fp)
test("Empty truth + empty agent → 1.0", t_f1_empty_truth_empty_agent)

# ── Test group 4: Medium grader (MAPE) ───────────────────────────────────────
print("\n[4] Medium Grader — predict_demand (MAPE)")

def _mape(actual, predicted):
    errors = []
    for a, p in zip(actual, predicted):
        if a > 0:
            errors.append(abs(a - p) / a)
        elif p > 0:
            errors.append(1.0)
    return sum(errors) / len(errors) if errors else 0.0

def _mape_score(mean_mape):
    return max(0.0, 1.0 - mean_mape / 0.50)

def t_mape_perfect():
    actual = [45.0, 50.0, 48.0, 44.0, 53.0, 25.0, 5.0]
    score = _mape_score(_mape(actual, actual))
    assert abs(score - 1.0) < 1e-9

def t_mape_50pct_zero():
    actual    = [100.0] * 7
    predicted = [150.0] * 7   # 50% over
    score = _mape_score(_mape(actual, predicted))
    assert abs(score) < 1e-9, f"MAPE=50% should give score 0.0, got {score}"

def t_mape_partial():
    actual    = [100.0] * 7
    predicted = [125.0] * 7   # 25% over → MAPE=0.25 → score=0.5
    score = _mape_score(_mape(actual, predicted))
    assert abs(score - 0.5) < 0.01, f"MAPE=25% should give ~0.5, got {score}"

def t_mape_monotone():
    actual = [100.0] * 7
    scores = []
    for err in [0.0, 0.1, 0.2, 0.3, 0.4]:
        pred = [100 * (1 + err)] * 7
        scores.append(_mape_score(_mape(actual, pred)))
    assert scores == sorted(scores, reverse=True), "Higher MAPE → lower score"

test("Perfect forecast → score 1.0", t_mape_perfect)
test("50% MAPE → score 0.0", t_mape_50pct_zero)
test("25% MAPE → score ~0.5", t_mape_partial)
test("MAPE score is monotonically decreasing", t_mape_monotone)

# ── Test group 5: Hard grader composite ──────────────────────────────────────
print("\n[5] Hard Grader — optimize_reorder (composite)")

def _composite(service_level, cost_efficiency, stock_balance):
    return _clamp(0.40 * service_level + 0.35 * cost_efficiency + 0.25 * stock_balance)

def t_composite_perfect():
    assert abs(_composite(1.0, 1.0, 1.0) - 1.0) < 1e-9

def t_composite_zero():
    assert _composite(0.0, 0.0, 0.0) == 0.0

def t_composite_weights():
    # service level dominates (weight 0.40)
    s1 = _composite(1.0, 0.0, 0.0)
    s2 = _composite(0.0, 1.0, 0.0)
    s3 = _composite(0.0, 0.0, 1.0)
    assert abs(s1 - 0.40) < 1e-9
    assert abs(s2 - 0.35) < 1e-9
    assert abs(s3 - 0.25) < 1e-9

def t_composite_partial():
    # 90% service, 50% cost eff, 70% balance
    score = _composite(0.90, 0.50, 0.70)
    expected = 0.40*0.90 + 0.35*0.50 + 0.25*0.70
    assert abs(score - expected) < 1e-9

test("Perfect composite → 1.0", t_composite_perfect)
test("Zero composite → 0.0", t_composite_zero)
test("Weights sum correctly (0.40/0.35/0.25)", t_composite_weights)
test("Partial composite is correct", t_composite_partial)

# ── Test group 6: EOQ baseline ───────────────────────────────────────────────
print("\n[6] Baseline Agent — EOQ Formula")

def _eoq(D_per_day, S, H_per_day):
    D = D_per_day * 365
    H = H_per_day * 365
    if H <= 0: return D_per_day * 30
    return math.sqrt(2 * D * S / H)

def t_eoq_positive():
    for sku, cfg in PRODUCT_CATALOGUE.items():
        q = _eoq(cfg["base_demand"], cfg["fixed_ordering_cost"],
                 cfg["holding_cost_per_unit_per_day"])
        assert q > 0, f"EOQ for {sku} should be positive"

def t_eoq_ordering_cost_effect():
    """Higher ordering cost → bigger EOQ (batch more to amortise fixed cost)."""
    q_lo = _eoq(50.0, 10.0, 0.05)
    q_hi = _eoq(50.0, 200.0, 0.05)
    assert q_hi > q_lo

def t_eoq_holding_cost_effect():
    """Higher holding cost → smaller EOQ (order smaller amounts more often)."""
    q_lo = _eoq(50.0, 50.0, 0.01)
    q_hi = _eoq(50.0, 50.0, 0.50)
    assert q_lo > q_hi

def t_eoq_all_products():
    print()
    print("    EOQ values for all products:")
    for sku, cfg in PRODUCT_CATALOGUE.items():
        q = _eoq(cfg["base_demand"], cfg["fixed_ordering_cost"],
                 cfg["holding_cost_per_unit_per_day"])
        days = q / cfg["base_demand"]
        print(f"      {sku} ({cfg['name'][:20]:20s}): EOQ={q:.0f} units  (~{days:.0f} day supply)")
    print()

test("EOQ > 0 for all products", t_eoq_positive)
test("Higher ordering cost → larger EOQ", t_eoq_ordering_cost_effect)
test("Higher holding cost → smaller EOQ", t_eoq_holding_cost_effect)
test("EOQ values printed for all products", t_eoq_all_products)

# ── Test group 7: Demand scenario sample print ───────────────────────────────
print("\n[7] Demand Sample Output (seed=42, 7 days)")

def t_sample_print():
    sim = DemandSimulator(seed=42)
    print()
    header = f"  {'SKU':<10} {'Mon':>6} {'Tue':>6} {'Wed':>6} {'Thu':>6} {'Fri':>6} {'Sat':>6} {'Sun':>6}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for sku in SKUS:
        vals = [round(sim.demand(sku, d), 1) for d in range(7)]
        cfg  = PRODUCT_CATALOGUE[sku]
        row  = f"  {sku:<10} " + " ".join(f"{v:>6.1f}" for v in vals)
        print(row)
    print()

test("Sample demand table printed", t_sample_print)

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
passed = sum(1 for _, ok, _ in results if ok)
total  = len(results)
print(f"RESULTS: {passed}/{total} tests passed")
if passed == total:
    print("🎉 ALL TESTS PASSED — Environment logic validated")
else:
    print("FAILURES:")
    for name, ok, msg in results:
        if not ok:
            print(f"  ❌ {name}: {msg}")
    sys.exit(1)
print("=" * 60)
