"""
environment -- physics, environment and rule-based controllers for the
solar building battery scheduling project.

One copy, used by every notebook, the tests and the dashboard,
so two versions can never drift apart.
"""
import os
import sys

import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces
from scipy.optimize import linprog
# Dataset and its matching CFG. Switch with the RL_DATASET environment
# variable: "one_building" (phase 1) or "all_17_buildings" (phase 2).
for _p in (".", "./code", os.path.dirname(os.path.abspath(__file__)),
           "/kaggle/input/rl-code", "/kaggle/working"):
    if os.path.exists(os.path.join(_p, "dataset.py")) and _p not in sys.path:
        sys.path.insert(0, _p)
from dataset import load_dataset

DATASET = os.environ.get("RL_DATASET", "one_building")
DF, CFG = load_dataset(DATASET)

# Fractions of P_MAX; negative = charge, positive = discharge.
#
# The five-level set this replaced ([-1, -0.5, 0, 0.5, 1]) had a smallest
# non-zero step of 0.5 * P_MAX = 2.47 kW on Building_5, while the LP optimum
# asks for less than 1.53 kW in 90% of hours and less than 0.09 kW in half of
# them. Every useful move was therefore unavailable, the agents sat idle for
# 82-96% of the test period, and dynamic programming over that action set put
# the best reachable cost at 91.2 EGP against the LP optimum of 68.1.
# Levels are packed near zero because that is where the optimum lives.
ACTIONS = np.array([-1.0, -0.6, -0.35, -0.2, -0.1, -0.05,
                    0.0,
                    0.05, 0.1, 0.2, 0.35, 0.6, 1.0])
FC_COLS = [f"pv_fc_{k}" for k in range(1, CFG["K_FC"] + 1)]
LOAD_FC_COLS = [f"load_fc_{k}" for k in range(1, CFG["K_FC"] + 1)]
PRICE_FC_COLS = [f"price_fc_{k}" for k in range(1, CFG["K_FC"] + 1)]
# Named indices, looked up rather than hard-coded, so the action set can change.
IDLE = int(np.argmin(np.abs(ACTIONS)))
CH_FULL, DIS_FULL = int(np.argmin(ACTIONS)), int(np.argmax(ACTIONS))
CH_HALF = int(np.argmin(np.abs(ACTIONS + 0.5)))
DIS_HALF = int(np.argmin(np.abs(ACTIONS - 0.5)))

def load_data(path=None):
    """The dataframe chosen by RL_DATASET, already loaded at import time."""
    if path:
        return pd.read_csv(path, parse_dates=["timestamp"], index_col="timestamp")
    return DF

class Battery:
    """State of charge with efficiency losses and hard power / capacity limits."""

    def __init__(self, cfg=CFG):
        self.soc_max, self.soc_min = cfg["SOC_MAX"], cfg["SOC_MIN"]
        self.p_max = cfg["P_MAX"]
        self.eta_ch, self.eta_dis = cfg["ETA_CH"], cfg["ETA_DIS"]
        self.soc = cfg["SOC_0"]

    def reset(self, soc):
        self.soc = float(np.clip(soc, self.soc_min, self.soc_max))
        return self.soc

    def _charge(self, p_req):
        room = (self.soc_max - self.soc) / self.eta_ch
        p_act = -min(abs(p_req), self.p_max, max(room, 0.0))
        self.soc += abs(p_act) * self.eta_ch
        return p_act

    def _discharge(self, p_req):
        available = (self.soc - self.soc_min) * self.eta_dis
        p_act = min(p_req, self.p_max, max(available, 0.0))
        self.soc -= p_act / self.eta_dis
        return p_act

    def step(self, p_req):
        """p_req in kW: positive = discharge, negative = charge.

        Returns (power actually delivered, shortfall against the request).
        """
        p_act = self._charge(p_req) if p_req < 0 else self._discharge(p_req)
        self.soc = float(np.clip(self.soc, self.soc_min, self.soc_max))
        return p_act, abs(p_req - p_act)
def grid_exchange(load_kw, pv_kw, p_act, cfg=CFG):
    """Split the net position into import / export, honouring the grid caps.

    Whatever the grid cannot supply becomes `unmet`; whatever it cannot
    absorb becomes `curtailed`.
    """
    net = load_kw - pv_kw - p_act          # positive = we need the grid
    import_raw, export_raw = max(net, 0.0), max(-net, 0.0)

    imported = min(import_raw, cfg["G_MAX"])
    unmet = import_raw - imported

    exported = min(export_raw, cfg["E_MAX"])
    curtailed = export_raw - exported
    return imported, exported, unmet, curtailed


def step_cost(imported, exported, price_buy, price_sell):
    return imported * price_buy - exported * price_sell


def step_reward(cost, unmet, curtailed, gap, cfg=CFG, safety_penalty=True):
    """Reward is negative cost, minus penalties for the things we must avoid."""
    reward = -cost - cfg["LAMBDA_UNMET"] * unmet - cfg["LAMBDA_CURTAIL"] * curtailed
    if safety_penalty:
        reward -= cfg["LAMBDA_SOC"] * gap
    return reward
def normalisation_bounds(df):
    """Maxima taken from the TRAIN split only -- the test set never sees itself."""
    train = df[df["split"] == "train"]
    return dict(
        pv=max(train.pv_kw.max(), 1e-6),
        load=train.load_kw.max(),
        price=train.price_buy.max(),
        temp_lo=train.temp_C.min() if "temp_C" in df else 0.0,
        temp_hi=train.temp_C.max() if "temp_C" in df else 1.0,
    )


def observation_size(cfg=CFG, use_forecast=True, use_weather=True,
                     use_load_forecast=True):
    # soc, pv, load, price, sin_h, cos_h, is_weekend
    # + K pv forecasts and K price forecasts when forecasting is on
    # + temperature when weather is on
    # + K load forecasts when the load forecast is on
    return (7
            + (2 * cfg["K_FC"] if use_forecast else 0)
            + (1 if use_weather else 0)
            + (cfg["K_FC"] if use_load_forecast else 0))


def build_observation(row, soc, mx, cfg=CFG, use_forecast=True, use_weather=True,
                      use_load_forecast=True):
    """Everything scaled to [0, 1] so the network sees comparable magnitudes."""
    obs = [
        (soc - cfg["SOC_MIN"]) / (cfg["SOC_MAX"] - cfg["SOC_MIN"]),
        row.pv_kw / mx["pv"],
        row.load_kw / mx["load"],
        row.price_buy / mx["price"],
        (row.sin_h + 1) / 2,
        (row.cos_h + 1) / 2,
        float(row.is_weekend),
    ]
    if use_forecast:
        obs += [row[k] / mx["pv"] for k in FC_COLS]
        # the tariff is published in advance, so future prices are known, not
        # leaked -- see add_price_forecast() in dataset.py
        obs += [row[k] / mx["price"] for k in PRICE_FC_COLS]
    if use_weather:
        span = max(mx["temp_hi"] - mx["temp_lo"], 1e-6)
        obs += [(row.temp_C - mx["temp_lo"]) / span]
    if use_load_forecast:
        obs += [row[k] / mx["load"] for k in LOAD_FC_COLS]
    return np.clip(np.array(obs, np.float32), 0, 1)

def _apply_scenario(df, price_scale, pv_scale):
    """Robustness scenarios: a price spike week, or a cloudy week."""
    df = df.copy()
    if price_scale is not None:
        df["price_buy"] = df["price_buy"] * price_scale
    if pv_scale is not None:
        for col in ["pv_kw"] + FC_COLS:
            df[col] = df[col] * pv_scale
    return df


def _full_days(df, split, horizon):
    days = df[df["split"] == split].index.normalize().unique()
    return [d for d in days if len(df.loc[str(d.date())]) == horizon]


class BuildingEnv(gym.Env):
    """One episode = one day = 24 hourly decisions about the battery."""

    metadata = {"render_modes": []}
    def __init__(self, df, cfg=CFG, split="train", use_forecast=True,
                 safety_penalty=True, seed=0, price_scale=None, pv_scale=None,
                 use_weather=True, use_load_forecast=True):
        super().__init__()
        self.cfg = cfg
        self.use_forecast = use_forecast
        self.safety_penalty = safety_penalty
        # Load is temperature driven, so temperature and the load forecast
        # are genuinely useful information for the agent.
        self.use_weather = use_weather and "temp_C" in df.columns
        self.use_load_forecast = use_load_forecast and "load_fc_1" in df.columns

        self.df = _apply_scenario(df, price_scale, pv_scale)
        self.days = _full_days(self.df, split, cfg["HORIZON"])
        self.mx = normalisation_bounds(self.df)

        self.battery = Battery(cfg)
        self.rng = np.random.default_rng(seed)

        n_obs = observation_size(cfg, use_forecast, self.use_weather,
                                 self.use_load_forecast)
        self.observation_space = spaces.Box(0.0, 1.0, (n_obs,), np.float32)
        self.action_space = spaces.Discrete(len(ACTIONS))
    def _obs(self):
        return build_observation(self.day.iloc[self.t], self.battery.soc, self.mx,
                                 self.cfg, self.use_forecast, self.use_weather,
                                 self.use_load_forecast)

    def reset(self, seed=None, options=None, day=None):
        super().reset(seed=seed)
        if seed is not None:                       # same seed -> same day (check_env needs this)
            self.rng = np.random.default_rng(seed)

        chosen = day if day is not None else self.days[self.rng.integers(len(self.days))]
        self.day = self.df.loc[str(pd.Timestamp(chosen).date())]
        self.date = pd.Timestamp(chosen)
        self.t = 0

        # Start anywhere the battery can actually be. The old fixed range
        # (3-7 kWh) came from a 10 kWh battery: on the district's 70 kWh pack
        # every training episode began empty, so the agent never saw a charged
        # battery and met one for the first time at evaluation.
        start_soc = (self.cfg["SOC_0"] if day is not None else
                     self.rng.uniform(self.cfg["SOC_MIN"], self.cfg["SOC_MAX"]))
        self.battery.reset(start_soc)
        self.soc0 = self.battery.soc
        return self._obs(), {}
    def step(self, action):
        cfg, row = self.cfg, self.day.iloc[self.t]

        p_req = float(ACTIONS[int(action)]) * cfg["P_MAX"]
        p_act, gap = self.battery.step(p_req)

        imported, exported, unmet, curtailed = grid_exchange(
            row.load_kw, row.pv_kw, p_act, cfg)
        cost = step_cost(imported, exported, row.price_buy, row.price_sell)
        reward = step_reward(cost, unmet, curtailed, gap, cfg, self.safety_penalty)

        self.t += 1
        done = self.t >= cfg["HORIZON"]
        if done:        # value the charge left in the battery, so it is not dumped for free
            reward += (self.battery.soc - self.soc0) * cfg["PRICE_OFFPEAK"]

        info = dict(cost=cost, imp=imported, exp=exported, unmet=unmet, curt=curtailed,
                    soc=self.battery.soc, p_act=p_act, gap=gap, action=int(action),
                    pv=row.pv_kw, load=row.load_kw, price=row.price_buy, hour=int(row.hour))
        obs = self._obs() if not done else np.zeros(self.observation_space.shape, np.float32)
        # cost in info stays in EGP; the scale only affects the learning signal
        return obs, float(reward) * cfg["REWARD_SCALE"], done, False, info
_CANDIDATE_POWER = ACTIONS * CFG["P_MAX"]


def match_action(p_desired):
    """Closest available action that does not exceed the power asked for.

    Without this a controller asks for a 3 kW charge even when the surplus is
    only 1.5 kW, and unintentionally buys the difference from the grid.
    """
    if p_desired >= 0:
        ok = np.where((_CANDIDATE_POWER >= 0) & (_CANDIDATE_POWER <= p_desired + 1e-9))[0]
    else:
        ok = np.where((_CANDIDATE_POWER <= 0) & (_CANDIDATE_POWER >= p_desired - 1e-9))[0]
    return int(ok[np.argmax(np.abs(_CANDIDATE_POWER[ok]))]) if len(ok) else IDLE


PEAK_PRICE = 0.9 * float(DF.price_buy.max())


def is_peak_hour(row):
    """Read off the tariff, so this works on any dataset."""
    return float(row.price_buy) >= PEAK_PRICE
def pol_B0(row, soc):
    """No battery at all -- the lower bound."""
    return IDLE


def pol_B1(row, soc):
    """Greedy: store every surplus, cover every deficit from the battery.

    match_action picks the largest step that does not overshoot, so this never
    buys from the grid just to charge, at any battery size.
    """
    surplus = row.pv_kw - row.load_kw
    if abs(surplus) < 1e-6:
        return IDLE
    return match_action(-surplus)


def pol_B2(row, soc):
    """Time-of-use: discharge through the expensive peak, and charge from the
    actual solar surplus the rest of the day."""
    if is_peak_hour(row):
        return DIS_FULL
    surplus = row.pv_kw - row.load_kw
    return match_action(-surplus) if surplus > 0 else IDLE

def pol_B3(row, soc):
    """Time-of-use done properly: solar first, cheap top-up only with spare
    grid capacity, discharge at peak, and always avoid breaching the cap."""
    deficit = row.load_kw - row.pv_kw
    reserve = CFG["SOC_MIN"] + 0.6 * (CFG["SOC_MAX"] - CFG["SOC_MIN"])
    cheap = float(row.price_buy) <= 1.05 * CFG["PRICE_OFFPEAK"]

    if deficit > CFG["G_MAX"]:                 # would breach the cap: discharge
        return match_action(deficit)
    if deficit < 0:                            # surplus: store it
        return match_action(deficit)
    if is_peak_hour(row):
        return DIS_FULL
    if cheap and soc < reserve:
        headroom = CFG["G_MAX"] - deficit      # charge only with what is spare
        return match_action(-headroom) if headroom > 0 else IDLE
    return IDLE


BASELINES = {"B0_no_battery": pol_B0, "B1_greedy": pol_B1,
             "B2_tou": pol_B2, "B3_tou_safe": pol_B3}

def run_policy(df, policy, split="test", name="policy", **env_kw):
    """Run a rule-based controller (a function of row, soc -> action)
    over every day of the split."""
    env = BuildingEnv(df, split=split, **env_kw)
    rows = []
    for day in env.days:
        env.reset(day=day)
        done = False
        while not done:
            row = env.day.iloc[env.t]
            _, reward, done, _, info = env.step(policy(row, env.battery.soc))
            rows.append(dict(agent=name, day=str(day.date()), reward=reward, **info))
    return pd.DataFrame(rows)


def run_model(df, model, split="test", name="DQN", **env_kw):
    """Run a stable-baselines3 model (or anything exposing .predict)."""
    env = BuildingEnv(df, split=split, **env_kw)
    rows = []
    for day in env.days:
        obs, _ = env.reset(day=day)
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, _, info = env.step(int(action))
            rows.append(dict(agent=name, day=str(day.date()), reward=reward, **info))
    return pd.DataFrame(rows)
# Decision variables per hour: charge, discharge, import, export, unmet, curtail, soc
_N_VARS = 7


def _variable_slices(T):
    """Index arrays for each decision variable, laid out blockwise."""
    return [np.arange(T) + k * T for k in range(_N_VARS)]


def _oracle_objective(day_df, idx, n, cfg):
    """Same expression as the environment reward, so the comparison is fair."""
    i_ch, i_dis, i_imp, i_exp, i_un, i_cu, i_soc = idx
    obj = np.zeros(n)
    obj[i_imp] = day_df.price_buy.values
    obj[i_exp] = -day_df.price_sell.values
    obj[i_un] = cfg["LAMBDA_UNMET"]
    obj[i_cu] = cfg["LAMBDA_CURTAIL"]
    obj[i_soc[-1]] = -cfg["PRICE_OFFPEAK"]      # value of leftover charge
    return obj
def _energy_balance_rows(day_df, idx, n):
    """import + unmet + pv + discharge = load + export + curtail + charge"""
    i_ch, i_dis, i_imp, i_exp, i_un, i_cu, i_soc = idx
    A, b = [], []
    for t in range(len(day_df)):
        row = np.zeros(n)
        row[i_imp[t]] = 1; row[i_un[t]] = 1; row[i_dis[t]] = 1
        row[i_exp[t]] = -1; row[i_cu[t]] = -1; row[i_ch[t]] = -1
        A.append(row)
        b.append(day_df.load_kw.values[t] - day_df.pv_kw.values[t])
    return A, b


def _battery_dynamics_rows(day_df, idx, n, soc0, cfg):
    """soc_t = soc_{t-1} + eta * charge_t - discharge_t / eta"""
    i_ch, i_dis, i_imp, i_exp, i_un, i_cu, i_soc = idx
    A, b = [], []
    for t in range(len(day_df)):
        row = np.zeros(n)
        row[i_soc[t]] = 1
        row[i_ch[t]] = -cfg["ETA_CH"]
        row[i_dis[t]] = 1 / cfg["ETA_DIS"]
        if t > 0:
            row[i_soc[t - 1]] = -1
        A.append(row)
        b.append(soc0 if t == 0 else 0.0)
    return A, b
def _oracle_bounds(idx, n, cfg):
    i_ch, i_dis, i_imp, i_exp, i_un, i_cu, i_soc = idx
    lo, hi = np.zeros(n), np.zeros(n)
    hi[i_ch] = cfg["P_MAX"]
    hi[i_dis] = cfg["P_MAX"]
    hi[i_imp] = cfg["G_MAX"]
    hi[i_exp] = cfg["E_MAX"]
    hi[i_un] = np.inf
    hi[i_cu] = np.inf
    lo[i_soc] = cfg["SOC_MIN"]
    hi[i_soc] = cfg["SOC_MAX"]
    return list(zip(lo, hi))


def oracle_day(day_df, cfg=CFG, soc0=None):
    """Optimal schedule for one day, knowing the whole day in advance."""
    T = len(day_df)
    n = _N_VARS * T
    soc0 = cfg["SOC_0"] if soc0 is None else soc0
    idx = _variable_slices(T)
    i_ch, i_dis, i_imp, i_exp, i_un, i_cu, i_soc = idx

    obj = _oracle_objective(day_df, idx, n, cfg)
    A1, b1 = _energy_balance_rows(day_df, idx, n)
    A2, b2 = _battery_dynamics_rows(day_df, idx, n, soc0, cfg)

    res = linprog(obj, A_eq=np.array(A1 + A2), b_eq=np.array(b1 + b2),
                  bounds=_oracle_bounds(idx, n, cfg), method="highs")
    assert res.success, res.message
    x = res.x

    return pd.DataFrame(dict(
        hour=day_df.hour.values, pv=day_df.pv_kw.values, load=day_df.load_kw.values,
        price=day_df.price_buy.values, soc=x[i_soc], p_act=x[i_dis] - x[i_ch],
        imp=x[i_imp], exp=x[i_exp], unmet=x[i_un], curt=x[i_cu],
        cost=x[i_imp] * day_df.price_buy.values - x[i_exp] * day_df.price_sell.values))
def run_oracle(df, split="test", name="Oracle_LP", **env_kw):
    env = BuildingEnv(df, split=split, **env_kw)
    out = []
    for day in env.days:
        solved = oracle_day(env.df.loc[str(day.date())])
        solved["day"] = str(day.date())
        solved["agent"] = name
        out.append(solved)
    return pd.concat(out, ignore_index=True)
def kpis(res, name=None, seed=None):
    n_days = res.day.nunique()
    pv_total = max(res.pv.sum(), 1e-9)
    return dict(
        agent=name or res.agent.iloc[0], seed=seed,
        cost_EGP=round(res.cost.sum(), 1),
        cost_per_day=round(res.cost.sum() / n_days, 2),
        unmet_kWh=round(res.unmet.sum(), 3),
        curtailed_kWh=round(res.curt.sum(), 2),
        self_consumption=round(100 * (res.pv.sum() - res.exp.sum() - res.curt.sum())
                               / pv_total, 1),
        soc_violations=int(((res.soc < CFG["SOC_MIN"] - 1e-6) |
                            (res.soc > CFG["SOC_MAX"] + 1e-6)).sum()),
        throughput_kWh=round(res.p_act.abs().sum(), 1),
        days=n_days)


def summary_table(traces, baseline="B1_greedy", oracle="Oracle_LP"):
    table = pd.DataFrame([kpis(r) for r in traces])
    cost_baseline = table.loc[table.agent == baseline, "cost_EGP"].mean()
    cost_oracle = table.loc[table.agent == oracle, "cost_EGP"].mean()
    table["savings_vs_B1_%"] = (100 * (cost_baseline - table.cost_EGP) / cost_baseline).round(1)
    table["optimality_gap_%"] = (100 * (table.cost_EGP - cost_oracle) / cost_oracle).round(1)
    return table.sort_values("cost_EGP")


class TabularQ:
    """Plain tabular Q-learning over a coarse (SoC x hour) grid.

    This is the Lecture 8 algorithm, kept as the simplest learning agent we
    can compare the deep ones against. It sees only two numbers -- how full
    the battery is and what hour it is -- so it cannot react to price, sun or
    load at all. That is the point: it marks the floor that function
    approximation has to beat.

    `predict` has the stable-baselines3 signature, so `run_model` takes it
    without knowing the difference.
    """

    def __init__(self, n_soc=10, n_hour=24, alpha=0.1, gamma=0.99, seed=0):
        self.n_act = len(ACTIONS)
        self.Q = np.zeros((n_soc, n_hour, self.n_act))
        self.n_soc, self.alpha, self.gamma = n_soc, alpha, gamma
        self.rng = np.random.default_rng(seed)

    def _cell(self, soc, hour):
        span = CFG["SOC_MAX"] - CFG["SOC_MIN"]
        row = (soc - CFG["SOC_MIN"]) / span * self.n_soc
        return int(np.clip(row, 0, self.n_soc - 1)), int(hour)

    def act(self, soc, hour, eps=0.0):
        if self.rng.random() < eps:
            return int(self.rng.integers(self.n_act))
        row, col = self._cell(soc, hour)
        return int(np.argmax(self.Q[row, col]))

    def predict(self, obs, deterministic=True):
        span = CFG["SOC_MAX"] - CFG["SOC_MIN"]
        soc = obs[0] * span + CFG["SOC_MIN"]
        hour = int(round(np.arctan2(obs[4] * 2 - 1, obs[5] * 2 - 1)
                         / (2 * np.pi) * 24)) % 24
        return self.act(soc, hour), None

    def learn(self, df, episodes=4000, seed=0):
        env = BuildingEnv(df, split="train", seed=seed)
        history = []
        for episode in range(episodes):
            eps = max(0.05, 1.0 - episode / (0.6 * episodes))
            env.reset()
            done, total = False, 0.0
            while not done:
                row, col = self._cell(env.battery.soc, env.day.iloc[env.t].hour)
                action = self.act(env.battery.soc, env.day.iloc[env.t].hour, eps)
                _, reward, done, _, _ = env.step(action)
                nxt = 0.0 if done else self.Q[self._cell(
                    env.battery.soc, env.day.iloc[env.t].hour)].max()
                self.Q[row, col, action] += self.alpha * (
                    reward + self.gamma * nxt - self.Q[row, col, action])
                total += reward
            history.append(total)
        return history
