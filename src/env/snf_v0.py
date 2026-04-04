import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Tuple, Dict, Any
import sys
import os

import matplotlib.pyplot as plt
plt.ion()
from collections import deque

from pathlib import Path
import matplotlib.image as mpimg

root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(root_dir)

from snfsim import Simulator, load_config
from hybrid_risk_model import HybridRiskModel

class SNFEnvironment(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 1}

    def __init__(self, 
                max_beds: int = None,
                initial_cna_hours: list = None,
                referral_rate: float = None,
                max_episode_steps: int = None,
                scalarization_weights = None):
        
        super(SNFEnvironment, self).__init__()

        cfg = load_config()
        sim_cfg = cfg.get('simulator', {})
        env_cfg = cfg.get('environment', {})
        render_cfg = cfg.get('render', {})

        def _require(arg, section, key, section_name):
            if arg is not None:
                return arg
            if key in section:
                return section[key]
            raise RuntimeError(
                f"Missing required parameter '{key}' in {section_name} config and not provided as argument. "
                "Provide it as a constructor argument or add it to config/config.yaml."
            )

        specs = [
            ('max_beds', max_beds, sim_cfg, 'max_beds', 'simulator', int),
            ('initial_cna_hours', initial_cna_hours, sim_cfg, 'initial_cna_hours', 'simulator', list),
            ('num_referrals', referral_rate, sim_cfg, 'referral_rate', 'simulator', int),
            ('max_episode_steps', max_episode_steps, env_cfg, 'max_episode_steps', 'environment', int),
            ('scalarization_weights', scalarization_weights, env_cfg, 'default_scalarization_weights', 'environment', list),
            ('occupancy_target', None, env_cfg, 'occupancy_target', 'environment', lambda v: (float(v[0]), float(v[1]))),
            ('reimbursement_expected_multiplier', None, env_cfg, 'reimbursement_expected_multiplier', 'environment', float),
            ('reimbursement_target_multiplier', None, env_cfg, 'reimbursement_target_multiplier', 'environment', float),
            ('nursing_hours_target', None, env_cfg, 'nursing_hours_target', 'environment', lambda v: (float(v[0]), float(v[1]))),
            ('rehospitalization_penalty_ramp_days', None, env_cfg, 'rehospitalization_penalty_ramp_days', 'environment', float),
            ('render_visualize', None, render_cfg, 'render_visualize', 'render', lambda v: bool(v)),
            ('render_console', None, render_cfg, 'render_console', 'render', lambda v: bool(v)),
            ('render_frequency', None, render_cfg, 'render_frequency', 'render', int),
        ]

        for attr, arg_val, section, key, section_name, conv in specs:
            raw = _require(arg_val, section, key, section_name)
            try:
                value = conv(raw) if conv is not None else raw
            except Exception as e:
                raise RuntimeError(f"Invalid value for '{key}' in {section_name}: {e}") from e
            setattr(self, attr, value)
        
        self.auto_reset_on_truncate = env_cfg.get('auto_reset_on_truncate', False)
        self.auto_reset_on_terminate = env_cfg.get('auto_reset_on_terminate', False)

        self.simulator = Simulator(
            max_beds=self.max_beds,
            cna_hours_per_shift=self.initial_cna_hours,
            referral_rate=self.num_referrals
        )

        self.current_step = 0 # initialize runtime counter
        
        self.action_space = spaces.Dict({
            'accept_referrals': spaces.MultiBinary(self.num_referrals),
            'staffing_changes': spaces.Dict({
                'full_time': spaces.Box(
                    low=-2, high=2, shape=(3,), dtype=np.int32
                ),
                'prn': spaces.Box(
                    low=0, high=self.simulator.prn_cnas['total'], shape=(3,), dtype=np.int32
                ),
                'agency': spaces.Box(
                    low=0, high=self.simulator.agency_cnas['total'], shape=(3,), dtype=np.int32
                )
            })
        })

        self.observation_space = spaces.Dict({
            'facility_state': spaces.Box(
                low=np.array([0, 0, 0, 0, 0]), 
                high=np.array([1, float('inf'), float('inf'), float('inf'), self.max_beds]),
                shape=(5,),  # for the facility, we store [occupancy_rate, revenue, nursing_cost, average_patient_risk, patient_count]
                dtype=np.float32
            ),
            'staffing': spaces.Box(
                low=0,
                high=float('inf'),
                shape=(3,), # for each day, we store on-floor CNA hours [day, evening, night]
                dtype=np.float32
            ),
            'referrals': spaces.Box(
                low=0,
                high=float('inf'),
                shape=(self.num_referrals, 3), # for each referral we store [reimbursement, expected_los, age]
                dtype=np.float32
            ), 
        })

        if getattr(self, 'render_visualize', False):
            self._render_fig = plt.figure(num="SNFsim visual console", figsize=(10, 6), dpi=100, constrained_layout=True)
            try:
                plt.style.use('seaborn-darkgrid')
            except Exception:
                pass
            gs = self._render_fig.add_gridspec(2, 2, height_ratios=[2, 1.4], wspace=0.06, hspace=0.04)
            self._render_axs = {
                'timeseries': self._render_fig.add_subplot(gs[0, 0]),
                'occupancy': self._render_fig.add_subplot(gs[0, 1]),
                'staffing': self._render_fig.add_subplot(gs[1, 0]),
                'histograms': self._render_fig.add_subplot(gs[1, 1]),
            }
            self._rehab_ax = None
            try:
                self._render_fig.subplots_adjust(left=0.06, right=0.98, top=0.96, bottom=0.06)
            except Exception:
                pass
            # lightweight history buffers (bounded)
            self._history_len = 200
            self._time_history = deque(maxlen=self._history_len)
            self._revenue_history = deque(maxlen=self._history_len)
            self._cost_history = deque(maxlen=self._history_len)
            self._rehab_history = deque(maxlen=self._history_len)
            self._occupancy_history = deque(maxlen=self._history_len)
            self._avg_risk_history = deque(maxlen=self._history_len)
            try:
                init_state = self.simulator.get_state()
                init_patients = init_state.get('patients', [])
            except Exception:
                init_patients = []
            def _patient_key(p):
                return p.get('id') if 'id' in p else (p.get('age'), p.get('length_of_stay'), round(p.get('rehospitalization_risk', 0.0), 4))
            self._prev_patient_ids = set([_patient_key(p) for p in init_patients])
            self._last_joined = []
            self._last_left = []
            try:
                logo_path = Path(root_dir) / "assets" / "snfsim_logo.png"
                if logo_path.exists():
                    self._logo_img = mpimg.imread(str(logo_path))
                    try:
                        self._logo_ax = self._render_fig.add_axes([0.82, 0.78, 0.18, 0.18], anchor='NE', zorder=5)
                        self._logo_ax.imshow(self._logo_img, alpha=0.95)
                        self._logo_ax.axis('off')
                    except Exception:
                        self._logo_ax = None
                else:
                    self._logo_img = None
                    self._logo_ax = None
            except Exception:
                self._logo_img = None
                self._logo_ax = None
            try:
                plt.show(block=False)
            except Exception:
                pass
        else:
            self._render_fig = None
            self._render_axs = None
            self._logo_img = None
            self._logo_ax = None
            self._prev_patient_ids = set()
            self._last_joined = []
            self._last_left = []
            self._rehab_ax = None

    def reset(self, seed=None, options=None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        super().reset(seed=seed)
        
        self.current_step = 0
        self.simulator.reset()
        
        return self._get_observation(), {}

    def _is_episode_terminal(self) -> bool:
        # placeholder for custom terminal logic (if wanted)

        return False
    
    def step(self, action: Dict[str, Any]) -> Tuple[Dict[str, Any], np.ndarray, bool, bool, Dict[str, Any]]:
            self.current_step += 1
            self.simulator.step(action)

            if getattr(self, 'render_visualize', False):
                state = self.simulator.get_state()
                self._time_history.append(state.get('time_step', self.current_step))
                self._revenue_history.append(self.simulator.daily_revenue)
                self._cost_history.append(self.simulator.daily_staffing_cost)
                self._rehab_history.append(self.simulator.daily_rehospitalizations)
                self._occupancy_history.append(len(self.simulator.patients) / float(self.max_beds))
                patient_risks = [p.get('rehospitalization_risk', 0.0) for p in state.get('patients', [])]
                self._avg_risk_history.append(np.mean(patient_risks) if patient_risks else 0.0)
                def _patient_key(p):
                    return p.get('id') if 'id' in p else (p.get('age'), p.get('length_of_stay'), round(p.get('rehospitalization_risk', 0.0), 4))
                current_keys = set([_patient_key(p) for p in state.get('patients', [])])
                joined_keys = list(current_keys - self._prev_patient_ids)
                left_keys = list(self._prev_patient_ids - current_keys)
                # try to resolve display names/info for joined/left (fallback to keys)
                def _resolve_keys(keys, patients):
                    by_key = { _patient_key(p): p for p in patients }
                    out = []
                    for k in keys:
                        p = by_key.get(k)
                        if p is not None:
                            if 'id' in p:
                                out.append(str(p['id']))
                            else:
                                out.append(f"age={p.get('age', '?')}, los={p.get('length_of_stay', '?')}")
                        else:
                            out.append(str(k))
                    return out
                self._last_joined = _resolve_keys(joined_keys, state.get('patients', []))
                self._last_left = _resolve_keys(left_keys, state.get('patients', []))
                self._prev_patient_ids = current_keys
            vector_reward = self._calculate_vector_reward()
            scalarized_reward = np.sum(vector_reward * self.scalarization_weights)
  
            terminated = bool(self._is_episode_terminal())
            truncated = bool(self.current_step >= self.max_episode_steps)

            observation = self._get_observation()
            reset_called = False

            info = {
                'daily_revenue': self.simulator.daily_revenue,
                'daily_rehospitalizations': self.simulator.daily_rehospitalizations,
                'daily_staffing_cost': self.simulator.daily_staffing_cost,
                'reward_components': {
                    'reimbursement_reward': float(vector_reward[0]),
                    'nursing_fee_reward': float(vector_reward[1]),
                    'rehospitalization_reward': float(vector_reward[2]),
                    'occupancy_reward': float(vector_reward[3])
                },
                'reset_called': reset_called
            }

            # auto-reset (set flag in config)
            if (terminated and self.auto_reset_on_terminate) or (truncated and self.auto_reset_on_truncate):
                self.reset()
                info['reset_called'] = True
            
            return observation, float(scalarized_reward), terminated, truncated, info
    
    def _calculate_occupancy_reward(self, occupancy_rate: float, target_rate: list) -> float:
        if occupancy_rate == 0:
            return -1.0
        if occupancy_rate > target_rate[1]:
            excess_proportion = (occupancy_rate - target_rate[1]) / (1.0 - target_rate[1])
            reward = 1.0 - 2.0 * excess_proportion
        elif occupancy_rate < target_rate[0]:
            progress_proportion = occupancy_rate / target_rate[0]
            reward = -1.0 + 2.0 * progress_proportion
        else:
            reward = 1.0
        return max(-1.0, min(1.0, reward))

    def _calculate_reimbursement_reward(self, current_occupancy: int) -> float:
        total_reimbursement = self.simulator.daily_revenue
        mean_reimbursement = self.simulator.reimbursement_stats['mean']
        high_reimbursement = self.simulator.reimbursement_stats['percentile_90']
        expected_revenue = self.max_beds * float(self.reimbursement_expected_multiplier) * mean_reimbursement
        target_revenue = self.max_beds * float(self.reimbursement_target_multiplier) * high_reimbursement

        if total_reimbursement <= expected_revenue:
            reward = (total_reimbursement / expected_revenue) - 1
        else:
            reward = (total_reimbursement - expected_revenue) / (target_revenue - expected_revenue)

        return max(-1.0, min(1.0, reward))

    def _calculate_nursing_fee_reward(self, current_occupancy: int) -> float:
        max_fee = self.simulator.calculate_max_nursing_fee()
        if max_fee == 0:
            return 0.0

        normalized_cost = self.simulator.daily_staffing_cost / max_fee
        reward = -normalized_cost * 2 + 1

        if current_occupancy > 0:
            total_nursing_hours = sum(self.simulator.cna_hours)
            hours_per_patient = total_nursing_hours / current_occupancy

            low, high = self.nursing_hours_target
            center = (low + high) / 2.0
            half_width = max((high - low) / 2.0, 1e-6)

            if low <= hours_per_patient <= high:
                efficiency_bonus = 0.2 * (1.0 - min(abs(hours_per_patient - center) / half_width, 1.0))
                reward += efficiency_bonus

        return max(-1.0, min(1.0, reward))

    def _calculate_rehospitalization_reward(self, current_occupancy: int) -> float:
        rehospitalizations = self.simulator.daily_rehospitalizations

        if current_occupancy > 0:
            if rehospitalizations == 0:
                reward = 1.0
            else:
                rehospitalization_rate = rehospitalizations / current_occupancy
                reward = 1.0 - 2 * (rehospitalization_rate ** 2)
        else:
            ramp_days = max(float(self.rehospitalization_penalty_ramp_days), 1.0)
            time_factor = min(self.current_step / ramp_days, 1.0)
            reward = -1.0 * time_factor

        return max(-1.0, min(1.0, reward))

    def _calculate_vector_reward(self) -> np.ndarray:
        current_occupancy = len(self.simulator.patients)
        occupancy_rate = current_occupancy / self.max_beds
        return np.array([
            self._calculate_reimbursement_reward(current_occupancy),
            self._calculate_nursing_fee_reward(current_occupancy),
            self._calculate_rehospitalization_reward(current_occupancy),
            self._calculate_occupancy_reward(occupancy_rate, list(self.occupancy_target)),
        ], dtype=np.float32)

    def _create_risk_histogram(self, risks, num_bins=20):
        # create a histogram of rehospitalization risks with a fixed number of bins

        if len(risks) == 0:
            return np.zeros(num_bins, dtype=np.float32)

        hist, _ = np.histogram(
            risks, 
            bins=num_bins, 
            range=(0, 1),
            density=False
        )
        
        return hist.astype(np.float32) / max(len(risks), 1)

    def _create_los_histogram(self, los, num_bins=20):
        # create a histogram of LoS with a fixed number of bins

        if len(los) == 0:
            return np.zeros(num_bins, dtype=np.float32)
        
        max_los = np.max(los)
        hist, _ = np.histogram(
            los, 
            bins=num_bins, 
            range=(0, max(max_los, 1)),
            density=False
        )
        
        return hist.astype(np.float32) / max(len(los), 1)

    def _get_observation(self) -> Dict[str, Any]:
        state = self.simulator.get_state()
        
        # facility metrics
        occupancy_rate = len(self.simulator.patients) / self.max_beds
        revenue = self.simulator.daily_revenue
        cost = self.simulator.daily_staffing_cost
        patient_risks = [p.get('rehospitalization_risk', 0) for p in state['patients']]
        avg_risk = np.mean(patient_risks) if patient_risks else 0.0
        patient_count = len(self.simulator.patients)
        
        # facility state
        facility_state = np.array([
            occupancy_rate,
            revenue, 
            cost,
            avg_risk,
            patient_count
        ], dtype=np.float32)
        
        # staffing metrics
        staffing = np.array(self.simulator.cna_hours, dtype=np.float32)
        
        # referral metrics
        referrals = state.get('referrals', [])
        referral_features = np.zeros((self.num_referrals, 3), dtype=np.float32)

        for i, ref in enumerate(referrals[:self.num_referrals]):
            referral_features[i, 0] = ref['expected_reimbursement']
            referral_features[i, 1] = ref['length_of_stay']
            referral_features[i, 2] = ref['age']
        
        return {
            'facility_state': facility_state,
            'staffing': staffing,
            'referrals': referral_features
        }

    def render(self, mode='human'):
        if not (getattr(self, 'render_console', False) or getattr(self, 'render_visualize', False)):
             return None

        if getattr(self, 'render_visualize', False) and getattr(self, '_render_fig', None) is not None:
            try:
                if not plt.fignum_exists(self._render_fig.number):
                    self.render_visualize = False
                    self._render_fig = None
                    self._render_axs = None
                    self._logo_ax = None
                    if getattr(self, 'render_console', False):
                        print("Visualization window closed. Rendering concluded for this run.")
                    return None
            except Exception:
                self.render_visualize = False
                self._render_fig = None
                self._render_axs = None
                self._logo_ax = None
                return None

        state = self.simulator.get_state()
        rewards = self._calculate_vector_reward()

        if getattr(self, 'render_visualize', False) and self._render_axs is not None:

            ts_ax = self._render_axs['timeseries']
            ts_ax.clear()
            times = list(self._time_history)
            if len(times) == 0:
                times = list(range(len(self._revenue_history)))

            left = ts_ax
            left.plot(times, list(self._revenue_history), label='Revenue', color='#2ca02c', lw=1.5)
            left.plot(times, list(self._cost_history), label='Staffing Cost', color='#d62728', lw=1.5)
            left.set_xlabel("Day")
            left.set_ylabel("Dollars")
            # annotate last left-axis values
            if len(times) > 0 and len(self._revenue_history) > 0:
                left.scatter(times[-1], self._revenue_history[-1], color='#2ca02c')
                left.text(times[-1], self._revenue_history[-1], f" ${self._revenue_history[-1]:.0f}", color='#2ca02c', ha='left', va='bottom', fontsize=8)
            if len(times) > 0 and len(self._cost_history) > 0:
                left.scatter(times[-1], self._cost_history[-1], color='#d62728')
                left.text(times[-1], self._cost_history[-1], f" ${self._cost_history[-1]:.0f}", color='#d62728', ha='left', va='bottom', fontsize=8)

            if self._rehab_ax is None:
                try:
                    self._rehab_ax = left.twinx()
                except Exception:
                    self._rehab_ax = None

            if self._rehab_ax is not None:
                self._rehab_ax.clear()
                self._rehab_ax.plot(times, list(self._rehab_history), label='Rehospitalizations', color='#1f77b4', lw=1.5, linestyle='--')
                self._rehab_ax.set_ylabel("Rehospitalizations", color='#1f77b4', rotation=270, labelpad=12)
                self._rehab_ax.yaxis.set_label_position("right")
                self._rehab_ax.yaxis.tick_right()
                try:
                    self._rehab_ax.spines["right"].set_color('#1f77b4')
                except Exception:
                    pass
                self._rehab_ax.tick_params(axis='y', colors='#1f77b4')
                if len(times) > 0 and len(self._rehab_history) > 0:
                    self._rehab_ax.scatter(times[-1], self._rehab_history[-1], color='#1f77b4', zorder=5)
                    self._rehab_ax.text(times[-1], self._rehab_history[-1], f" {int(self._rehab_history[-1])}", color='#1f77b4', ha='left', va='bottom', fontsize=8)

            lines_left, labels_left = left.get_legend_handles_labels()
            if self._rehab_ax is not None:
                lines_right, labels_right = self._rehab_ax.get_legend_handles_labels()
            else:
                lines_right, labels_right = [], []
            ts_ax.legend(lines_left + lines_right, labels_left + labels_right, loc='upper left', fontsize=8)
            ts_ax.set_title("Recent Facility Metrics")

            occ_ax = self._render_axs['occupancy']
            occ_ax.clear()
            n_patients = len(self.simulator.patients)
            free = max(self.max_beds - n_patients, 0)
            sizes = [n_patients, free]
            colors = ["#5895c7", '#eaeaea']
            occ_ax.pie(sizes, labels=[f"Occupied ({n_patients})", f"Free ({free})"], colors=colors, startangle=90, autopct=lambda pct: f"{pct:.0f}%" if pct>0 else "")
            occ_ax.set_title("Occupancy")

            staff_ax = self._render_axs['staffing']
            staff_ax.clear()
            shifts = ['Day', 'Evening', 'Night']
            ft = np.array(state['staffing_details']['full_time'], dtype=float)
            prn = np.array(state['staffing_details']['prn'], dtype=float)
            ag = np.array(state['staffing_details']['agency'], dtype=float)
            staff_ax.bar(shifts, ft, color='#4c72b0', label='Full-time')
            staff_ax.bar(shifts, prn, bottom=ft, color='#55a868', label='PRN')
            staff_ax.bar(shifts, ag, bottom=ft + prn, color='#c44e52', label='Agency')
            staff_ax.set_title("CNA Hours per Shift (current)")
            staff_ax.set_ylabel("Hours")
            staff_ax.legend(fontsize=8)
            for i, (a, b, c) in enumerate(zip(ft, prn, ag)):
                total = a + b + c
                staff_ax.text(i, total + max(1.0, 0.01 * total), f"{total:.0f}", ha='center', va='bottom', fontsize=8)

            hist_ax = self._render_axs['histograms']
            hist_ax.clear()
            patient_risks = [p.get('rehospitalization_risk', 0.0) for p in state.get('patients', [])]
            los_list = [p.get('length_of_stay', 0.0) for p in state.get('patients', [])]
            # risk histogram
            if len(patient_risks) > 0:
                rh = self._create_risk_histogram(patient_risks, num_bins=12)
                bins = np.linspace(0, 1, len(rh))
                hist_ax.bar(bins, rh, width=1.0/len(rh), color='#7f7f7f', alpha=0.9)
                hist_ax.set_xlabel("Readmit risk")
            else:
                hist_ax.text(0.5, 0.6, "No patients", ha='center', va='center', fontsize=9, color='#777777')
            if len(los_list) > 0:
                los_hist = self._create_los_histogram(los_list, num_bins=12)
                if 'rh' in locals() and rh.max() > 0:
                    scale = rh.max() / (los_hist.max() + 1e-9)
                else:
                    scale = 1.0
                xx = bins + (0.5 / len(bins))
                hist_ax.plot(xx, los_hist * scale, color='#ff7f0e', lw=1.5, label='LoS (scaled)')
                hist_ax.legend(fontsize=8)
            hist_ax.set_title("Rehospitalization Risk and LoS")
            hist_ax.grid(axis='y', linestyle=':', alpha=0.5)

        if getattr(self, 'render_console', False) and mode == 'human':
            print(f"\nDay {state['time_step']}")
            print(f"Occupancy: {state['current_occupancy']}/{self.max_beds}")
            print("\nReward Components:")
            print(f"Reimbursement Reward: {rewards[0]:.2f}")
            print(f"Nursing Fee Reward: {rewards[1]:.2f}")
            print(f"Rehospitalization Reward: {rewards[2]:.2f}")
            print(f"Occupancy Reward: {rewards[3]:.2f}")
            print(f"\nDaily Metrics: Revenue ${self.simulator.daily_revenue:.2f}, Staffing Cost ${self.simulator.daily_staffing_cost:.2f}, Rehospitalizations {self.simulator.daily_rehospitalizations}")

        if mode == 'human' and getattr(self, 'render_visualize', False) and self._render_fig is not None:
            try:
                self._render_fig.canvas.draw_idle()
                plt.pause(0.02)
            except Exception:
                try:
                    self._render_fig.canvas.draw()
                    plt.pause(0.02)
                except Exception:
                    pass
            return None

        if mode == 'rgb_array' and getattr(self, 'render_visualize', False) and self._render_fig is not None:
            try:
                self._render_fig.canvas.draw()
                canvas = self._render_fig.canvas
                if hasattr(canvas, "tostring_rgb"):
                    buf = canvas.tostring_rgb()
                    width, height = map(int, self._render_fig.get_size_inches() * self._render_fig.dpi)
                    return np.frombuffer(buf, dtype=np.uint8).reshape(height, width, 3)
                if hasattr(canvas, "tostring_argb"):
                    argb = canvas.tostring_argb()
                    width, height = map(int, self._render_fig.get_size_inches() * self._render_fig.dpi)
                    arr = np.frombuffer(argb, dtype=np.uint8).reshape(height, width, 4)
                    return arr[:, :, 1:4].copy()
                buf = canvas.buffer_rgba()
                arr = np.asarray(buf)
                return arr[:, :, :3].copy()
            except Exception:
                return None

        return None

# Register the environment
from gymnasium.envs.registration import register

register(
    id='SNF-v0',
    entry_point='SNFEnv:SNFEnv',
    max_episode_steps=365,
)

if __name__ == "__main__":
    env = SNFEnvironment()
    obs, info = env.reset()

    try:
        for t in range(50):
            act = env.action_space.sample()
            act['accept_referrals'] = act['accept_referrals'].astype(np.int32)
            act['staffing_changes']['full_time'] = np.clip(np.round(act['staffing_changes']['full_time']).astype(np.int32), -2, 2)
            act['staffing_changes']['prn'] = np.clip(np.round(act['staffing_changes']['prn']).astype(np.int32), 0, int(env.simulator.prn_cnas['total']))
            act['staffing_changes']['agency'] = np.clip(np.round(act['staffing_changes']['agency']).astype(np.int32), 0, int(env.simulator.agency_cnas['total']))
            action = act

            obs, reward, terminated, truncated, info = env.step(action)
            env.render(mode='human')   # set render_visualize in config.yaml to see GUI

            if terminated or truncated:
                break
    finally:
        env.close()