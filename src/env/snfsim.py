import numpy as np
from patient import Patient
import random
from pathlib import Path
import yaml
import pickle
import pandas as pd
import sys
import os

from hybrid_risk_model import HybridRiskModel

root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(root_dir)

from data_sampler import DataSampler
from typing import Optional, Dict

def _load_wage_table(project_root: Path) -> Dict[str, Dict[str, float]]:
    wage_file = project_root / "data" / "wage_rates.yaml"
    if not wage_file.exists():
        raise FileNotFoundError(f"Wage rates file not found: {wage_file}")
    with open(wage_file, "r", encoding="utf-8") as f:
        table = yaml.safe_load(f) or {}
    normalized = {}
    for state, vals in table.items():
        normalized[state] = {
            "full_time": float(vals.get("full_time")),
            "prn": float(vals.get("prn")) if vals.get("prn") is not None else None,
            "agency": float(vals.get("agency"))
        }
    return normalized

def _get_wage_rates_from_config(cfg: dict, project_root: Path) -> Optional[Dict[str, float]]:
    wages_cfg = cfg.get("wages", {}) or {}
    if not wages_cfg.get("set_wages_based_on_state", False):
        return None
    state = wages_cfg.get("state")
    if not state:
        raise RuntimeError("wages.set_wages_based_on_state is true but 'state' is not set in config/config.yaml")
    table = _load_wage_table(project_root)
    if state not in table:
        raise RuntimeError(f"Unknown state '{state}' in wages config. Valid states: {sorted(table.keys())}")
    rates = table[state]
    # require keys present
    if rates.get("full_time") is None or rates.get("agency") is None:
        raise RuntimeError(f"Incomplete wage rates for state '{state}' in {project_root / 'data' / 'wage_rates.yaml'}")
    # if prn missing, fall back to full_time * 1.2 (optional heuristic) or raise; here prefer explicit error if absent
    if rates.get("prn") is None:
        raise RuntimeError(f"PRN rate missing for state '{state}' in wage table; add prn value or use overrides")
    return rates

def load_config():
    project_root = Path(__file__).parent.parent.parent
    config_path = project_root / 'config' / 'config.yaml'
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    return config

def load_pure_model():
    config = load_config()
    project_root = Path(config['project_path'])
    model_path = project_root / config['models']['rehospitalization']
    with open(model_path, 'rb') as f:
        rehospitalization_model = pickle.load(f)
    return rehospitalization_model

def load_encoder():
    config = load_config()
    project_root = Path(config['project_path'])
    encoder_path = project_root / config['models']['rehospitalization_encoders']
    with open(encoder_path, 'rb') as f:
        encoders = pickle.load(f)
    return encoders

def load_hybrid_model():
    config = load_config()
    project_root = Path(config['project_path'])
    model_path = project_root / config['models']['rehospitalization_hybrid']
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    return model

class Simulator:
    def __init__(self, max_beds=None, cna_hours_per_shift=None, referral_rate=None, expected_care=None):
        cfg = load_config()
        sim_cfg = cfg.get('simulator', {})
        project_root = Path(cfg.get("project_path", Path(__file__).parent.parent.parent))
        # attempt to obtain wage rates from wages section (state-based). returns None if not enabled.
        wage_rates = None
        try:
            wage_rates = _get_wage_rates_from_config(cfg, project_root)
        except Exception as e:
            # if user explicitly set set_wages_based_on_state true but configured incorrectly, fail fast
            raise RuntimeError(f"Invalid wages configuration: {e}") from e

        def _require(arg, section, key, section_name):
            if arg is not None:
                return arg
            if section and key in section:
                return section[key]
            raise RuntimeError(
                f"Missing required parameter '{key}' in {section_name} config and not provided as argument. "
                "Provide it as a constructor argument or add it to config/config.yaml."
            )

        # compact spec-driven loading + type conversion with clear errors
        specs = [
            ('max_beds', max_beds, sim_cfg, 'max_beds', 'simulator', int),
            ('cna_hours', cna_hours_per_shift, sim_cfg, 'initial_cna_hours', 'simulator', list),
            ('referral_rate', referral_rate, sim_cfg, 'referral_rate', 'simulator', int),
            ('expected_care', expected_care, sim_cfg, 'expected_care', 'simulator', float),
        ]

        for attr, arg_val, section, key, section_name, conv in specs:
            raw = _require(arg_val, section, key, section_name)
            try:
                value = conv(raw) if conv is not None else raw
            except Exception as e:
                raise RuntimeError(f"Invalid value for '{key}' in {section_name}: {e}") from e
            setattr(self, attr, value)

        self.encoders = load_encoder()
        self.hybrid_model = load_hybrid_model()  # alternatively use load_pure_model()

        self.patients = []
        self.time_step = 0
        self.history = []
        self.daily_revenue = 0.0
        self.daily_rehospitalizations = 0
        self.daily_staffing_cost = 0.0
        self.sampler = DataSampler()
        self.reimbursement_stats = self._calculate_reimbursement_stats()

        ft = _require(None, sim_cfg, 'full_time', 'simulator')
        prn = _require(None, sim_cfg, 'prn', 'simulator')
        agency = _require(None, sim_cfg, 'agency', 'simulator')

        # ensure sub-keys exist
        for name, pool in (('full_time', ft), ('prn', prn), ('agency', agency)):
            # cost_per_hour may be injected from wage_rates; ensure 'total' and 'hours_per_shift' exist
            for k in ('total', 'hours_per_shift'):
                if k not in pool:
                    raise RuntimeError(f"Missing '{k}' in simulator.{name} config; add it to config.yaml")
                
         # determine cost_per_hour: wage_rates override simulator.*.cost_per_hour when enabled
        def _cost(pool_name: str, pool_cfg: dict) -> float:
            if wage_rates:
                key = "full_time" if pool_name == "full_time" else pool_name
                return float(wage_rates[key])
            if 'cost_per_hour' not in pool_cfg:
                raise RuntimeError(f"Missing 'cost_per_hour' in simulator.{pool_name} config; add it to config.yaml or enable wages.set_wages_based_on_state")
            return float(pool_cfg['cost_per_hour'])

        self.full_time_cnas = {
            'total': int(ft['total']),
            'cost_per_hour': _cost('full_time', ft),
            'hours_per_shift': float(ft['hours_per_shift']),
            'scheduled': [0, 0, 0]
        }
        self.prn_cnas = {
            'total': int(prn['total']),
            'cost_per_hour': _cost('prn', prn),
            'hours_per_shift': float(prn['hours_per_shift']),
            'scheduled': [0, 0, 0]
        }
        self.agency_cnas = {
            'total': int(agency['total']),
            'cost_per_hour': _cost('agency', agency),
            'hours_per_shift': float(agency['hours_per_shift']),
            'scheduled': [0, 0, 0]
        }

        print(self.full_time_cnas['cost_per_hour'])
        print(self.prn_cnas['cost_per_hour'])
        print(self.agency_cnas['cost_per_hour'])

        # initialize referrals using configured referral_rate
        self.current_referrals = [Patient() for _ in range(int(self.referral_rate))]
        # self.current_referrals = [Patient() for _ in range(np.random.poisson(self.referral_rate))]

    def _calculate_reimbursement_stats(self):
        try:
            referral_df = self.sampler.data
            stats = {
                'mean': float(referral_df['base_reimbursement'].mean()),
                'max': float(referral_df['base_reimbursement'].max()),
                'min': float(referral_df['base_reimbursement'].min()),
                'percentile_25': float(referral_df['base_reimbursement'].quantile(0.25)),
                'percentile_50': float(referral_df['base_reimbursement'].quantile(0.5)),
                'percentile_75': float(referral_df['base_reimbursement'].quantile(0.75)),
                'percentile_90': float(referral_df['base_reimbursement'].quantile(0.9)),
                'std': float(referral_df['base_reimbursement'].std())
            }
            print(f"Successfully calculated reimbursement statistics from DataSampler!")
            return stats
                
        except Exception as e:
            print(f"Error calculating reimbursement statistics: {e}")
            raise
        
    def calculate_max_nursing_fee(self):
        ft_cost = self.full_time_cnas["total"] * self.full_time_cnas["cost_per_hour"] * self.full_time_cnas["hours_per_shift"]
        prn_cost = self.prn_cnas["total"] * self.prn_cnas["cost_per_hour"] * self.prn_cnas["hours_per_shift"]
        agency_cost = self.agency_cnas["total"] * self.agency_cnas["cost_per_hour"] * self.agency_cnas["hours_per_shift"]
        total_cost = ft_cost + prn_cost + agency_cost

        return total_cost
    
    def step(self, actions):
        self.daily_revenue = 0.0
        self.daily_rehospitalizations = 0
        self.daily_staffing_cost = 0.0

        # reset PRN and agency CNAs to zero at the beginning of each day
        # note that full-time CNAs change are temporally consistent
        self.prn_cnas['scheduled'] = [0, 0, 0]
        self.agency_cnas['scheduled'] = [0, 0, 0]

        # unpack actions
        accept_referrals = actions.get("accept_referrals", [])
        staffing_changes = actions.get("staffing_changes", {})

        # apply staffing changes
        self._update_staffing(staffing_changes)

        # process referrals and update patients in the facility
        self._process_referrals(accept_referrals)
        self._update_patients()

        # advance timestep
        self.time_step += 1

        self.current_referrals = [Patient() for _ in range(int(self.referral_rate))] # consistent number of referrals per day
        # self.current_referrals = [Patient() for _ in range(np.random.poisson(self.referral_rate))]

        return self.get_state()

    def get_state(self):

        # facility information
        state = {
            "current_occupancy": len(self.patients),
            "patients": [],
            "cna_hours": self.cna_hours,
            "staffing_details": {
                "full_time": self.full_time_cnas['scheduled'],
                "prn": self.prn_cnas['scheduled'],
                "agency": self.agency_cnas['scheduled']
            },
            "daily_staffing_cost": self.daily_staffing_cost,
            "time_step": self.time_step,
            "referrals": []
        }

        # patient information
        for p in self.patients:
            latest_risk = 0.0
            try:
                if hasattr(p, "_rehospitalization_risk") and p._rehospitalization_risk:
                    latest_risk = float(p._rehospitalization_risk[-1])
                else:
                    patient_data = p.get_patient_information()
                    try:
                        latest_risk = float(self._should_readmit_hybrid(patient_data))
                    except Exception:
                        latest_risk = float(self._should_readmit(patient_data))
            except Exception:
                latest_risk = 0.0

            state["patients"].append({
                "length_of_stay": p.get_length_of_stay(),
                "daily_reimbursement": p.get_base_reimbursement_amount(),
                "rehospitalization_risk": latest_risk
            })

        # referral information
        for ref in getattr(self, 'current_referrals', []):
            initial_risk = 0.0
            try:
                ref_data = ref.get_patient_information()
                ref_data = self._encode_categorical_features(ref_data)
                try:
                    initial_risk = float(self._should_readmit_hybrid(ref_data))
                except Exception:
                    initial_risk = float(self._should_readmit(ref_data))
            except Exception:
                initial_risk = 0.0

            state["referrals"].append({
                "expected_reimbursement": ref.get_base_reimbursement_amount(),
                "age": ref.get_age(),
                "length_of_stay": ref.get_length_of_stay(),
                "initial_risk": initial_risk
            })

        return state
        
    def _update_staffing(self, staffing_changes):
        # update staffing levels based on absolute values while enforcing pool constraints
        self.daily_staffing_cost = 0.0
        
        # handle full-time CNAs
        staff_pool = self.full_time_cnas
        changes = staffing_changes.get('full_time', [0, 0, 0])
        
        # calculate new staffing levels for full-time CNAs
        new_staff_levels = [
            max(0, staff_pool['scheduled'][shift] + changes[shift])
            for shift in range(3)
        ]
        
        # if total exceeds pool, scale back proportionally
        total_requested = sum(new_staff_levels)
        if total_requested > staff_pool['total']:
            scaling_factor = staff_pool['total'] / total_requested
            new_staff_levels = [
                int(level * scaling_factor)
                for level in new_staff_levels
            ]
            # distribute any remaining staff based on original proportions
            remaining = staff_pool['total'] - sum(new_staff_levels)
            while remaining > 0:
                for i in range(3):
                    if remaining > 0 and new_staff_levels[i] < total_requested * scaling_factor:
                        new_staff_levels[i] += 1
                        remaining -= 1
        
        # update scheduled full-time staff
        for shift in range(3):
            staff_pool['scheduled'][shift] = new_staff_levels[shift]
            shift_cost = (new_staff_levels[shift] * 
                        staff_pool['hours_per_shift'] * 
                        staff_pool['cost_per_hour'])
            self.daily_staffing_cost += shift_cost
        
        # handle PRN and agency CNAs
        for staff_type in ['prn', 'agency']:
            staff_pool = getattr(self, f'{staff_type}_cnas')
            staffing_levels = staffing_changes.get(staff_type, [0, 0, 0])
            
            new_staff_levels = [
                min(level, staff_pool['total'])  # cap at maximum available
                for level in staffing_levels
            ]
            
            # if total exceeds pool, scale back proportionally
            total_requested = sum(new_staff_levels)
            if total_requested > staff_pool['total']:
                scaling_factor = staff_pool['total'] / total_requested
                new_staff_levels = [
                    int(level * scaling_factor)
                    for level in new_staff_levels
                ]
                # distribute any remaining staff
                remaining = staff_pool['total'] - sum(new_staff_levels)
                while remaining > 0:
                    for i in range(3):
                        if remaining > 0 and new_staff_levels[i] < staffing_levels[i] * scaling_factor:
                            new_staff_levels[i] += 1
                            remaining -= 1
            
            # update scheduled PRN/agency staff
            for shift in range(3):
                staff_pool['scheduled'][shift] = new_staff_levels[shift]
                shift_cost = (new_staff_levels[shift] * 
                            staff_pool['hours_per_shift'] * 
                            staff_pool['cost_per_hour'])
                self.daily_staffing_cost += shift_cost

        # calculate total hours per shift after changes
        self.cna_hours = self._calculate_total_hours()

    def _calculate_total_hours(self):
        # calculate total CNA hours per shift across all staff types
        total_hours = [0, 0, 0]
        
        for staff_type in ['full_time', 'prn', 'agency']:
            staff_pool = getattr(self, f'{staff_type}_cnas')
            for shift in range(3):
                total_hours[shift] += (staff_pool['scheduled'][shift] * 
                                     staff_pool['hours_per_shift'])
        
        return total_hours

    def _should_readmit(self, patient_data):
        # determine whether a patient should be readmitted using loaded pre-trained model

        features = ['lengthOfStay', 'meanHours', 'revenue', 'age', 'gender']
        patient_df = pd.DataFrame([patient_data])
        for col in features:
            if col not in patient_df:
                patient_df[col] = -1
        prediction = self.pure_model.predict_proba(patient_df[features])[0]
        
        return prediction[1]
    
    def _should_readmit_hybrid(self, patient_data):
        prediction = self.hybrid_model.predict_proba(patient_data)[0]

        return prediction[1]

    def _update_patients(self):
        current_occupancy = len(self.patients)
        expected_care = self.expected_care

        # case with no patients or zero expected care
        if current_occupancy == 0 or expected_care == 0:
            # default values
            nursing_hours_per_shift = np.array([0, 0, 0])
            mean_nursing_hours_per_day = 0
            staffing_modifier = 1.0
        else:
            # calculate nursing hours per patient per shift
            nursing_hours_per_shift = np.array(self.cna_hours) / current_occupancy
            mean_nursing_hours_per_day = sum(nursing_hours_per_shift)
            staffing_ratio = mean_nursing_hours_per_day / max(expected_care, 1e-10)
            staffing_modifier = max(1.0, 1.0 / max(staffing_ratio, 1e-10))
        
        patients_to_remove = []
        
        # process each current patient
        for patient in self.patients:
            patient._day_in_stay += 1
            self.daily_revenue += patient.get_reimbursement_on_given_day(patient._day_in_stay)
            patient.update_nursing_hours(nursing_hours_per_shift)
            patient_data = self._encode_categorical_features(patient.get_patient_information())
            
            # calculate a weighted impact of understaffed shifts
            # define expected hours per shift (could be customized based on shift importance)
            expected_per_shift = expected_care / 3
            
            # calculate understaffing penalty for each shift
            shift_penalties = []
            for shift_hours in nursing_hours_per_shift:
                if shift_hours < expected_per_shift:
                    # penalty increases exponentially as staffing decreases
                    penalty = ((expected_per_shift - shift_hours) / expected_per_shift) ** 2
                    shift_penalties.append(penalty)
                else:
                    shift_penalties.append(0)
            
            # use the worst understaffed shift (weakest link)
            worst_shift_penalty = max(shift_penalties)

            base_risk = self._should_readmit_hybrid(patient_data)
            staffing_adjusted_risk = base_risk * staffing_modifier
            
            # apply shift-specific penalty
            final_risk = staffing_adjusted_risk * (1.0 + worst_shift_penalty)

            rehospitalization_risk = min(1.0, final_risk)
            patient._rehospitalization_risk.append(rehospitalization_risk)

            cfg = load_config()
            sim_cfg = cfg.get('simulator', {})

            if 'rehospitalization_threshold' not in sim_cfg:
                raise RuntimeError("Missing 'rehospitalization_threshold' in config/config.yaml")

            threshold = float(sim_cfg['rehospitalization_threshold'])
            sigma = float(sim_cfg.get('rehospitalization_randomness_sigma', 0.0))
            removal_prob = float(sim_cfg.get('rehospitalization_removal_prob', 1.0))

            # add Gaussian noise and clip to [0,1]
            noisy_risk = float(np.clip(rehospitalization_risk + (np.random.normal(0.0, sigma) if sigma > 0.0 else 0.0), 0.0, 1.0))

            # probabilistic removal
            if noisy_risk > threshold and random.random() < removal_prob:
                patients_to_remove.append(patient)

        # remove rehospitalized patients
        for patient in patients_to_remove:
            self.patients.remove(patient)
            self.daily_rehospitalizations += 1
            

    def _process_referrals(self, accept_referrals):
        for i, accept in enumerate(accept_referrals):
            if accept and len(self.patients) < self.max_beds and i < len(self.current_referrals):
                self.patients.append(self.current_referrals[i])
        
        # clear current referrals post-processing
        self.current_referrals = []
    
    def _encode_categorical_features(self, patient_data):
        categorical_features = ['PT_OT', 'SLP', 'NPG', 'NTA', 'gender', 'ICDCode']
        
        for feature in categorical_features:
            if feature in patient_data and feature in self.encoders:
                encoder = self.encoders[feature]
                value = str(patient_data[feature])
                if value in encoder.classes_:
                    patient_data[feature] = encoder.transform([value])[0]
                else:
                    patient_data[feature] = -1

        return patient_data
    
    def reset(self):
        self.patients = []
        self.time_step = 0
        self.history = []
        self.daily_revenue = 0.0
        self.daily_rehospitalizations = 0
        self.daily_staffing_cost = 0.0

        for staff_type in ['full_time', 'prn', 'agency']:
            staff_pool = getattr(self, f'{staff_type}_cnas')
            staff_pool['scheduled'] = [0, 0, 0]
        
        self.cna_hours = [0, 0, 0]
        self.current_referrals = [Patient() for _ in range(int(self.referral_rate))]
    