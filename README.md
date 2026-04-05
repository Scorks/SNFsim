<div style="display:flex;align-items:center;">
  <img src="assets/snfsim_logo_readme.png" alt="SNFsim logo" style="height:256px;">
</div>

![GitHub last commit](https://img.shields.io/github/last-commit/scorks/SNFsim)

**SNFsim**, the **S**killed **N**ursing **F**acility **Sim**ulator, uses real-world data to help capture the high-level processes occurring within SNFs in the United States at both the patient and facility level. The base version of SNFsim allows for both staffing decisions (split into three daily shifts) and referral decisions.

Referrals are sampled from `data/synthetic/synthetic_data_sdv.csv`, a synthetic dataset capturing distributions present in real-world data. Currently, **referral_rate** referrals are sampled at random at each timestep, but users can easily adjust sampling techniques in [/src/env/snfsim.py](/src/env/snfsim.py). Rehospitalization models can be trained and included in **models**. Alternatively, for access to a rehospitalization model trained on real-world data, contact me [@Scorks](https://github.com/Scorks). If users wish to provide their own rehospitalization model, put the model wrapper module at `src/env/hybrid_risk_model.py` and store a trained model artifact (.pkl) at the path configured in `config.yaml`. For the simplest implementation, export an object class that:
- Implements `predict_proba(X)`
  - Accepts a single patient (dict)
    - The dict should contain keys **lengthOfStay** (in days), **meanHours** (mean nursing hours per day), **revenue** (PDPM reimbursement), **age** (in years), and **gender**
    - Optionally, it can also include PT_OT, SLP, NPG, NTA, and ICD10Code
  - Accepts list of patient dicts, or a pandas df
  -  Returns an array of shape (n_samples, 2) with probabilities for classes 0 (no rehospitalization), and 1 (rehospitalization)
- Optionally `fit(X, y)` and `save(path)` / `load(path)` helpers for convenience.



The simulator is driven by `config/config.yaml`. Sample defaults are provided, but users may feel free to adjust as they see fit. Additionally, reward functions for each of the four reward components are defined in the **_calculate_occupancy_reward**, **_calculate_reimbursement_reward**, **_calculate_nursing_fee_reward**, and **_calculate_rehospitalization_reward** methods. These can be modified based on user needs, however must each be normalized between [-1, 1] to ensure effective learning after linear scalarization. Details regarding the current reward functions are discussed in the associated manuscript.

Rendering in the **snf_v0** Gymnasium environment is available, controlled by render.render_visualize (bool) and render.render_console (bool). A screenshot of render_visualize is shown below.

<p align="center">
  <img src="assets/sample_visualization.png" alt="Sample visualization of SNFsim render" style="max-width:50%;height:auto;border:1px solid #ddd;padding:4px;background:#fff;">
</p>

On a broad scope, the functionality of SNFsim can be visualized at [assets/simulator_flow_of_operations.png](assets/simulator_flow_of_operations.png).

Prior to running, create and activate a venv:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install packages:
```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

## Quickstart

Run the code below to execute the environment briefly. Ensure all requirements are installed and that a model able to predict rehospitalization has been included.

```python
from src.env.snf_v0 import SNFEnvironment
import numpy as np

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
            env.render(mode='human')   # set render_visualize in config.yaml to see visualization

            if terminated or truncated:
                break
    finally:
        env.close()
```

Note that Gymnasium's 'make()' API is also an option by registering the env and calling `gym.make(...)`. Direct instantiation is simpler for quick tests, however.
