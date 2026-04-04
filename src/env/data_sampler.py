import pandas as pd
import numpy as np
import yaml
import os
from pathlib import Path

def load_config():
    project_root = Path(__file__).parent.parent.parent
    config_path = project_root /'config'/'config.yaml'
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    return config

class DataSampler:
    def __init__(self):
        config = load_config()
        project_root = Path(config['project_path'])
        synthetic_path = project_root / config['data_paths']['synthetic']
        self.data = pd.read_csv(synthetic_path)
    
    def sample_patient(self):
        return self.data.sample(n=1).iloc[0]
    
    def sample_patients(self, n=1):
        return self.data.sample(n=n)
    
    def sample_patients_by_icd(self, icd_code, n=1):
        matching_patients = self.data[self.data['ICDCode'] == icd_code]
        if len(matching_patients) >= n:
            return matching_patients.sample(n=n)
        else:
            return matching_patients  # return all available if less than n