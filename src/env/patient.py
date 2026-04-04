import numpy as np
import simple_icd_10_cm as cm
from PyPDPM import HIPPS as hipp
import statistics

from data_sampler import DataSampler

class Patient:
    unique_identifier = -1
    sampler = DataSampler()

    def __init__(self, acuity=None):
        Patient.unique_identifier += 1
        self.unique_identifier = Patient.unique_identifier

        while True:
            try:
                patient_information = Patient.sampler.sample_patient()

                self._day_in_stay = 0
                self._icd_code = patient_information['ICDCode']
                self._length_of_stay = patient_information['LengthOfStay']
                self._insurance = patient_information['AdmittingPayerTypeCode']
                self._pdpm = patient_information['Z0100A']
                self._gender = patient_information['Gender']
                self._age = patient_information['Age']
                self._nursing_hours_history = []
                self._mean_nursing_hours = 0.0
                self._rehospitalization_risk = []
                self._baseDollarAmount = patient_information['base_reimbursement']

                diagnosisParents = cm.get_ancestors(self._icd_code)

                break 

            except (ValueError, StopIteration, Exception):
                continue

        self._icd_code_description = cm.get_description(self._icd_code)

        self._icd_bin = diagnosisParents[-2]
        self._icd_bin_description = cm.get_description(self._icd_bin).rsplit(' ', 1)[0]

        self._icd_chapter = diagnosisParents[-1]
        self._icd_chapter_description = cm.get_description(self._icd_chapter).rsplit(' ', 1)[0]

    def get_patient_information(self):
        return {'lengthOfStay': self._day_in_stay,
                'meanHours': self._mean_nursing_hours,
                'revenue': self.get_base_reimbursement_amount(),
                'age': self._age,
                'gender': self._gender
                }
    
    def get_age(self):
        return self._age
    
    def get_icd_code(self):
        return self._icd_code
    
    def get_icd_bin(self):
        return self._icd_bin
    
    def get_icd_chapter(self):
        return self._icd_chapter

    def get_icd_code_description(self):
        return self._icd_code_description

    def get_icd_bin_description(self):
        return self._icd_bin_description

    def get_icd_chapter_description(self):
        return self._icd_chapter_description
    
    def get_length_of_stay(self):
        return self._length_of_stay
    
    def get_reimbursement_on_given_day(self, dayInStay : int) -> float:
        return self.get_safe_reimbursement(self._pdpm, dayInStay)
    
    def get_safe_reimbursement(self, pdpm_code, day_in_stay):
        try:
            return hipp.getReimbursementAmount(pdpm_code, day_in_stay)
        except:
            # return a default value if any error occurs
            return 500.0
        
    def get_base_reimbursement_amount(self):
        return self.get_reimbursement_on_given_day(dayInStay=1)
    def update_nursing_hours(self, nursing_hours):
        for shift in nursing_hours:
            self._nursing_hours_history.append(shift)
        self._mean_nursing_hours = statistics.mean(self._nursing_hours_history)

p1 = Patient()