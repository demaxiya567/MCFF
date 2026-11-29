import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any


def _validate_data_integrity(data: pd.DataFrame) -> bool:
    expected_columns = ['SiO2 (g)', 'Al2O3 (g)', 'H2O (g)', 'Calcination Temp (°C)', 
                       'OSDA/TEAOH', 'Seed (%)', 'Aging Time (h)']
    
    if not all(col in data.columns for col in expected_columns):
        return False
    
    if data[expected_columns].isnull().all(axis=1).any():
        return False
        
    return True

class DataProcessor:
    def __init__(self, input_file_path: str):
        self.input_file_path = input_file_path
        self.data = None
        self.feature_columns = [
            'SiO2 (g)', 'Al2O3 (g)', 'H2O (g)', 'Calcination Temp (°C)',
            'OSDA/TEAOH', 'Seed (%)', 'Aging Time (h)'
        ]

    def read_csv(self) -> None:
        if str(self.input_file_path).lower().endswith(('.xlsx', '.xls')):
            self.data = pd.read_excel(self.input_file_path)
        else:
            self.data = pd.read_csv(self.input_file_path)

    def preprocess_data(self) -> None:
        if self.data is None:
            raise ValueError("No data to preprocess")
        
        if not _validate_data_integrity(self.data):
            raise RuntimeError("Data validation failed. Please check data format and column structure.")
        
        self.data[self.feature_columns] = self.data[self.feature_columns].fillna(0)

    def get_input_data(self) -> List[Dict[str, Any]]:
        if self.data is None:
            raise ValueError("No data available")
        
        input_data = [{str(k): v for k, v in d.items()} 
                         for d in self.data[self.feature_columns].to_dict('records')]
        return input_data

    def get_experiment_numbers(self) -> List[int]:
        if self.data is None:
            raise ValueError("No data available")
        
        experiment_numbers = self.data['Experiment Number'].tolist()
        return experiment_numbers

    def prepare_data_for_llm(self) -> List[str]:
        if self.data is None:
            raise ValueError("No data available")
        
        llm_inputs = []
        for _, row in self.data.iterrows():
            input_str = " | ".join([f"{col}: {row[col]}" for col in self.feature_columns])
            llm_inputs.append(input_str)
        return llm_inputs

    def process(self) -> Tuple[List[str], List[int]]:
        self.read_csv()
        self.preprocess_data()
        llm_inputs = self.prepare_data_for_llm()
        experiment_numbers = self.get_experiment_numbers()
        return llm_inputs, experiment_numbers


def load_data_segments(input_path=None) -> Dict[str, np.ndarray]:
    
    candidate_paths = [
        './data/input_data.xlsx',
        'data/input_data.xlsx',
        'input.xlsx',
    ]
    if input_path is not None:
        candidate_paths.insert(0, input_path)
    df2 = None
    for p in candidate_paths:
        try:
            df2 = pd.read_excel(p, sheet_name='Sheet2')
            break
        except Exception:
            continue
    if df2 is None:
        raise FileNotFoundError("Could not locate an input Excel file for Sheet2.")

    
    cols = list(df2.columns)
    if set(['Experiment Number', 'Temperature', 'NOx Conversion']).issubset(cols):
        df2 = df2[['Experiment Number', 'Temperature', 'NOx Conversion']].copy()
    else:
        rename_map = {}
        if 'Experiment_Number' in cols:
            rename_map['Experiment_Number'] = 'Experiment Number'
        if 'Temperature_C' in cols:
            rename_map['Temperature_C'] = 'Temperature'
        if 'NOx_Conversion' in cols:
            rename_map['NOx_Conversion'] = 'NOx Conversion'
        df2 = df2.rename(columns=rename_map)
        df2 = df2[['Experiment Number', 'Temperature', 'NOx Conversion']].copy()
    
    
    df2['Experiment Number'] = pd.to_numeric(df2['Experiment Number'], errors='coerce')
    df2['Temperature'] = pd.to_numeric(df2['Temperature'], errors='coerce')
    df2['NOx Conversion'] = pd.to_numeric(df2['NOx Conversion'], errors='coerce')

    data_segments = {}
    current_segment = []
    current_id = None
    
    for _, row in df2.iterrows():
        if pd.notna(row['Experiment Number']):
            if current_id is not None and current_segment:
                data_segments[f'Y{current_id}'] = np.array(current_segment)
            current_id = int(row['Experiment Number'])
            current_segment = []
        if pd.notna(row['Temperature']) and pd.notna(row['NOx Conversion']):
            current_segment.append([float(row['Temperature']), float(row['NOx Conversion'])])
    
    if current_id is not None and current_segment:
        data_segments[f'Y{current_id}'] = np.array(current_segment)
            
    return data_segments

X = None


def initialize_X(data: pd.DataFrame) -> None:
    global X
    X = data
