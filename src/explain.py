import shap
import numpy as np
import matplotlib.pyplot as plt

def get_explanation(model, sample_data, tokenizer):
    # SHAP expects a background distribution
    explainer = shap.GradientExplainer(model, sample_data[:50])
    shap_values = explainer.shap_values(sample_data[:1])
    
    # Generate a summary plot (simple version for CLI/Log)
    # In the app, we will use more interactive visuals
    return shap_values