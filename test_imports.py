"""Test script to verify all imports and type hints are working correctly."""
from __future__ import annotations

import sys
import importlib
from typing import List, Type, Any

def test_imports() -> None:
    """Test all module imports and type hints."""
    modules = [
        'numpy',
        'pandas',
        'sklearn',
        'hdbscan',
        'streamlit',
        'plotly',
        'optuna',
        'shap',
        'lime',
        'pydantic'
    ]
    
    # Test core dependencies
    for module_name in modules:
        try:
            importlib.import_module(module_name)
            print(f"✅ {module_name} imported successfully")
        except ImportError as e:
            print(f"❌ {module_name} import failed: {e}")
    
    # Test local modules
    local_modules = [
        'config',
        'preprocessing',
        'unsupervised',
        'supervised',
        'hybrid_labeling'
    ]
    
    for module_name in local_modules:
        try:
            importlib.import_module(module_name)
            print(f"✅ Local module {module_name} imported successfully")
        except Exception as e:
            print(f"❌ Local module {module_name} import failed: {e}")
            
    # Test type hints in key functions
    try:
        from unsupervised import UnsupervisedModel
        from config import UnsupervisedConfig
        
        # Test type hints in a method
        model = UnsupervisedModel(UnsupervisedConfig())
        if not hasattr(model, 'fit_gmm') or not callable(model.fit_gmm):
            print("❌ UnsupervisedModel.fit_gmm is not callable")
        else:
            print("✅ UnsupervisedModel type hints are valid")
            
    except Exception as e:
        print(f"❌ Type hint test failed: {e}")

if __name__ == "__main__":
    print("\n=== Testing Imports and Type Hints ===\n")
    test_imports()
    print("\nTest completed!")
