# Notebook Integration Guide

## 📓 Converting Your Existing Notebooks to the New Structure

Your existing notebooks (`MELdatagenscript_EL.ipynb`) contain data generation and exploration code. Here's how to integrate them:

### Option 1: Keep Notebooks for Exploration (Recommended)

1. **Copy notebooks to `notebooks/` directory**
   ```bash
   cp MELdatagenscript_EL.ipynb notebooks/
   ```

2. **Use for data generation & EDA only**
   - Run data generation cells
   - Export results to `data/raw/`

3. **Use backend scripts for training**
   - Keeps separation of concerns
   - Notebooks = exploration, Backend = production

### Option 2: Integrate Notebook Code into Backend

If you want everything in Python scripts:

1. **Data Generation Script**
   - Copy Cell 1 (imports)
   - Copy cells with data generation logic
   - Save to `backend/training/generate_data.py`
   - Add file path handling using `backend/utils/paths.py`

2. **Exploration Code**
   - Move EDA code to separate script
   - Use for documentation purposes

---

## 🔄 Converting Cell 32 (Material Training) - ALREADY DONE ✅

Your Cell 32 had this issue:
```python
# BROKEN in Jupyter
script_dir = os.path.dirname(os.path.abspath(__file__))
```

**This is already fixed in:** `backend/training/train_materials.py`

The fixed version uses:
```python
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)
```

---

## 📊 Data Generation Integration

### Steps:

1. **Copy data generation cells from your notebook**

2. **Create:** `backend/training/generate_data.py`
   ```python
   import sys
   import os
   from pathlib import Path
   
   # Use project paths
   project_root = Path(__file__).parent.parent.parent
   sys.path.insert(0, str(project_root))
   
   from backend.utils import get_data_paths
   
   # Your data generation code here
   output_path = get_data_paths()['raw'] / 'train_materials_final.csv'
   df.to_csv(output_path)
   ```

3. **Run to generate data:**
   ```bash
   python backend/training/generate_data.py
   ```

4. **Run training scripts:**
   ```bash
   python backend/training/train_materials.py
   ```

---

## 🔗 Path Handling in Notebooks

### Before (Broken):
```python
OUTPUT_FILE = "train_materials_final.csv"  # Relative to notebook location
```

### After (Fixed):
```python
from backend.utils import get_data_paths

data_paths = get_data_paths()
output_file = data_paths['raw'] / 'train_materials_final.csv'
df.to_csv(output_file)
```

---

## 📁 Where to Place Your Files

```
notebooks/
├── MELdatagenscript_EL.ipynb      # Original notebook (for reference)
├── 01_data_generation.ipynb       # For experimentation
├── 02_exploratory_analysis.ipynb  # For EDA
└── README.md                       # Notes
```

---

## ✨ Best Practices

### ✅ DO:
- Use notebooks for exploration and visualization
- Export processed data to `data/` folders
- Document findings in markdown cells
- Use version control for .ipynb files

### ❌ DON'T:
- Train production models in notebooks
- Hardcode paths in notebooks
- Use `__file__` in Jupyter/Colab cells
- Store notebooks in production backend

---

## 🚀 Workflow

### Development Workflow:
1. 📓 Explore in notebook (experiments, prototyping)
2. 💾 Generate data (save to `data/raw/`)
3. 📝 Convert working code to `backend/` scripts
4. 🧪 Test scripts with `python backend/training/script.py`
5. 🎯 Integrate to frontend via `backend/utils/`

### Production Workflow:
```
User Input → Streamlit Frontend → Backend Utils → Trained Models → Predictions
```

---

## 📦 Required Files in data/raw/

After running your notebook, ensure these files exist:
- ✅ `train_materials_final.csv`
- ✅ `train_labour_final.csv`
- ✅ `train_risk_final.csv`

**Check with:**
```bash
ls data/raw/
```

---

## 🎯 Quick Integration Checklist

- [ ] Copy `MELdatagenscript_EL.ipynb` to `notebooks/`
- [ ] Run data generation (generate CSV files)
- [ ] Place CSV files in `data/raw/`
- [ ] Run `python backend/training/train_materials.py`
- [ ] Run `streamlit run frontend/app.py`
- [ ] Test material predictor in frontend
- [ ] Repeat for labour and risk models

---

## 🔍 Verifying Integration

```bash
# Check if all files are in place
echo "=== Checking Data Files ==="
ls -la data/raw/

echo "=== Checking Models ==="
ls -la models_saved/

echo "=== Check Training Scripts ==="
python backend/training/train_materials.py
```

---

**Everything is ready! Start with QUICKSTART.md next.** 🚀
