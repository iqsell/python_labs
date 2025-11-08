# Python for Data Analysis — Week 1

## 🎯 Goals
- Set up Python 3.11+ environment in VS Code
- Work with Jupyter notebooks (`.ipynb`)
- Learn project structure, `.gitignore`, and README best practices
- Load and explore real-world datasets (Titanic, World Bank)
- Practice reproducibility: requirements, Git commits

---

## 📂 Project Structure



week_1/
├─ data/ # input datasets (not committed, add manually)
├─ notebooks/ # Jupyter notebooks (e.g., intro.ipynb)
├─ reports/ # generated plots, models
├─ src/ # helper functions (optional, for later weeks)
├─ .gitignore
├─ requirements.txt
└─ README.md


---

## ⚙️ Setup
```bash
# Create and activate venv
python -m venv .venv
source .venv/bin/activate   # macOS/Linux
.venv\Scripts\activate      # Windows

# Install requirements
pip install -r requirements.txt