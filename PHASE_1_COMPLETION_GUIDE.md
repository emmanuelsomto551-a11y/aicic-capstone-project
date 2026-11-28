# Phase 1 completion pack — apply to your existing project

This pack adds the inspection script, notebook and data provenance note. It does not include or replace your generated CSV files.

## 1. Apply the warning correction

Open your existing `src/data/generate_datasets.py`. Find the operating-day filter that currently contains:

```python
if date.dayofweek != 6
```

Change it to:

```python
if date.day_of_week != 6
```

This removes the Pandas deprecation warning. It does not change the intended Sunday exclusion. Save the file. You do not need to regenerate the CSVs solely because of this warning.

## 2. Copy the supplied files into your project

Copy these folders/files from this pack into the root of your existing `CAPSTONE PROJECT` folder, preserving their folder structure:
- `src/data/inspect_datasets.py`
- `notebooks/Phase_1_Data_Sourcing_Simulation_Inspection.ipynb`
- `data/README.md`

Do not delete your existing `data/raw` CSV files or your generator.

## 3. Install notebook/plotting dependencies if needed

In the activated `.venv` terminal:

```powershell
python -m pip install pandas numpy matplotlib jupyter ipykernel
```

Faker is only needed when regenerating data; your generator already ran successfully.

## 4. Run the inspection script

From the project root:

```powershell
python src/data/inspect_datasets.py
```

It prints the full inspections and writes:
- `reports/phase1/phase1_validation_checks.csv`
- `reports/phase1/phase1_summary.json`

Review every failed check. Do not simply ignore failures.

## 5. Open and run the notebook

From the project root:

```powershell
jupyter notebook
```

Open `notebooks/Phase_1_Data_Sourcing_Simulation_Inspection.ipynb`, then choose **Run All**. If the notebook asks for a kernel, select the Python kernel belonging to this project's `.venv`.

The notebook loads all three raw CSVs, inspects them, runs integrity checks and creates exploratory charts. It does not clean or overwrite the raw data.

## 6. Finish the written findings

In the notebook's final Markdown section, write the actual findings from your outputs. Include the observed missing-value counts, duplicate counts, validation failures (if any), and patterns shown by your charts. Do not claim synthetic patterns are real AICIC operational facts.

## 7. Save a Git checkpoint

After verifying the script and notebook:

```powershell
git status
git add src/data/generate_datasets.py src/data/inspect_datasets.py notebooks/Phase_1_Data_Sourcing_Simulation_Inspection.ipynb data/README.md reports/phase1
git commit -m "Complete Phase 1 data inspection and documentation"
```

If Git reports that a path does not exist, check your folder names and add only the files that were created. Do not commit `.venv/`.

## Phase 1 boundary

This completes sourcing/simulation/inspection and EDA. Cleaning, merging transactions with inventory, discrepancy feature engineering and model training are Phase 2 or later.
