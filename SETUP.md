# Setup

These steps install everything needed to run `Final.ipynb` from scratch. They were tested on macOS with Python 3.12 and an Apple-silicon GPU (MPS).

## 1. Requirements

- Python 3.10 or newer (tested with 3.12)
- About 3 GB of free disk space (about 100 MB for the dataset, about 500 MB for the saved models, the rest for PyTorch)
- Recommended: a GPU.

## 2. Get the code

```bash
git clone https://github.com/GhastlyCow/CS372FinalProject.git
cd CS372FinalProject
```

## 3. Create a virtual environment and install the packages

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```


## 4. Download the EuroSAT dataset

The notebook expects the RGB version of EuroSAT in `data/2750/`, with one folder per class (`AnnualCrop`, `Forest`, …, `SeaLake`). torchvision can download it for you. Run this from inside the `CS372FinalProject` folder:

```bash
python -c "from torchvision.datasets import EuroSAT; EuroSAT(root='data', download=True)"
mv data/eurosat/2750 data/2750
rm -rf data/eurosat
```

Check that it worked:

```bash
ls data/2750                 # should list 10 class folders
find data/2750 -name "*.jpg" | wc -l   # should print 27000
```

## 5. Run the notebook

```bash
jupyter notebook Final.ipynb
```

Then choose **Kernel → Restart & Run All**.

- The first time, every model is trained, and each one is saved to `results/<name>.pt` together with its training curves and predictions.
- After that, any model that already has a file in `results/` is loaded instead of trained again, so a second full run takes only a few minutes.
- To retrain one model, delete its file in `results/`.

