# AgroCare AI

A Streamlit web application for AI-based predictions using a trained `model.pkl`.

## How it works

1. Run the Streamlit app.
2. Upload a leaf image for prediction.
3. The app loads `model.pkl` from the project root.
4. A prediction is displayed instantly.

## Run locally

1. Create a Python virtual environment.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the app:
   ```bash
   streamlit run app.py
   ```
4. Open the local Streamlit URL shown in the terminal.

## Portable Use (USB / External Drive)

This project can run from a pen drive, but the virtual environment does **not** travel across machines.
On each new system:

1. Ensure Python 3.10+ is installed.
2. Run the helper script from the project root:
   - Windows: `run_app.bat`
   - Mac/Linux: `./run_app.sh`

The script will create a local `.venv`, install dependencies, and launch Streamlit.

## Training a model (optional)

Train a higher-accuracy CNN (recommended) using the current folder structure:

```bash
python train.py --train-dir "Train/Train" --val-dir "Validation/Validation" --preset cnn --image-size 160 --epochs 12 --fine-tune --output model.keras
```

This will save a `model.keras` model plus a `model_meta.json` file that includes:
- The trained model
- Class labels
- The image size used during training

## Notes

- `model.pkl` should be a scikit-learn-like model with a working `predict` method.
- If you create your own model, keep the input format consistent with the app.
