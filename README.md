# AgroCare AI

A Streamlit web application for AI-based leaf disease prediction.

## How it works

1. Run the Streamlit app.
2. Upload a leaf image for prediction.
3. The app loads `model.onnx` from the project root when available.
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
pip install tensorflow tf2onnx
python train.py --train-dir "Train/Train" --val-dir "Validation/Validation" --preset cnn --image-size 160 --epochs 12 --fine-tune --output model.keras
```

This will save:
- `model.keras` for local training work
- `model.onnx` for Streamlit Cloud deployment
- `model_meta.json` with class labels and image size

The default app deployment only needs the packages in `requirements.txt`.

For the classic scikit-learn path, you can still train a smaller model:

```bash
python train.py --train-dir "Train/Train" --val-dir "Validation/Validation" --preset best --image-size 64 --output model.pkl
```

Artifacts include:
- The trained model
- Class labels
- The image size used during training

## Notes

- `model.onnx` is the preferred deployment format for Streamlit Cloud.
- `model.pkl` should be a scikit-learn-like model with a working `predict` method.
- If you create your own model, keep the input format consistent with the app.
