# AgroCare AI

A Streamlit web application for AI-based leaf disease prediction.

## How it works

1. Run the Streamlit app.
2. Upload a leaf image for prediction.
3. The app loads the first available model from the project root: `model.onnx`, `model.keras`, `model.h5`, `model.pkl`, or `model_full.pkl`.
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
pip install tensorflow
python train.py --train-dir "Train/Train" --val-dir "Validation/Validation" --preset cnn --image-size 160 --epochs 12 --fine-tune --output model.keras
```

This will save:
- `model.keras` for local training work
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

### Using a new dataset

`train.py` now auto-detects the number of classes from the training folder by default.
Your dataset should look like this:

```text
your-train-folder/
  class_1/
  class_2/
  class_3/
```

Optional validation data should use the same class folder names.

Examples:

```bash
python train.py --train-dir "MyTrain" --val-dir "MyVal" --preset best --output model.pkl
python train.py --train-dir "MyTrain" --val-dir "MyVal" --preset cnn --output model.keras
```

If you want to enforce a fixed class count, pass `--expected-classes`:

```bash
python train.py --train-dir "MyTrain" --val-dir "MyVal" --expected-classes 12 --preset best --output model.pkl
```

## Notes

- `model.onnx` is the preferred deployment format for Streamlit Cloud.
- `model.pkl` should be a scikit-learn-like model with a working `predict` method.
- `train.py` currently saves `.keras` for CNN models and `.pkl` for scikit-learn models.
- If you create your own model, keep the input format consistent with the app.
