# LeafLab · Plant Disease Detector

LeafLab checks a photo of a tomato, potato or bell pepper leaf for visible signs of disease. It runs locally and includes a trained PyTorch model covering [15 crop and condition labels](artifacts/classes.txt), including healthy leaves.

Upload a photo in Streamlit to see a possible match, the model’s confidence and an estimate of leaf discoloration. If confidence is low or the image looks unfamiliar, LeafLab asks for another photo. Optional care advice comes from Qwen2.5 3B running locally through Ollama.

## Run LeafLab

Use Python 3.11 or 3.12. Open the folder containing `app.py` in VS Code and run the following in a terminal.

```shell
python -m venv .venv
```

Activate the environment in each terminal you use.

| Terminal | Command |
| --- | --- |
| Windows Command Prompt | `.venv\Scripts\activate.bat` |
| Windows PowerShell | `.\.venv\Scripts\Activate.ps1` |
| macOS or Linux | `source .venv/bin/activate` |

### 1. Install dependencies and start FastAPI

```shell
python -m pip install -r requirements.txt
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Keep this terminal open. The [health check](http://127.0.0.1:8000/health) should show `"ready": true` and 15 classes. If the model is missing, check that `artifacts/model.pt` exists and restart FastAPI.

### 2. Launch Streamlit

Open a second terminal, activate the same environment and run the following command.

```shell
python -m streamlit run app.py --server.address 127.0.0.1
```

Open [LeafLab](http://127.0.0.1:8501). Photograph one leaf in even daylight against a plain background. Upload a JPG, PNG or WebP up to 8 MB and 24 megapixels, then select **Check this leaf**.

### 3. Enable local care advice (optional)

Install and launch [Ollama](https://ollama.com/download). In a separate terminal, download the model once.

```shell
ollama pull qwen2.5:3b
```

Turn on **Include local Qwen care advice** in the app. FastAPI sends prediction details to local Ollama. The photo stays with the image classifier. If Qwen is unavailable, the app labels its fallback guidance. Uncertain predictions skip advice.

## Model performance

The CNN trained for 20 epochs on a split of 20,624 [PlantVillage images](https://www.kaggle.com/datasets/emmarex/plantdisease). The best validation checkpoint came from epoch 19.

| Test result | Value |
| --- | ---: |
| Accuracy across all 3,094 test images | 93.34% |
| Macro F1 | 0.925 |
| Images accepted after uncertainty checks | 2,797 of 3,094 |
| Accuracy on accepted images | 95.10% |

The model withheld predictions on 297 images. These results describe the PlantVillage test set. Performance on independent field photos remains unverified. Lighting and natural leaf color can affect the discoloration estimate, which measures visible color changes. Consult a local agricultural expert before choosing treatment.

[Model comparison](artifacts/comparison.csv) · [Training curves](artifacts/Accuracy.png) · [Experiment report](REPORT.md)

## API and testing

Use the [interactive API documentation](http://127.0.0.1:8000/docs) or submit a photo directly with care advice disabled.

```shell
curl -F "file=@leaf.jpg" "http://127.0.0.1:8000/predict?advice=false"
```

Run `python -m unittest -v` for smoke tests. To evaluate independent photos, add image paths and verified labels to `field.csv` using the exact names in `artifacts/classes.txt`. Run `python field.py` and inspect `field-results.csv`. Use `advice-review.csv` to record expert feedback on generated guidance.

## Retrain in Google Colab

The included model is ready to use. To reproduce the experiment or try different settings, follow these steps.

1. Upload [Train_LeafLab.ipynb](Train_LeafLab.ipynb) to [Google Colab](https://colab.research.google.com/).
2. Select **Runtime → Change runtime type → T4 GPU** or another available GPU.
3. Keep `LIMIT=0`, `EPOCHS=20` and `TRIALS=3` for the full run. Select **Runtime → Run all**.
4. The notebook downloads the dataset automatically. If prompted, upload the original Kaggle ZIP.
5. Download `LeafLab-results.zip`, back up your existing `artifacts` folder and extract the results into the project root. Restart FastAPI to load the new model.

For local training, run `python train.py path/to/archive.zip --epochs 20 --trials 3`. Training writes to `artifacts/`. The notebook embeds its own copies of the training scripts, so update those cells if you change the local code.
