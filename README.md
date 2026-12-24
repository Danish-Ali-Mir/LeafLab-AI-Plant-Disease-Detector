<<<<<<< HEAD
# LeafLab | Plant disease detector
Programming for AI · Aimal Khan

A local demonstration for tomato, potato and bell pepper. The included Colab checkpoint works immediately after installation. See REPORT.md for measured results and limitations.

## Run locally
Extract LeafLab.zip and open a terminal in the folder containing api.py. Use Python 3.11 or 3.12. Create a virtual environment with `python -m venv .venv`. Activate it in each terminal with `.venv\Scripts\activate.bat` in Windows Command Prompt, or `source .venv/bin/activate` on macOS/Linux.

1. Install dependencies with `python -m pip install -r requirements.txt`. For a smaller CPU installation on Windows/Linux, first run `python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`.
2. Install [Ollama](https://ollama.com/download), launch it and run `ollama pull qwen2.5:3b`. If no Ollama service is running, run `ollama serve` in another terminal. Check with `ollama list`. Use a current release with structured output support. No paid API or Qwen training is needed.
3. Start the API with `python -m uvicorn api:app --host 127.0.0.1 --port 8000`. Check http://127.0.0.1:8000/health and explore http://127.0.0.1:8000/docs.
4. In a second activated terminal run `python -m streamlit run app.py --server.address 127.0.0.1`. Visit http://127.0.0.1:8501. Use a JPG, PNG or WebP photo under 8 MB and 24 MP. Try one leaf on a plain background.
5. Toggle advice off for CNN-only mode. When enabled, the API sends prediction fields to local Ollama. It sends no photo to Qwen. A timeout or invalid response triggers clearly marked general guidance. An unsure response skips advice.

For a direct upload use `curl -F "file=@leaf.jpg" "http://127.0.0.1:8000/predict?advice=false"`. Run `python -m unittest -v` for smoke tests. Keep the demo local. Only install trusted model files.

## Train in Google Colab
1. Open https://colab.research.google.com and choose File → Upload notebook. Select Train_LeafLab.ipynb. It includes copies of train.py, experiments.py and leaf.py. No project upload or Drive mount is needed.
2. Choose Runtime → Change runtime type → T4 GPU (or another available GPU) → Save. Connect. Start with a fresh runtime for each run.
3. The first cell defaults to LIMIT=0 (all available images), EPOCHS=20 and TRIALS=3 per optimizer. For a short smoke test use 50, 2 and 0. To repeat the included run use 0, 20 and 3. Hardware can change results.
4. Select Runtime → Run all. The notebook downloads [PlantVillage on Kaggle](https://www.kaggle.com/datasets/emmarex/plantdisease). If prompted, download that original dataset ZIP yourself and upload it unchanged. Do not use a different folder layout.
5. Watch validation accuracy. After the main run, the notebook computes features, baselines and clustering, then starts the short optimizer trials. Leave the session connected. A disconnected runtime can lose files. The model with highest validation accuracy becomes the final checkpoint.
6. Save LeafLab-results.zip when prompted. If blocked, use Colab's Files panel under /content/leaflab. Back up your existing local artifacts folder, extract the new ZIP into LeafLab and check that LeafLab/artifacts/model.pt exists. Restart FastAPI to clear the cached model. The app needs only model.pt, not best.pt.
7. Inspect comparison.csv, training.csv, run.json, the per-model JSON and confusion CSV files, optimizer results and PNG plots. Use the new results when presenting a retrained model.

To train outside Colab run `python train.py path/to/archive.zip --epochs 20 --trials 3` in a fresh copy of the folder. This writes artifacts in the current folder. If editing the Python source, update the notebook's corresponding writefile cells too.

## Finish the independent evaluation
Collect 15–20 independently verified leaf photos outside PlantVillage. Include all three crops, different lighting and backgrounds. In field.csv add one row per photo such as `photos/leaf1.jpg,Potato___healthy`. Copy labels exactly from artifacts/classes.txt. Run `python field.py` to compare raw accuracy, then inspect field-results.csv for rejected cases. Keep field photos separate from tuning. Also try unfamiliar objects to characterize false acceptance.

Record a sample of generated advice in advice-review.csv. Compare each response with a trusted extension service or expert. Rate clarity and correctness separately from 1 (misleading or unclear) to 5 (accurate or clear). Note unsupported claims and review mistakes before demonstrating the app.
=======
# LeafLab-AI-Plant-Disease-Detector
artificial-intelligence machine-learning deep-learning plant-disease-detection cnn pytorch python fastapi streamlit ollama qwen computer-vision agriculture plantvillage neural-networks
>>>>>>> 770636c99cc5b1aed1ac91e8c4793d07e3f0a59e
