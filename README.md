# EBC Sentiment Explorer

Two-page Streamlit app for the submitted EBC unsupervised clustering assignment.

## 1. Export the real model
Open `Export_Streamlit_Model.ipynb` in Google Colab and run all cells. It reads the frozen `Results/submission_final/clustered_dataset.csv`, the independent human review, and the exact-key E5 cache from your existing Drive project. It reconstructs script-adjusted PCA and obtains within-cluster medoids from the saved assignments. It does **not** rerun collection, translation, clustering, or a sentiment classifier. If the E5 cache is missing, it must re-encode the comments. The notebook downloads `EBC_Streamlit_Data.zip`. Extract the `data/` directory into this project. The export reads the current annotation file and reports actual mapping metrics. It does not change the research dataset or annotations.

## 2. Run locally (Python 3.11 or 3.12 recommended)
```
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
The first comment analysis downloads the pretrained E5-base model. CPU and internet access are required; no API key. The dashboard itself does not load the embedding model.

## 3. Deploy
Put the project files, including the exported `data/model.npz`, `data/points.csv` and `data/metadata.json`, in a GitHub repository. At https://share.streamlit.io choose Create app, select the repository and branch, and set the main file to `app.py`. Use Python 3.11 or 3.12 if offered. E5-base may exceed a small hosting instance's memory; use a host with sufficient RAM if Community Cloud cannot run inference. Dependencies and live deployment have not been tested in this environment.

## 4. Method and limits
The plot shows all saved candidate rows and original cluster assignments. New comments use the same NFKC/URL/whitespace cleaning, E5 passage prefix, script offset, 100-component PCA and L2 normalization as the final notebook, then the nearest reconstructed medoid. The original medoid indices were not saved; reconstruction agreement is measured and displayed. The new point is projected into the same 2D PCA visualization; it does not update the trained clusters. No raw comments or personal identifiers are exported to the app. Input text is not saved in a database.

The default three-class demonstration maps the three clusters one-to-one to Positive, Negative and Neutral by maximizing agreement on a stratified human calibration half. It can force a weakly supported label and is explicitly exploratory. The alternate human-majority mapping may omit Neutral or include Unresolved. Held-out mapping accuracy is computed on the other half; ARI/NMI use all clear human annotations. This is not a validated sentiment classifier. The data are retrieved candidates, not fully verified relevant comments. Unrelated inputs also receive a cluster. No claim is made that new input accuracy equals the historical mapping accuracy.

Sources: final executed assignment notebook; https://huggingface.co/intfloat/multilingual-e5-base ; https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy .
