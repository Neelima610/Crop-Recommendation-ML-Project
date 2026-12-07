# Crop Recommendation System using Machine Learning

An end-to-end machine-learning project that predicts a suitable crop label from soil nutrient and weather measurements. The project includes a Jupyter Notebook for data analysis and model training, plus a Streamlit web application for interactive predictions.

> **Disclaimer:** This is an educational machine-learning demonstration, not agronomic advice. Predictions reflect patterns in the selected dataset and must be validated with local soil tests and qualified agricultural professionals before making farming decisions.

## Project overview

**Problem type:** Supervised, multi-class classification

**Input features:**
- Nitrogen (N)
- Phosphorus (P)
- Potassium (K)
- Temperature
- Relative humidity
- Soil pH
- Rainfall

**Target:** Crop label

**Algorithms compared:**
- Random Forest
- Extra Trees
- Gradient Boosting

The notebook compares models using 5-fold cross-validation, selects the model with the best mean cross-validation accuracy, and evaluates it on a held-out test set using accuracy, precision, recall, F1-score and a confusion matrix.

## Dataset

This project uses the [Crop Recommendation Dataset on Kaggle](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset).

1. Open the Kaggle dataset page.
2. Download `Crop_recommendation.csv`.
3. Place the CSV file in the project root folder, beside `app.py`.

The dataset is not included in this GitHub repository. Please review and follow the dataset's Kaggle license and usage terms.

If the CSV is stored elsewhere on your computer, update `DATA_PATH` in the notebook. For example, the Windows path below can be used as a raw string:

```python
DATA_PATH = Path(r"V:\ML\Project\Crop_Prediction_Project \Crop_recommendation.csv")
```

For the repository's default folder layout, keep this line:

```python
DATA_PATH = Path("../Crop_recommendation.csv")
```

## Repository structure

```text
Crop_Recommendation_GitHub_Project/
│
├── app.py
├── requirements.txt
├── README.md
├── LICENSE
├── .gitignore
│
├── notebooks/
│   └── Crop_Recommendation_ML_Project.ipynb
│
├── models/
│   └── (model files are generated after running the notebook)
│
└── data/
    └── (optional local data folder; ignored by Git)
```

## Setup and run

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/Crop-Recommendation-ML-Project.git
cd Crop-Recommendation-ML-Project
```

### 2. Create and activate a virtual environment (recommended)

**Windows:**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the Kaggle dataset

Download `Crop_recommendation.csv` from the Kaggle link above and place it in the repository root. Make sure the `DATA_PATH` in the notebook points to the correct location.

### 5. Train the model

Open the notebook from the `notebooks` folder so its relative dataset and model paths work as written:

```bash
cd notebooks
jupyter notebook
```

Open `Crop_Recommendation_ML_Project.ipynb` and run all cells from top to bottom. The notebook saves the trained model and metadata in the repository's `models/` directory.

### 6. Launch the Streamlit application

From the repository root, run:

```bash
streamlit run app.py
```

Streamlit will display a local URL in the terminal. Open that URL in your browser.

## GitHub: push this project

Create an empty repository on GitHub named `Crop-Recommendation-ML-Project`. Do not initialize it with a README or license because those files are already in this project folder.

Open a terminal in the project root and run:

```bash
git init
git add .
git commit -m "Initial commit: crop recommendation ML project"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/Crop-Recommendation-ML-Project.git
git push -u origin main
```

Replace `YOUR-USERNAME` with your GitHub username.

### Future updates

After changing files, use:

```bash
git add .
git commit -m "Update crop recommendation project"
git push
```

## Interview explanation

“I built a crop recommendation system as a supervised multi-class classification project. I used a Kaggle dataset containing N, P, K, temperature, humidity, soil pH and rainfall. I explored and cleaned the data, split it into training and testing sets, and compared Random Forest, Extra Trees and Gradient Boosting using cross-validation. I evaluated the selected model using accuracy, precision, recall, F1-score and a confusion matrix. Finally, I saved the model and integrated it with Streamlit so users can enter measurements and receive a crop prediction.”

## Limitations and future improvements

- Dataset patterns may not represent every region, season, soil type or crop variety.
- The model does not directly predict yield, profitability, pest risk or water requirements.
- Validate with geographically diverse field data and independent seasonal data.
- Add monitoring and retraining when new verified data becomes available.
- Consider regional soil-testing standards and agronomist feedback.

## License

The source code in this repository is released under the MIT License. The Kaggle dataset is separate and remains subject to its own license and terms.
