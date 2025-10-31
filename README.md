# Credit Risk Predictor

A machine learning application that predicts loan default risk using applicant and loan features. Built with scikit-learn and deployed with Streamlit on Hugging Face Spaces.

## 🌐 Live Demo

**Try the app live:** [https://huggingface.co/spaces/firebow-in/credit-risk-predictor](https://huggingface.co/spaces/firebow-in/credit-risk-predictor)

## 📋 Table of Contents

- [Project Overview](#project-overview)
- [Features](#features)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Setup Instructions](#setup-instructions)
- [Training the Model](#training-the-model)
- [Running Locally](#running-locally)
- [Deploying to Hugging Face](#deploying-to-hugging-face)
- [Model Details](#model-details)
- [Usage](#usage)
- [Troubleshooting](#troubleshooting)

## 📊 Project Overview

This project implements a credit risk prediction system that:
- Accepts 10 input features about applicants and loans
- Preprocesses the data to match training pipeline
- Predicts default risk using a trained Logistic Regression model
- Displays risk level (LOW/HIGH) with probability scores

## ✨ Features

- **Clean, minimal UI** - User-friendly interface with organized input sections
- **Real-time predictions** - Instant risk assessment with probability scores
- **Optimal threshold** - Automatically uses best threshold from training
- **Probability metrics** - Shows default probability percentage
- **Responsive design** - Centered layout optimized for user experience

## 📁 Dataset

The model is trained on a credit risk dataset (`credit_risk_dataset.csv`) containing:
- **Target variable**: `loan_status` (0 = No Default, 1 = Default)
- **Features**: 10 raw input features including:
  - Personal information (age, income, employment length, home ownership)
  - Loan details (amount, interest rate, intent, grade)
  - Credit history (credit history length, past defaults)

## 📂 Project Structure

```
Banking-Project/
├── app.py                      # Streamlit application
├── train_knn.py                # Model training script
├── requirements.txt            # Python dependencies
├── credit_risk_dataset.csv     # Training dataset
├── credit-risk-EDA.ipynb        # Exploratory data analysis notebook
├── knn_model.joblib            # Trained model (generated after training)
├── scaler.joblib               # Preprocessing scaler (generated after training)
├── threshold.json              # Optimal threshold config (generated after training)
└── README.md                   # This file
```

## 🚀 Setup Instructions

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Step 1: Clone or Download the Project

```bash
# If using git
git clone <repository-url>
cd Banking-Project

# Or download and extract the project folder
```

### Step 2: Install Dependencies

Install all required packages:

```bash
pip install -r requirements.txt
```

This installs:
- `pandas` - Data manipulation
- `scikit-learn` - Machine learning models
- `joblib` - Model serialization
- `streamlit` - Web application framework

## 🤖 Training the Model

Before running the app, you need to train the model and generate the required artifacts.

### Step 1: Prepare Your Dataset

Ensure `credit_risk_dataset.csv` is in the project root directory with:
- Target column: `loan_status` (0/1 binary) or compatible name
- Required features: `person_age`, `person_income`, `person_emp_length`, `loan_amnt`, `loan_int_rate`, `cb_person_cred_hist_length`, `person_home_ownership`, `loan_intent`, `loan_grade`, `cb_person_default_on_file`

### Step 2: Run Training Script

```bash
python train_knn.py
```

**What this script does:**
1. Loads and preprocesses the dataset
2. Handles missing values and feature engineering
3. Creates derived feature: `loan_percent_income` (loan_amnt / person_income)
4. Applies one-hot encoding with `drop_first=True`
5. Scales numerical features using StandardScaler
6. Trains Logistic Regression model
7. Finds optimal decision threshold using F1 score
8. Saves three files:
   - `knn_model.joblib` - Trained model
   - `scaler.joblib` - Preprocessing scaler
   - `threshold.json` - Optimal threshold value

**Expected output:**
```
Detected target column: loan_status
Target distribution (value counts):
0    XXXXX
1    XXXXX

Training LogisticRegression (default weights for better probability calibration)...

Optimal threshold (F1-based): 0.XXX

Holdout metrics (threshold=0.XXX):
  Accuracy: 0.XXXX
  F1 Score: 0.XXXX
  ROC AUC: 0.XXXX

Saved: knn_model.joblib, scaler.joblib, threshold.json (optimal=0.XXX)
```

### Step 3: Verify Generated Files

After training, check that these files exist:
- ✅ `knn_model.joblib`
- ✅ `scaler.joblib`
- ✅ `threshold.json`

## 💻 Running Locally

### Start the Streamlit App

```bash
streamlit run app.py
```

Or if using Python module:

```bash
python -m streamlit run app.py
```

The app will automatically open in your browser at `http://localhost:8501`

### Using the App

1. **Fill in the form** with applicant and loan details:
   - **Personal Information**: Age, Annual Income, Employment Years, Home Ownership
   - **Loan Information**: Loan Amount, Interest Rate, Loan Intent, Loan Grade
   - **Credit History**: Credit History Years, Previous Default on Record

2. **Click "Predict Risk"** button

3. **View Results**:
   - Risk level (LOW RISK or HIGH RISK)
   - Default probability percentage
   - Based on optimal threshold from training

4. **Advanced Option**: Adjust decision threshold in the expander if needed (uses optimal by default)

## 🌐 Deploying to Hugging Face

### Method 1: Using Web UI (Recommended for Beginners)

1. **Create a Hugging Face Account**
   - Go to [huggingface.co](https://huggingface.co) and sign up

2. **Create a New Space**
   - Click your profile → "New Space"
   - Fill in:
     - **Name**: e.g., `credit-risk-predictor`
     - **SDK**: Select **Streamlit**
     - **Visibility**: Public or Private
   - Click "Create Space"

3. **Upload Files**
   - In your Space, click "Files and versions" tab
   - Click "Add file" → "Upload file"
   - Upload these files (one by one or drag multiple):
     - ✅ `app.py`
     - ✅ `requirements.txt`
     - ✅ `knn_model.joblib`
     - ✅ `scaler.joblib`
     - ✅ `threshold.json`
   - **Do NOT upload**: `train_knn.py`, `credit_risk_dataset.csv`, `.ipynb` files (not needed for deployment)

4. **Wait for Build**
   - Hugging Face automatically builds and deploys
   - Check "Logs" tab for any errors
   - Once built, your app is live at: `https://huggingface.co/spaces/YOUR_USERNAME/credit-risk-predictor`

**Example:** Check out the live deployment at [https://huggingface.co/spaces/firebow-in/credit-risk-predictor](https://huggingface.co/spaces/firebow-in/credit-risk-predictor)

### Method 2: Using Git (Advanced)

1. **Install Git LFS** (for large files)
   ```bash
   git lfs install
   ```

2. **Initialize Repository**
   ```bash
   git init
   git remote add origin https://huggingface.co/spaces/YOUR_USERNAME/credit-risk-predictor
   ```

3. **Track Large Files**
   ```bash
   git lfs track "*.joblib"
   ```

4. **Commit and Push**
   ```bash
   git add app.py requirements.txt knn_model.joblib scaler.joblib threshold.json .gitattributes
   git commit -m "Initial deployment"
   git push -u origin main
   ```

### Required Files for Deployment

**Must include:**
- `app.py` - Main application
- `requirements.txt` - Dependencies
- `knn_model.joblib` - Trained model
- `scaler.joblib` - Preprocessing scaler
- `threshold.json` - Optimal threshold

**Optional but recommended:**
- `README.md` - Documentation

**Don't include:**
- `train_knn.py` - Training script (not needed at runtime)
- `credit_risk_dataset.csv` - Dataset (too large, privacy concerns)
- `.ipynb` files - Development notebooks

## 🔧 Model Details

### Preprocessing Pipeline

The app replicates the exact preprocessing from training:

1. **Feature Engineering**:
   - Calculates `loan_percent_income` = `loan_amnt` / `person_income`

2. **One-Hot Encoding** (with `drop_first=True`):
   - `person_home_ownership`: Baseline = MORTGAGE
   - `loan_intent`: Baseline = DEBTCONSOLIDATION
   - `loan_grade`: Baseline = A
   - `cb_person_default_on_file`: Baseline = N

3. **Scaling**:
   - Numerical features scaled using saved StandardScaler
   - Only numerical columns are scaled

4. **Feature Alignment**:
   - Ensures all 22 model columns are present (zeros for missing one-hot columns)

### Model Architecture

- **Algorithm**: Logistic Regression
- **Class Weighting**: Default (for better probability calibration)
- **Decision Threshold**: Optimized via F1 score during training
- **Input Features**: 22 total (7 numerical + 15 categorical one-hot encoded)

## 📖 Usage Examples

### Example 1: Low Risk Applicant

- Age: 35
- Income: $75,000
- Employment: 8 years
- Home: MORTGAGE
- Loan Amount: $15,000
- Interest Rate: 8%
- Intent: HOMEIMPROVEMENT
- Grade: B
- Credit History: 10 years
- Past Default: N

**Expected**: LOW RISK (Low default probability)

### Example 2: High Risk Applicant

- Age: 22
- Income: $25,000
- Employment: 1 year
- Home: RENT
- Loan Amount: $20,000
- Interest Rate: 18%
- Intent: PERSONAL
- Grade: F
- Credit History: 1 year
- Past Default: Y

**Expected**: HIGH RISK (High default probability)

## 🐛 Troubleshooting

### Issue: "FileNotFoundError: knn_model.joblib not found"

**Solution**: Run `train_knn.py` first to generate the model files:
```bash
python train_knn.py
```

### Issue: "Target column not found" during training

**Solution**: The script auto-detects common target names. If yours is different, edit `train_knn.py` and set:
```python
TARGET_COL = "your_target_column_name"
```

### Issue: Model always predicts LOW RISK

**Solution**: 
1. Check if dataset is highly imbalanced
2. Verify target column has both 0 and 1 values
3. Retrain with balanced dataset or adjust threshold
4. Check training logs for class distribution

### Issue: Hugging Face build fails

**Solutions**:
- Check `requirements.txt` format (no version conflicts)
- Verify all required files are uploaded
- Check "Logs" tab for specific error messages
- Ensure `.joblib` files are tracked with Git LFS (if using Git)

### Issue: Streamlit app shows errors

**Solutions**:
- Verify all three artifacts exist: `knn_model.joblib`, `scaler.joblib`, `threshold.json`
- Check Python version (3.8+)
- Reinstall dependencies: `pip install -r requirements.txt --upgrade`
- Clear Streamlit cache: Delete `.streamlit/cache` folder

### Issue: "Module not found" errors

**Solution**: Install missing dependencies:
```bash
pip install pandas scikit-learn joblib streamlit
```

## 📝 Notes

- The model name `knn_model.joblib` is historical (originally used KNN); it now contains a Logistic Regression model
- The optimal threshold is automatically loaded from `threshold.json`
- The app uses `st.form` to prevent re-running on every input change
- All preprocessing must match training pipeline exactly

## 🤝 Contributing

If you want to improve this project:
1. Fork the repository
2. Make your changes
3. Test locally
4. Submit a pull request

## 📄 License

This project is open source. Feel free to use and modify as needed.

## 🙏 Acknowledgments

- Built with [Streamlit](https://streamlit.io)
- Deployed on [Hugging Face Spaces](https://huggingface.co/spaces)
- Model trained with [scikit-learn](https://scikit-learn.org)

---

**Made with ❤️ for credit risk assessment**

For questions or issues, please open an issue on the repository.

