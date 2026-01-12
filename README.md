# 🧪 Drug Discovery Classification using Random Forest & PCA

This project applies Machine Learning techniques to predict **drug activity** using a **Random Forest Classifier**.
It compares model performance **before and after applying PCA (Principal Component Analysis)**.

---

## 📌 Project Objectives

- Predict biological activity of drug compounds
- Compare model performance with and without PCA
- Reduce dimensionality while preserving variance
- Analyze feature importance
- Evaluate performance using ROC-AUC and cross-validation

---

## 🧠 Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn

---

## 📂 Dataset

- **Location:** `data/drug_discovery_dataset.csv`
- **Target column:** `activity`
- Missing values are handled using **mean imputation**

---

## ⚙️ Machine Learning Pipeline

1. Load and clean the dataset  
2. Scale features using `StandardScaler`  
3. Train Random Forest (before PCA)  
4. Apply PCA (95% variance retained)  
5. Train Random Forest (after PCA)  
6. Evaluate models using:
   - Accuracy
   - Precision
   - Recall
   - F1-score
   - ROC-AUC
7. Visualize:
   - Confusion Matrix
   - ROC Curve
8. Perform 5-fold Cross-Validation

---

## 📊 Results

- PCA reduces dimensionality with minimal loss in performance
- Random Forest shows strong classification performance
- Feature importance highlights the most influential drug descriptors

---

## 🚀 How to Run the Project

### 1️⃣ Clone the Repository
```bash
git clone https://github.com/your-username/drug-discovery-ml.git
cd drug-discovery-ml
