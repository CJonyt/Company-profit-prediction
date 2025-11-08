# Company Profit Prediction using Linear Regression

This project builds a **simple linear regression model** to estimate company profits based on R&D spending data.

---

## 📊 Overview
The dataset contains information about several companies, including:
- **R&D Spend**
- **Administration**
- **Marketing Spend**
- **Profit**
- **State**

The main goal is to analyze how research investment influences company profitability and to predict profit values using a linear regression model.

---

## 🧠 Project Steps
1. **Data Loading and Exploration**
   - Used pandas to read and inspect the CSV file.
   - Displayed summary statistics and missing values.
   - Visualized data distributions using histograms.

2. **Data Visualization**
   - Created scatter plots to observe relationships between R&D spending and profit.
   - Displayed a correlation heatmap for numerical columns.

3. **Model Training**
   - Applied **Simple Linear Regression** (`R&D Spend → Profit`) using scikit-learn.
   - Split the dataset into training and testing sets.
   - Trained the model and obtained regression coefficients.

4. **Model Evaluation**
   - Evaluated model performance using **Mean Squared Error** and **R² score**.
   - Visualized the regression line over test data points.

---

## 🧩 Technologies Used
- Python 3  
- pandas, numpy  
- matplotlib, seaborn  
- scikit-learn

---

## 🚀 Run the Project
1. Clone the repository:
   ```bash
   git clone https://github.com/CJonYT/Company-Profit-Prediction.git
