# Customer Segmentation Using Machine Learning

## 📌 Project Overview

Customer Segmentation is a machine learning project that groups customers based on their demographic information, purchasing behavior, and spending patterns.

This project uses **K-Means Clustering**, an unsupervised machine learning algorithm, to identify customer groups with similar characteristics. These segments can help businesses understand their customers, improve marketing strategies, and make data-driven decisions.

## 🎯 Project Objectives

- Analyze customer demographics and purchasing behavior.
- Identify patterns in customer spending.
- Group similar customers using K-Means clustering.
- Visualize customer segments using charts and graphs.
- Generate insights that can support targeted marketing strategies.

## ✨ Key Features

- **Data Preprocessing:** Handles missing values, duplicate records, and prepares the dataset for analysis.
- **Exploratory Data Analysis (EDA):** Examines customer demographics, income, spending, and purchase patterns.
- **Feature Engineering:** Creates useful features such as customer age, total children, total spending, and customer registration duration.
- **K-Means Clustering:** Groups customers based on selected numerical features.
- **Data Visualization:** Uses graphs, scatter plots, and correlation heatmaps to explore customer behavior.
- **Customer Segment Analysis:** Compares average characteristics across the identified clusters.
- **Streamlit Web Application:** Provides an interface to enter customer information and predict a cluster using the trained clustering workflow.

## 🛠️ Technologies Used

- **Programming Language:** Python
- **Data Analysis:** Pandas, NumPy
- **Data Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Clustering Algorithm:** K-Means
- **Web Application:** Streamlit
- **Development Environment:** Jupyter Notebook / VS Code

## 📂 Dataset

The project uses the Customer Segmentation dataset available on Kaggle.

**Dataset link:**  
https://www.kaggle.com/datasets/vishakhdapat/customer-segmentation-clustering

The dataset contains customer information, including demographic attributes, income, product spending, and purchasing activity.

The analysis uses available columns such as:

- `Year_Birth`
- `Income`
- `Education`
- `Marital_Status`
- `Kidhome` and `Teenhome`
- Product spending columns
- Purchase channel columns
- `Dt_Customer`

The exact columns available depend on the downloaded dataset file.

## ⚙️ Project Workflow

### 1. Data Loading

Load the customer dataset into a Pandas DataFrame.

### 2. Data Cleaning

- Check for missing values.
- Remove incomplete records where appropriate.
- Remove duplicate records.
- Inspect data types and summary statistics.

### 3. Exploratory Data Analysis

Analyze customer characteristics using statistical summaries, histograms, box plots, and correlation heatmaps.

### 4. Feature Engineering

Create additional features, including:

- **Age:** Estimated from the year of birth.
- **Total Children:** Sum of children and teenagers living at home.
- **Total Spending:** Sum of spending across the available product categories.
- **Customer Since:** Number of days since customer registration.

### 5. Feature Scaling

Apply `StandardScaler` to standardize numerical features before clustering. This helps prevent features with larger numerical scales from dominating the distance calculations.

### 6. Optimal Cluster Selection

Use the Elbow Method to compare K-Means inertia values for different cluster counts and help select a suitable number of clusters.

### 7. Model Training

Apply the K-Means clustering algorithm to group customers with similar characteristics.

The reconstructed implementation uses five clusters by default. The number can be changed based on the Elbow Method and the analysis.

### 8. Visualization and Interpretation

Visualize the resulting customer segments and compare their average characteristics to identify differences in income, spending, and purchasing behavior.

## 📊 Expected Results

The project aims to:

- Identify groups of customers with similar characteristics.
- Reveal differences in customer spending and purchasing patterns.
- Visualize customer segments for easier interpretation.
- Support data-driven customer analysis and marketing decisions.

The actual clusters and insights depend on the dataset and model configuration.

## 📁 Project Structure

```text
Customer-Segmentation/
│
├── customer_segmentation_reconstructed.ipynb
├── app.py
├── customer_segmentation.csv
├── requirements.txt
└── README.md
```

**File descriptions:**

- `customer_segmentation_reconstructed.ipynb` — Performs data preprocessing, exploratory analysis, clustering, and visualization.
- `app.py` — Provides the Streamlit interface for customer segment prediction.
- `customer_segmentation.csv` — Dataset used by the project.
- `requirements.txt` — Lists the required Python libraries.
- `README.md` — Project documentation and setup instructions.

## 🚀 Installation and Setup

### Prerequisites

- Python 3.10 or a compatible Python version.
- pip package manager.
- Jupyter Notebook or VS Code.
- The customer segmentation dataset downloaded from Kaggle.

### Step 1: Clone the Repository

If the project is hosted on GitHub, run:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd YOUR_PROJECT_FOLDER
```

Replace the placeholders with your actual repository URL and folder name.

Alternatively, download the project files and open the project folder in VS Code.

### Step 2: Install Dependencies

Open a terminal in the project folder and run:

```bash
python3 -m pip install -r requirements.txt
```

### Step 3: Add the Dataset

Download the dataset from Kaggle and place the CSV file in the project folder.

Ensure the filename matches the one used in the notebook and application. The reconstructed code expects:

```text
customer_segmentation.csv
```

If the downloaded CSV has a different filename, update the corresponding file path in the code.

### Step 4: Run the Jupyter Notebook

Open `customer_segmentation_reconstructed.ipynb` in Jupyter Notebook or VS Code.

Run the cells in order to perform data analysis, preprocessing, clustering, and visualization.

### Step 5: Run the Streamlit Application

To launch the web application, execute:

```bash
python3 -m streamlit run app.py
```

Upload the customer CSV file when prompted, select the number of clusters, enter the customer details, and click **Predict Customer Segment**.

## 🔮 Future Improvements

- Improve the customer segmentation model through feature selection and cluster evaluation.
- Add interactive visualizations and more detailed cluster profiles.
- Save the trained model and scaler for reuse instead of fitting them on every application run.
- Add customer segment descriptions based on cluster characteristics.
- Deploy the application online.
- Integrate additional customer data to improve segmentation insights.

## 👨‍💻 Learning Outcomes

This project provides practical experience with:

- Python-based data analysis.
- Data preprocessing and feature engineering.
- Exploratory data analysis and visualization.
- Unsupervised machine learning.
- K-Means clustering and feature scaling.
- Building a basic interactive machine learning application.

## 📄 Disclaimer

This is an educational machine learning project. The customer segments are analytical groupings and should not be interpreted as ranked customer quality scores. The application and results depend on the dataset and implementation.

## 📜 License

This project is intended for educational and learning purposes. Refer to the dataset's Kaggle page for its applicable license and usage conditions.

