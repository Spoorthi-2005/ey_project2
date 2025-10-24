<<<<<<< HEAD
# Customer Churn Prediction Dashboard

An interactive web application for predicting customer churn using machine learning, built with Streamlit and Python.

![Dashboard Screenshot](https://raw.githubusercontent.com/plotly/datasets/master/churn.jpg)

## Features

- **Data Upload & Preprocessing**: Upload your customer data in CSV format and preprocess it for analysis
- **Exploratory Data Analysis (EDA)**: Interactive visualizations to understand your data
- **Model Training**: Train and compare multiple machine learning models
- **Predictions**: Make batch or single predictions with the trained model
- **Model Explainability**: Understand model decisions with SHAP values and feature importance
- **Responsive Design**: Works on both desktop and mobile devices

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/customer-churn-dashboard.git
   cd customer-churn-dashboard
   ```

2. Create a virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate
   ```

3. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```

2. Open your web browser and navigate to `http://localhost:8501`

3. Follow the steps in the sidebar to:
   - Upload your customer data
   - Explore the data with interactive visualizations
   - Train machine learning models
   - Make predictions
   - Understand model decisions

## Data Format

The application expects a CSV file with customer data. The target column should be named "churn" (or you can select it during upload). Example columns:

- `customer_id`: Unique identifier for each customer
- `account_length`: Number of months the customer has been with the company
- `total_charges`: Total charges to the customer
- `monthly_charges`: Monthly charges to the customer
- `churn`: Target variable (1/0 or Yes/No)

## Supported Models

- Logistic Regression
- Random Forest
- XGBoost
- LightGBM
- CatBoost

## Deployment

To deploy this application to Streamlit Cloud or Render, follow these steps:

1. Push your code to a GitHub repository
2. Go to [Streamlit Cloud](https://share.streamlit.io/) or [Render](https://render.com/)
3. Create a new app and connect it to your repository
4. Set the Python version to 3.8 or higher
5. Set the command to `streamlit run app.py`
6. Deploy the app

## Dependencies

- Python 3.8+
- Streamlit
- scikit-learn
- XGBoost
- LightGBM
- CatBoost
- SHAP
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Plotly

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Built with ❤️ using [Streamlit](https://streamlit.io/)
- Icons from [Bootstrap Icons](https://icons.getbootstrap.com/)
- Sample data from [Kaggle](https://www.kaggle.com/)

---

Feel free to contribute to this project by submitting issues or pull requests!
=======
# ey_project2
>>>>>>> d52ca5960af84d6b0b6846198c6369a460287c23
