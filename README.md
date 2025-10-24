📊 Diabetes Progression Prediction using Regression

This project implements a machine learning model (Decision Tree Regressor) to predict the progression of diabetes (a quantitative measure of disease progression one year after baseline) based on several physiological and blood serum measurements.

The dataset used is the well-known load_diabetes dataset from Scikit-learn.

🛠️ Project Structure

The repository is structured as follows:

├── README.md               <-- This file
├── requirements.txt        <-- Python dependencies
├── model_trainer.py        <-- Script to train and save the optimal model
├── streamlit_app.py        <-- Interactive web application
└── final_model.pkl         <-- Trained and serialized Decision Tree Regressor model



🚀 Getting Started

Prerequisites

You need Anaconda installed on your system.

Installation

Clone the repository:

git clone 
cd diabetes-prediction-app


Create and activate a Conda environment (Recommended):

Using Conda is highly recommended to manage the dependencies cleanly.

# Create the environment with a specific Python version
conda create --name diabetes-env python=3.10

# Activate the new environment
conda activate diabetes-env


Install the required packages:

# Install packages using pip within the activated conda environment
pip install -r requirements.txt


🧠 Model Training

Before running the application, you must train and save the machine learning model.

Run the training script:

python model_trainer.py


This script will:

Load the diabetes dataset.

Perform a train-test split.

Use GridSearchCV to find the optimal hyperparameters for a DecisionTreeRegressor.

Fit the best model on the training data.

Save the trained model to final_model.pkl.

🌐 Launching the Streamlit App

Once final_model.pkl is created, you can launch the interactive web application:

streamlit run streamlit_app.py


The application will open in your browser, allowing you to input the 10 physiological features and get a real-time prediction of the disease progression score.

🔬 Data Features

The model uses 10 baseline variables:

Feature

Description

Range (Normalized)

Age

age in years

-0.1 to 0.1

Sex

gender

-0.0446 to 0.0506

BMI

body mass index

-0.1 to 0.17

BP

average blood pressure

-0.1 to 0.14

S1

tc, total serum cholesterol

-0.126 to 0.14

S2

ldl, low-density lipoproteins

-0.11 to 0.1

S3

hdl, high-density lipoproteins

-0.16 to 0.18

S4

tch, total cholesterol / HDL

-0.076 to 0.13

S5

ltg, possibly log of serum triglycerides level

-0.137 to 0.14

S6

glu, blood sugar level

-0.135 to 0.136

Target Variable: A quantitative measure of disease progression one year after baseline (scores range from 25 to 346).