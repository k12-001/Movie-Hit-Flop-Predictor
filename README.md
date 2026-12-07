\# Movie Success Predictor (Hit or Flop)



\## Project Overview

This project uses Machine Learning to predict whether a movie will be a "Hit" or a "Flop" before it is released. It demonstrates an end-to-end data science workflow, including data cleaning, feature engineering, handling data leakage, and model evaluation.



\## The Dataset

The dataset contains historical data on thousands of movies, including budget, genres, runtime, production companies, and revenue. 



\## 🛠️ Skills Demonstrated

\*   \*\*Data Cleaning:\*\* Handled missing values and grouped high-cardinality categorical features (Genres, Countries) to reduce noise.

\*   \*\*Data Leakage Prevention:\*\* Removed post-release features (like Revenue and Vote Count) to ensure the model only predicts using pre-release data.

\*   \*\*Pipelines:\*\* Built a robust `ColumnTransformer` and `Pipeline` using Scikit-Learn to preprocess numeric and text data simultaneously.

\*   \*\*Class Imbalance:\*\* Handled a skewed target class (73% Hits vs 27% Flops) using `class\_weight='balanced'` and custom prediction thresholds.

\*   \*\*Modeling:\*\* Trained a Random Forest Classifier and extracted Feature Importance to understand what drives a movie's success.



\##  Results \& Limitations

\*   \*\*Accuracy:\*\* \~69%

\*   \*\*Top Features:\*\* Budget, Runtime, and the Drama genre are the strongest predictors of a hit.

\*   \*\*Limitation:\*\* Because the dataset is highly imbalanced, the model favors predicting hits. Predicting flops is notoriously difficult without external data (e.g., marketing budget, actor popularity). 



\##  How to Run the Project

1\. Clone this repository.

2\. Install the required libraries: `pip install pandas scikit-learn pyarrow`

3\. Run the script: `movie predictor.py`



