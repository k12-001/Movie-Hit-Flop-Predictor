import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score,classification_report
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

df = pd.read_parquet('tmdb_5000_movies cleaned.parquet')

df['release_date'] = pd.to_datetime(df['release_date'])
df['release year'] = df['release_date'].dt.year
df['release month'] = df['release_date'].dt.month

top_genres= df['genres'].value_counts().nlargest(10).index
df['genres'] = df['genres'].where(df['genres'].isin(top_genres), 'other')
top_pd_countries = df['production_countries'].value_counts().nlargest(10).index
df['production_countries'] = df['production_countries'].where(df['production_countries'].isin(top_pd_countries), 'other')
top_pd_companies = df['production_companies'].value_counts().nlargest(20).index
df['production_companies'] = df['production_companies'].where(df['production_companies'].isin(top_pd_companies), 'other')

df['result'] = df['result'].map({'hit':1, 'flop':0})
column_to_drop = ['id','keywords','title','overview','popularity','release_date','revenue','spoken_languages','vote_average','vote_count','tagline','result']

x = df.drop(columns=column_to_drop,errors='ignore')
y = df['result']

numerical_features = x.select_dtypes(include = ['int64', 'float64']).columns.tolist()
categorical_features = x.select_dtypes(include = ['object', 'category','string']).columns.tolist()

numerical_transformer = SimpleImputer(strategy='median')
categorical_transformers = Pipeline(steps= [
    ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
    ('onehot',OneHotEncoder(handle_unknown='ignore'))
])


preprocessor = ColumnTransformer(
    transformers = [ ('num', numerical_transformer, numerical_features),
                     ('cat',categorical_transformers, categorical_features)]
)
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(random_state=42, class_weight='balanced',  n_estimators=200))
])



x_train,x_test,y_train,y_test = train_test_split(x,y, test_size=0.2, random_state=42)



model.fit(x_train,y_train)

y_pred = model.predict(x_test)

y_probabilities = model.predict_proba(x_test)
flop_probabilities = y_probabilities[:,0]
threshold = 0.40

y_pred_custom = (flop_probabilities < threshold).astype(int)

print(f"x train data columns: {x_train.columns.tolist()}\n")
print(f"Accuracy(custon {threshold *100}% threshold) :{accuracy_score(y_test,y_pred):.2%}\n")
print(f'Classification Report at {threshold *100}% threshold')
print(classification_report(y_test,y_pred_custom, target_names=['Flop', 'Hit']))


feature_names = model.named_steps['preprocessor'].get_feature_names_out()
importances = model.named_steps['classifier'].feature_importances_

import pandas as pd

feature_importance_df = pd.DataFrame({
    'feature': feature_names,
    'importance': importances
}).sort_values(by='importance', ascending=False)
print(feature_importance_df.head(15))