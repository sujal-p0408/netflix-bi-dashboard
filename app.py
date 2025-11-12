import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

#| Purpose          | Library                                 |
#| ---------------- | --------------------------------------- |
#| Web Dashboard    | **Streamlit**                           |
#| Data Handling    | **Pandas**                              |
#| Visualization    | **Matplotlib**, **Seaborn**, **Plotly** |
#| Machine Learning | **Scikit-learn**                        |
#| Model            | **Random Forest Classifier**            |


# ----------------------------
# LOAD DATA
# ----------------------------
df = pd.read_csv("netflix_titles.csv")

st.set_page_config(page_title="Netflix BI Dashboard", layout="wide")
st.title("🎬 Netflix Business Intelligence & Trend Prediction Dashboard")

# ----------------------------
# DATA CLEANING
# ----------------------------

# Removing missing values(NaN) in key columns (country, type, listed_in, rating, release_year).
df = df.dropna(subset=['country', 'type', 'listed_in', 'rating', 'release_year']) 

# Converting date_added to datetime format.
df['date_added'] = pd.to_datetime(df['date_added'], errors='coerce')

# Extracting a new column year_added from the date.
df['year_added'] = df['date_added'].dt.year

# ----------------------------
# SIDEBAR FILTER
# ----------------------------
st.sidebar.header("🔎 Filter Data")
# type_filter = st.sidebar.selectbox("Select Type", df['type'].unique())
type_filter = st.sidebar.selectbox("Select Type", df['type'].unique(), key="sidebar_type")
filtered_df = df[df['type'] == type_filter]

st.write(f"### Showing Data for {type_filter}")
st.dataframe(filtered_df.head())

# ----------------------------
# VISUAL 1: TOP COUNTRIES: This helps identify Netflix’s major content-producing regions.
# ----------------------------
st.subheader("🌍 Top 10 Countries by Content Count")
fig, ax = plt.subplots(figsize=(8, 5))
sns.countplot(data=df, y='country', order=df['country'].value_counts().head(10).index, ax=ax)
st.pyplot(fig)

# ----------------------------
# VISUAL 2: YEARLY TREND: Helps understand Netflix’s content growth over time.
# ----------------------------
st.subheader("📅 Content Added by Year")
st.bar_chart(df['year_added'].value_counts().sort_index())

# ----------------------------
# MACHINE LEARNING MODEL
# ----------------------------
st.subheader("🤖 Predict Popular Genre by Country")

# Encode categorical data
# convertnig categorical (text) columns into numeric codes
le_country = LabelEncoder()
le_type = LabelEncoder()
le_rating = LabelEncoder()
le_genre = LabelEncoder()

df['country_encoded'] = le_country.fit_transform(df['country'])
df['type_encoded'] = le_type.fit_transform(df['type'])
df['rating_encoded'] = le_rating.fit_transform(df['rating'])
df['genre_encoded'] = le_genre.fit_transform(df['listed_in'])

# Features and target
X = df[['country_encoded', 'type_encoded', 'rating_encoded', 'release_year']] # the inputs the model uses to make predictions
y = df['genre_encoded'] # what we want to predict

# Train-test split(Train 80%, Test 20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Why Random Forest:
# Handles categorical + numerical data well.
# Resistant to overfitting.
# Gives high accuracy with minimal tuning.

accuracy = accuracy_score(y_test, y_pred)
st.write(f"✅ Model Accuracy: **{accuracy*100:.2f}%**")

# ----------------------------
# USER INPUT PREDICTION
# ----------------------------
st.markdown("### 🎯 Predict What Kind of Content Will Be Liked in a Country")

country_input = st.selectbox("Select Country", sorted(df['country'].unique()))
# type_input = st.selectbox("Select Type", sorted(df['type'].unique()))
type_input = st.selectbox("Select Type", sorted(df['type'].unique()), key="predict_type")
rating_input = st.selectbox("Select Rating", sorted(df['rating'].unique()))
year_input = st.slider("Select Release Year", 1950, 2025, 2020)

# Converting User Input to Encoded Form as our ML model was trained on encoded numeric data, not text.
input_data = pd.DataFrame({
    'country_encoded': [le_country.transform([country_input])[0]],
    'type_encoded': [le_type.transform([type_input])[0]],
    'rating_encoded': [le_rating.transform([rating_input])[0]],
    'release_year': [year_input]
})

predicted_genre = model.predict(input_data)
predicted_genre_label = le_genre.inverse_transform(predicted_genre)[0] # Converting Encoded Genre Back to Text

st.success(f"🎬 In **{country_input}**, people are likely to prefer content related to: **{predicted_genre_label}**")

# ----------------------------
# VISUAL 3: FEATURE IMPORTANCE
# ----------------------------
st.subheader("📈 Feature Importance (What Influences Genre the Most?)")
importance = pd.Series(model.feature_importances_, index=['Country', 'Type', 'Rating', 'Release Year'])
st.bar_chart(importance)

# ----------------------------
# 🌍 WORLD MAP VISUALIZATION
# ----------------------------
st.subheader("🌎 Most Popular Genre by Country (Map View)")

# Determine most frequent genre per country
country_genre_map = df.groupby('country')['listed_in'].agg(lambda x: x.value_counts().index[0]).reset_index()
country_genre_map.columns = ['country', 'most_popular_genre']

# Create world map: Plotly Choropleth Map
fig_map = px.choropleth(
    country_genre_map,
    locations="country",
    locationmode="country names",
    color="most_popular_genre",
    title="Most Popular Genre by Country",
    color_discrete_sequence=px.colors.qualitative.Bold
)
fig_map.update_layout(geo=dict(showframe=False, showcoastlines=True))
st.plotly_chart(fig_map, use_container_width=True)

# ----------------------------
# END NOTE
# ----------------------------
st.markdown("""
---
### 📊 Insights for Netflix Business Strategy
1. Understand which **genres** are most popular in each **region or country**.
2. Predict **future genre trends** based on historical data.
3. Use insights for **regional content investments** (e.g., more thrillers in the US, more dramas in India).
4. Combine visualization + ML to make **data-driven production decisions**.
---
""")
