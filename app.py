# Run:  streamlit run app.py   (the purchase_model folder must be next to this file)
import streamlit as st
from pyspark.sql import SparkSession
from pyspark.ml import PipelineModel

@st.cache_resource
def load():
    spark = SparkSession.builder.master("local[*]").appName("app").getOrCreate()
    return spark, PipelineModel.load("purchase_model")

spark, model = load()
st.title("Will this shopper buy?")

views = st.slider("Product views", 0, 50, 3)
carts = st.slider("Added to cart", 0, 10, 0)
products = st.slider("Different products", 1, 30, 2)
avg_price = st.slider("Average price", 0.0, 775.0, 150.0)
max_price = st.slider("Highest price", 0.0, 775.0, 200.0)
minutes = st.slider("Minutes in session", 0.0, 120.0, 5.0)
hour = st.slider("Hour of day (UTC)", 0, 23, 14)
days = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
day = days.index(st.selectbox("Day", days, index=2)) + 1
category = st.selectbox("Main category", [c for c in model.stages[0].labels])

if st.button("Predict"):
    row = spark.createDataFrame(
        [(views, carts, products, avg_price, max(avg_price, max_price), minutes, hour, day, category)],
        ["n_views", "n_carts", "n_products", "avg_price", "max_price",
         "duration_min", "hour", "day_of_week", "category"])
    p = model.transform(row).first()
    st.subheader("Will buy" if p.prediction == 1 else "Will NOT buy")
    st.metric("Purchase score", f"{p.probability[1]:.0%}")
