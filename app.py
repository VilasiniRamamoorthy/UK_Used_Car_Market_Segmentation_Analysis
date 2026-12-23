
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Used Car Price Prediction",
    page_icon="🚗",
    layout="wide"
)

# Recommendation features must match pickle training
car_features = [
    'brand', 'model', 'year', 'mileage',
    'transmission', 'fuelType', 'tax', 'mpg', 'engineSize'
]

# =====================================================
# 2. LOAD PICKLE FILES
# =====================================================

@st.cache_resource
def load_models():

    best_model = joblib.load("best_car_price_model.pkl")
    model_columns = joblib.load("model_columns.pkl")

    recommendation_preprocessor = joblib.load(
        "recommendation_preprocessor.pkl"
    )

    kmeans_model = joblib.load("kmeans_model.pkl")
    cosine_model = joblib.load("cosine_model.pkl")

    cars = joblib.load("cars_data.pkl")

    cars = pd.DataFrame(cars).copy()
    cars.columns = cars.columns.str.strip()
    cars.reset_index(drop=True, inplace=True)

    # Validate recommendation features
    missing = [
        col for col in car_features
        if col not in cars.columns
    ]

    if missing:
        raise ValueError(
            f"Missing recommendation columns in cars_data.pkl: {missing}"
        )

    # Transform dataset using the SAVED preprocessor
    cars_processed = recommendation_preprocessor.transform(
        cars[car_features]
    )

    return (
        best_model,
        list(model_columns),
        recommendation_preprocessor,
        kmeans_model,
        cosine_model,
        cars,
        cars_processed
    )


try:
    (
        best_model,
        model_columns,
        recommendation_preprocessor,
        kmeans_model,
        cosine_model,
        cars,
        cars_processed
    ) = load_models()

except Exception as e:
    st.error(f"Error loading pickle files: {e}")
    st.stop()


# =====================================================
# 3. APPLICATION TITLE
# =====================================================

st.title("🚗 Used Car Price Prediction & Recommendation")

st.write(
    "Predict used car prices and discover similar cars "
    "using Machine Learning."
)

st.divider()


# =====================================================
# 4. DATASET OVERVIEW
# =====================================================

st.subheader("📊 Car Dataset Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Cars", len(cars))

with col2:
    st.metric(
        "Total Brands",
        cars["brand"].nunique()
    )

with col3:
    st.metric(
        "Total Models",
        cars["model"].nunique()
    )

with st.expander("View Car Dataset"):
    st.dataframe(
        cars.head(20),
        use_container_width=True
    )


# =====================================================
# 5. CAR INPUT FORM
# =====================================================

st.header("1️⃣ Used Car Price Prediction")

st.write("Enter the car details below.")

with st.form("car_prediction_form"):

    col1, col2, col3 = st.columns(3)

    brand_options = sorted(
        cars["brand"].dropna().astype(str).unique()
    )

    with col1:
        brand = st.selectbox(
            "Brand",
            brand_options
        )

    model_options = sorted(
        cars.loc[
            cars["brand"].astype(str) == brand,
            "model"
        ].dropna().astype(str).unique()
    )

    with col2:
        model = st.selectbox(
            "Model",
            model_options
        )

    with col3:
        year = st.number_input(
            "Year",
            min_value=1990,
            max_value=2030,
            value=2018,
            step=1
        )

    col4, col5, col6 = st.columns(3)

    with col4:
        mileage = st.number_input(
            "Mileage",
            min_value=0,
            value=30000
        )

    transmission_options = sorted(
        cars["transmission"].dropna().astype(str).unique()
    )

    with col5:
        transmission = st.selectbox(
            "Transmission",
            transmission_options
        )

    fuel_options = sorted(
        cars["fuelType"].dropna().astype(str).unique()
    )

    with col6:
        fuel_type = st.selectbox(
            "Fuel Type",
            fuel_options
        )

    col7, col8, col9 = st.columns(3)

    with col7:
        tax = st.number_input(
            "Tax",
            min_value=0.0,
            value=150.0
        )

    with col8:
        mpg = st.number_input(
            "MPG",
            min_value=0.0,
            value=50.0
        )

    with col9:
        engine_size = st.number_input(
            "Engine Size",
            min_value=0.0,
            value=1.5,
            step=0.1
        )

    predict_button = st.form_submit_button(
        "Predict Car Price",
        use_container_width=True
    )


# =====================================================
# 6. PRICE PREDICTION
# =====================================================

if predict_button:

    try:

        # Create raw input
        input_data = pd.DataFrame([{
            "brand": brand,
            "model": model,
            "year": year,
            "mileage": mileage,
            "transmission": transmission,
            "fuelType": fuel_type,
            "tax": tax,
            "mpg": mpg,
            "engineSize": engine_size
        }])

        # ---------------------------------------------
        # Feature Engineering
        # ---------------------------------------------

        current_year = pd.Timestamp.today().year

        if "car_age" in model_columns:
            input_data["car_age"] = (
                current_year - input_data["year"]
            )

        if "mileage_per_year" in model_columns:
            car_age = (
                current_year - input_data["year"]
            ).clip(lower=1)

            input_data["mileage_per_year"] = (
                input_data["mileage"] / car_age
            )

        # ---------------------------------------------
        # One-Hot Encoding
        # Match the training feature names
        # ---------------------------------------------

        categorical_columns = [
            col for col in [
                "brand",
                "model",
                "transmission",
                "fuelType"
            ]
            if col in input_data.columns
        ]

        encoded_input = pd.get_dummies(
            input_data,
            columns=categorical_columns,
            dtype=int
        )

        # Handle alternative column names only
        # when the saved model expects them

        if (
            "engine_size" in model_columns
            and "engineSize" in encoded_input.columns
        ):
            encoded_input["engine_size"] = (
                encoded_input["engineSize"]
            )

        if (
            "fuel_type" in model_columns
            and "fuelType" in encoded_input.columns
        ):
            encoded_input["fuel_type"] = (
                encoded_input["fuelType"]
            )

        # Handle alternate one-hot prefixes
        for prefix_old, prefix_new in [
            ("fuelType_", "fuel_type_"),
            ("engineSize_", "engine_size_")
        ]:
            for col in list(encoded_input.columns):
                if col.startswith(prefix_old):
                    new_col = col.replace(
                        prefix_old,
                        prefix_new,
                        1
                    )
                    encoded_input[new_col] = encoded_input[col]

        # ---------------------------------------------
        # Align with exact training columns
        # ---------------------------------------------

        prediction_input = encoded_input.reindex(
            columns=model_columns,
            fill_value=0
        )

        # ---------------------------------------------
        # Predict
        # ---------------------------------------------

        predicted_price = best_model.predict(
            prediction_input
        )[0]

        st.success("Price prediction completed!")

        st.metric(
            "Predicted Car Price",
            f"£{predicted_price:,.2f}"
        )

        # Save details for recommendations
        st.session_state["car_input"] = {
            "brand": brand,
            "model": model,
            "year": year,
            "mileage": mileage,
            "transmission": transmission,
            "fuelType": fuel_type,
            "tax": tax,
            "mpg": mpg,
            "engineSize": engine_size
        }

        st.session_state["prediction"] = predicted_price

    except Exception as e:

        st.error(f"Prediction error: {e}")


# =====================================================
# 7. SIMILAR CAR RECOMMENDATIONS
# =====================================================

st.divider()

st.header("2️⃣ Similar Car Recommendations")

st.write(
    "Find similar cars using K-Means Clustering "
    "and Content-Based Filtering."
)

if "car_input" not in st.session_state:

    st.info(
        "Please enter car details and click "
        "'Predict Car Price' to see recommendations."
    )

else:

    try:

        # ---------------------------------------------
        # Prepare user input
        # ---------------------------------------------

        user_car = pd.DataFrame([
            st.session_state["car_input"]
        ])

        user_car = user_car[car_features]

        # Use the SAME saved preprocessor
        user_processed = recommendation_preprocessor.transform(
            user_car
        )

        # ---------------------------------------------
        # A. K-MEANS CLUSTERING
        # ---------------------------------------------

        user_cluster = kmeans_model.predict(
            user_processed
        )[0]

        kmeans_recommendations = cars[
            cars["cluster"] == user_cluster
        ].copy()

        kmeans_recommendations = (
            kmeans_recommendations
            .drop_duplicates()
            .sort_values("price", ascending=True)
            .head(5)
        )

        # ---------------------------------------------
        # B. COSINE SIMILARITY
        # Use saved NearestNeighbors model
        # ---------------------------------------------

        n_neighbors = min(6, len(cars))

        distances, indices = cosine_model.kneighbors(
            user_processed,
            n_neighbors=n_neighbors
        )

        distances = distances[0]
        indices = indices[0]

        cosine_recommendations = cars.iloc[
            indices
        ].copy()

        # Cosine distance = 1 - cosine similarity
        cosine_recommendations["similarity_score"] = (
            1 - distances
        )

        # Remove exact matching records, if any
        cosine_recommendations = (
            cosine_recommendations[
                cosine_recommendations["similarity_score"] < 0.999999
            ]
        )

        cosine_recommendations = (
            cosine_recommendations.head(5)
        )

        # ---------------------------------------------
        # C. DISPLAY RESULTS
        # ---------------------------------------------

        st.subheader("Recommendation Comparison")

        col_kmeans, col_cosine = st.columns(2)

        display_columns = [
            "brand",
            "model",
            "year",
            "mileage",
            "transmission",
            "fuelType",
            "price"
        ]

        with col_kmeans:

            st.subheader("🔵 K-Means Clustering")

            st.write(
                f"Your car belongs to Cluster: "
                f"**{user_cluster}**"
            )

            st.caption(
                "Cars recommended from the same cluster."
            )

            if not kmeans_recommendations.empty:

                available_columns = [
                    col for col in display_columns + ["cluster"]
                    if col in kmeans_recommendations.columns
                ]

                st.dataframe(
                    kmeans_recommendations[available_columns],
                    use_container_width=True,
                    hide_index=True
                )

            else:
                st.warning(
                    "No similar cars found in this cluster."
                )

        with col_cosine:

            st.subheader("🟢 Content-Based Filtering")

            st.caption(
                "Cars recommended based on feature similarity."
            )

            if not cosine_recommendations.empty:

                available_columns = [
                    col for col in display_columns + ["similarity_score"]
                    if col in cosine_recommendations.columns
                ]

                st.dataframe(
                    cosine_recommendations[available_columns],
                    use_container_width=True,
                    hide_index=True
                )

                st.caption(
                    "Higher similarity score means more similar features."
                )

            else:
                st.warning(
                    "No similar cars found."
                )

    except Exception as e:

        st.error(
            f"Recommendation error: {e}"
        )


# =====================================================
# 8. FOOTER
# =====================================================

st.divider()

st.success(
    "Used Car Price Prediction & Recommendation "
    "application is ready!"
)

st.caption(
    "Machine Learning Models: Random Forest Regression, "
    "K-Means Clustering and Cosine Similarity"
)
