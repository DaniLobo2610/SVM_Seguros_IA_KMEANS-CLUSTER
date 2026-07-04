import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

df_pca = pd.read_csv("outputs/pca_clusters.csv")


st.set_page_config(
    page_title="Riesgo Actuarial",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Predicción de Riesgo Actuarial")
st.write("Aplicación basada en K-Means y SVM para clasificar clientes de seguros.")

# -----------------------------
# Cargar modelo
modelo = joblib.load("models/kmeans_riesgo_actuarial.pkl")

preprocessor = modelo["preprocessor"]
kmeans = modelo["kmeans"]
mapa_riesgo = modelo["mapa_riesgo"]


st.header("Datos del cliente")

edad = st.number_input(
    "Edad",
    min_value=18,
    max_value=100,
    value=30
)

sexo = st.selectbox(
    "Sexo",
    ["male", "female"]
)

bmi = st.number_input(
    "BMI",
    min_value=10.0,
    max_value=60.0,
    value=25.0
)

children = st.number_input(
    "Número de hijos",
    min_value=0,
    max_value=10,
    value=0
)

smoker = st.selectbox(
    "Fumador",
    ["yes", "no"]
)

region = st.selectbox(
    "Región",
    [
        "southwest",
        "southeast",
        "northwest",
        "northeast"
    ]
)

charges = st.number_input(
    "Charges",
    min_value=0.0,
    value=5000.0
)

if st.button("🔍 Evaluar Cliente"):

    cliente = pd.DataFrame([{
        "age": edad,
        "sex": sexo,
        "bmi": bmi,
        "children": children,
        "smoker": smoker,
        "region": region,
        "charges": charges
    }])

    cliente_transformado = preprocessor.transform(cliente)

    cluster = int(kmeans.predict(cliente_transformado)[0])

    riesgo = mapa_riesgo[cluster]

    explicacion = {
        "Bajo": "Cliente agrupado con perfiles de menor costo médico promedio.",
        "Medio": "Cliente agrupado con perfiles de riesgo intermedio.",
        "Alto": "Cliente agrupado con perfiles de mayor costo médico promedio."
    }

    st.success("Predicción realizada correctamente")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Cluster", cluster)

    with col2:
        st.metric("Riesgo Actuarial", riesgo)

    st.info(explicacion[riesgo])


if df_pca is not None:

    st.subheader("📊 Visualización de Clusters mediante PCA")

    fig, ax = plt.subplots(figsize=(8,6))

    colores = {
        "Bajo": "green",
        "Medio": "orange",
        "Alto": "red"
    }

    for riesgo in df_pca["riesgo"].unique():

        datos = df_pca[df_pca["riesgo"] == riesgo]

        ax.scatter(
            datos["PC1"],
            datos["PC2"],
            color=colores[riesgo],
            label=riesgo,
            alpha=0.7
        )

    ax.set_xlabel("Componente Principal 1")
    ax.set_ylabel("Componente Principal 2")
    ax.set_title("Clusters obtenidos mediante PCA")
    ax.legend()

    st.pyplot(fig)

    st.caption(
    "El gráfico muestra la distribución de los clientes en dos dimensiones "
    "utilizando PCA. Cada color representa un nivel de riesgo actuarial "
    "obtenido mediante el algoritmo K-Means."
    )