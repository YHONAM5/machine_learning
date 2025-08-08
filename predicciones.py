import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder

# 1. Leer y preparar los datos
def leer_datos(file_path):
    """Lee un archivo CSV con datos financieros procesados."""
    try:
        df = pd.read_csv(file_path)
        print(f"Archivo '{file_path}' cargado correctamente.\n")
        return df
    except FileNotFoundError:
        print(f"Error: El archivo '{file_path}' no fue encontrado.")
        return None


# 2. Crear variables de fecha y objetivo
def preparar_variables(df):
    """
    Convierte la fecha en componentes (mes, día de la semana) y
    crea una variable objetivo binaria:
    1 = tendencia positiva (ganancia > mediana), 0 = caso contrario.
    """
    # Convertir la columna 'Fecha' a tipo datetime
    df['Fecha'] = pd.to_datetime(df['Fecha'])

    # Extraer características temporales
    df['Mes'] = df['Fecha'].dt.month
    df['Dia_Semana'] = df['Fecha'].dt.dayofweek

    # Calcular la mediana de ganancia
    mediana_ganancia = df['Ganancia'].median()

    # Crear la columna objetivo
    df['Tendencia_Positiva'] = (df['Ganancia'] > mediana_ganancia).astype(int)

    return df


# 3. Seleccionar y codificar características
def seleccionar_caracteristicas(df):
    """
    Selecciona las columnas numéricas relevantes y codifica las categóricas.
    Retorna la matriz de características X y el vector objetivo y.
    """
    # Características iniciales (numéricas)
    caracteristicas = [
        'Unidades Vendidas', 'Precio de Fabricación', 'Precio de Venta',
        'Ventas Brutas', 'Descuentos', 'Ventas Netas', 'Costo de Bienes Vendidos',
        'Margen de Ganancia (%)', 'Eficiencia de Descuentos (%)',
        'Precio Promedio por Unidad', 'Número de Mes', 'Año', 'Mes', 'Dia_Semana'
    ]

    # Variables categóricas a codificar
    columnas_categoricas = ['Segmento', 'País', 'Producto', 'Banda de Descuento']
    for col in columnas_categoricas:
        if col in df.columns:
            codificador = LabelEncoder()
            df[col] = codificador.fit_transform(df[col])
            caracteristicas.append(col)  # Agregar columna codificada

    # Filtrar para asegurarnos de que existan en el DataFrame
    caracteristicas = [c for c in caracteristicas if c in df.columns]

    # Definir X e y
    X = df[caracteristicas]
    y = df['Tendencia_Positiva']

    return X, y


# 4. Entrenar y evaluar el modelo
def entrenar_modelo(X, y):
    """
    Divide los datos en entrenamiento y prueba, entrena un modelo RandomForest
    y evalúa su rendimiento.
    """
    # División en entrenamiento (70%) y prueba (30%)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    # Crear y entrenar el modelo
    modelo = RandomForestClassifier(n_estimators=100, random_state=42)
    modelo.fit(X_train, y_train)

    # Predicciones
    y_pred = modelo.predict(X_test)

    # Evaluación
    print("\n--- Evaluación del Modelo de Predicción de Tendencias de Mercado ---")
    print(f"Precisión (Accuracy): {accuracy_score(y_test, y_pred):.2f}")
    print("\nReporte de Clasificación:\n")
    print(classification_report(y_test, y_pred))

    # Importancia de características
    print("\n--- Importancia de las Características ---")
    importancia = pd.Series(modelo.feature_importances_, index=X.columns)
    print(importancia.sort_values(ascending=False).head(10).to_string())

    return modelo


# 5. Flujo principal
ruta_archivo = 'datos_financiero_procesado.csv'

# Leer datos
datos = leer_datos(ruta_archivo)

if datos is not None:
    # Preparar variables
    datos = preparar_variables(datos)

    # Seleccionar y codificar características
    X, y = seleccionar_caracteristicas(datos)

    # Entrenar y evaluar
    modelo = entrenar_modelo(X, y)

    print("\nModelo entrenado y evaluado exitosamente.")
