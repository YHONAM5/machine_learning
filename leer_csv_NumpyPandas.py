import pandas as pd
import numpy as np

# 1. Función para limpiar columnas monetarias
def clean_currency_column(column):
    """Limpia columnas con formato de moneda (elimina $, comas, espacios y reemplaza guiones por 0)."""
    return column.str.replace(r'[\$,]', '', regex=True).str.replace(' ', '').str.replace('-', '0')


# 2. Función para leer los datos
def leer_datos(file_path):
    """Lee el archivo CSV y devuelve un DataFrame, manejando errores si el archivo no existe."""
    try:
        df = pd.read_csv(file_path)
        df.columns = df.columns.str.strip()  # Limpia espacios en los nombres de columnas
        print(f"Archivo '{file_path}' cargado correctamente.\n")
        return df
    except FileNotFoundError:
        print(f"Error: El archivo '{file_path}' no fue encontrado.")
        return None


# 3. Función para limpiar columnas y valores
def limpiar_columnas(df):
    """Limpia datos monetarios y valores nulos, y renombra columnas al español."""

    # Lista de columnas monetarias
    currency_columns = ['Units Sold', 'Manufacturing Price', 'Sale Price', 'Gross Sales',
                        'Discounts', 'Sales', 'COGS', 'Profit']

    # Limpieza de columnas monetarias
    for col in currency_columns:
        if col in df.columns:
            df[col] = clean_currency_column(df[col])
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

    # Renombrar columnas a español
    df.rename(columns={
        'Segment': 'Segmento',
        'Country': 'País',
        'Product': 'Producto',
        'Discount Band': 'Banda de Descuento',
        'Units Sold': 'Unidades Vendidas',
        'Manufacturing Price': 'Precio de Fabricación',
        'Sale Price': 'Precio de Venta',
        'Gross Sales': 'Ventas Brutas',
        'Discounts': 'Descuentos',
        'Sales': 'Ventas Netas',
        'COGS': 'Costo de Bienes Vendidos',
        'Profit': 'Ganancia',
        'Date': 'Fecha',
        'Month Number': 'Número de Mes',
        'Month Name': 'Nombre de Mes',
        'Year': 'Año'
    }, inplace=True)

    # Convertir 'Fecha' a formato datetime
    if 'Fecha' in df.columns:
        df['Fecha'] = pd.to_datetime(df['Fecha'], format='%m/%d/%Y')

    # Rellenar valores nulos en columnas categóricas
    categorical_cols = ['Segmento', 'País', 'Producto', 'Banda de Descuento', 'Nombre de Mes']
    for col in categorical_cols:
        if col in df.columns:
            df[col].fillna('Desconocido')

    return df


# 4. Función para calcular métricas financieras
def calcular_metricas(df):
    """Calcula métricas como margen de ganancia, eficiencia de descuentos y precio promedio por unidad."""

    df['Margen de Ganancia (%)'] = df.apply(
        lambda row: (row['Ganancia'] / row['Ventas Netas']) * 100 if row['Ventas Netas'] != 0 else 0, axis=1)

    df['Eficiencia de Descuentos (%)'] = df.apply(
        lambda row: (row['Descuentos'] / row['Ventas Brutas']) * 100 if row['Ventas Brutas'] != 0 else 0, axis=1)

    df['Precio Promedio por Unidad'] = df.apply(
        lambda row: row['Ventas Netas'] / row['Unidades Vendidas'] if row['Unidades Vendidas'] != 0 else 0, axis=1)

    # Categorizar rendimiento
    def categorizar_rendimiento(margen):
        if margen >= 50:
            return 'Alto Rendimiento'
        elif margen >= 30:
            return 'Rendimiento Medio'
        elif margen > 0:
            return 'Bajo Rendimiento'
        else:
            return 'Sin Ganancia'

    df['Categoría de Rendimiento'] = df['Margen de Ganancia (%)'].apply(categorizar_rendimiento)

    return df


# 5. Función para generar análisis y reportes
def generar_analisis(df):
    """Genera y muestra en consola análisis descriptivos y agrupaciones."""

    print("\n--- Estadísticas descriptivas ---")
    columnasNumericas = df.select_dtypes(include=[np.number]).columns
    print(df[columnasNumericas].describe().to_string())

    print("\n--- Análisis por Segmento ---")
    print(df.groupby('Segmento').agg({
        'Ventas Netas': 'sum',
        'Ganancia': 'sum',
        'Margen de Ganancia (%)': 'mean',
        'Unidades Vendidas': 'sum'
    }).round(2).to_string())

    print("\n--- Análisis por País ---")
    print(df.groupby('País').agg({
        'Ventas Netas': 'sum',
        'Ganancia': 'sum',
        'Margen de Ganancia (%)': 'mean'
    }).round(2).to_string())

    print("\n--- Distribución de Categorías de Rendimiento ---")
    print(df['Categoría de Rendimiento'].value_counts().to_string())


# 6. Función para guardar resultados
def guardar_resultados(df, filename):
    """Guarda el DataFrame procesado en un archivo CSV."""
    df.to_csv(filename, index=False)
    print(f"\nArchivo procesado guardado como '{filename}'")


# 7. Flujo principal del programa
ruta_csv = 'csv/Financials.csv'
df = leer_datos(ruta_csv)


df = limpiar_columnas(df)
df = calcular_metricas(df)
generar_analisis(df)
guardar_resultados(df, 'datos_financiero_procesado.csv')
