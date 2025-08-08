import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks
from sklearn.preprocessing import StandardScaler, LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')


class FinancialPredictor:
    """Clase principal para predicciones financieras con Deep Learning"""

    def __init__(self):
        self.scalers = {}
        self.encoders = {}
        self.models = {}
        self.feature_columns = []
        self.target_columns = []

    def cargar_y_preparar_datos(self, file_path):
        """Carga y prepara los datos para el entrenamiento"""
        try:
            # Cargar datos
            df = pd.read_csv(file_path)
            df.columns = df.columns.str.strip()
            print(f"Datos cargados: {df.shape[0]} filas, {df.shape[1]} columnas")

            # Si los datos no están procesados, aplicar limpieza
            if 'Segmento' not in df.columns:
                df = self._limpiar_datos_originales(df)

            # Crear características adicionales
            df = self._crear_caracteristicas_avanzadas(df)

            return df

        except FileNotFoundError:
            print(f"Error: Archivo '{file_path}' no encontrado")
            return None

    def _limpiar_datos_originales(self, df):
        """Limpia datos si están en formato original"""

        # Función de limpieza monetaria
        def clean_currency_column(column):
            return column.str.replace(r'[\$,]', '', regex=True).str.replace(' ', '').str.replace('-', '0')

        # Columnas monetarias
        currency_columns = ['Units Sold', 'Manufacturing Price', 'Sale Price', 'Gross Sales',
                            'Discounts', 'Sales', 'COGS', 'Profit']

        for col in currency_columns:
            if col in df.columns:
                df[col] = clean_currency_column(df[col])
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

        # Renombrar columnas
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

        # Convertir fecha
        if 'Fecha' in df.columns:
            df['Fecha'] = pd.to_datetime(df['Fecha'], format='%m/%d/%Y')

        return df

    def _crear_caracteristicas_avanzadas(self, df):
        """Crea características avanzadas para mejorar las predicciones"""

        # Métricas financieras básicas
        df['Margen_Ganancia_Pct'] = np.where(df['Ventas Netas'] != 0,
                                             (df['Ganancia'] / df['Ventas Netas']) * 100, 0)

        df['Eficiencia_Descuento_Pct'] = np.where(df['Ventas Brutas'] != 0,
                                                  (df['Descuentos'] / df['Ventas Brutas']) * 100, 0)

        df['Precio_Promedio_Unidad'] = np.where(df['Unidades Vendidas'] != 0,
                                                df['Ventas Netas'] / df['Unidades Vendidas'], 0)

        # Características temporales avanzadas
        if 'Fecha' in df.columns:
            df['Trimestre'] = df['Fecha'].dt.quarter
            df['Día_Año'] = df['Fecha'].dt.dayofyear
            df['Semana_Año'] = df['Fecha'].dt.isocalendar().week

        # Ratios financieros avanzados
        df['Ratio_Precio_Fabricacion_Venta'] = np.where(df['Precio de Venta'] != 0,
                                                        df['Precio de Fabricación'] / df['Precio de Venta'], 0)

        df['ROI'] = np.where(df['Costo de Bienes Vendidos'] != 0,
                             (df['Ganancia'] / df['Costo de Bienes Vendidos']) * 100, 0)

        df['Margen_Bruto_Pct'] = np.where(df['Ventas Brutas'] != 0,
                                          ((df['Ventas Brutas'] - df['Costo de Bienes Vendidos']) / df[
                                              'Ventas Brutas']) * 100, 0)

        # Características agregadas por categoría
        for col in ['Segmento', 'País', 'Producto']:
            if col in df.columns:
                # Promedio de ventas por categoría
                avg_sales = df.groupby(col)['Ventas Netas'].transform('mean')
                df[f'Avg_Ventas_{col}'] = avg_sales

                # Ranking dentro de cada categoría
                df[f'Rank_Ventas_{col}'] = df.groupby(col)['Ventas Netas'].rank(pct=True)

        # Características de tendencia (si hay suficientes datos temporales)
        if 'Fecha' in df.columns and len(df) > 12:
            df = df.sort_values('Fecha')
            df['Ventas_Rolling_3'] = df.groupby(['Segmento', 'País', 'Producto'])['Ventas Netas'].transform(
                lambda x: x.rolling(window=3, min_periods=1).mean()
            )

            df['Tendencia_Ventas'] = df.groupby(['Segmento', 'País', 'Producto'])['Ventas Netas'].transform(
                lambda x: x.pct_change().fillna(0)
            )

        return df

    def preparar_datos_ml(self, df, target_columns, test_size=0.2):
        """Prepara los datos para machine learning"""

        # Seleccionar características numéricas y categóricas
        numeric_features = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_features = ['Segmento', 'País', 'Producto', 'Banda de Descuento', 'Nombre de Mes']

        # Remover targets de las características
        numeric_features = [col for col in numeric_features if col not in target_columns]

        # Preparar datos categóricos con Label Encoding
        df_processed = df.copy()

        for col in categorical_features:
            if col in df_processed.columns:
                if col not in self.encoders:
                    self.encoders[col] = LabelEncoder()
                    df_processed[col] = self.encoders[col].fit_transform(df_processed[col].astype(str))
                else:
                    df_processed[col] = self.encoders[col].transform(df_processed[col].astype(str))

        # Crear matriz de características
        feature_cols = numeric_features + [col for col in categorical_features if col in df_processed.columns]
        X = df_processed[feature_cols].fillna(0)

        # Preparar targets
        y = df_processed[target_columns].fillna(0)

        # Normalizar características
        if 'features' not in self.scalers:
            self.scalers['features'] = StandardScaler()
            X_scaled = self.scalers['features'].fit_transform(X)
        else:
            X_scaled = self.scalers['features'].transform(X)

        # Normalizar targets para regresión
        targets_scaled = {}
        for target in target_columns:
            if target not in self.scalers:
                self.scalers[target] = MinMaxScaler()
                targets_scaled[target] = self.scalers[target].fit_transform(y[[target]])
            else:
                targets_scaled[target] = self.scalers[target].transform(y[[target]])

        # Dividir datos
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=test_size, random_state=42, stratify=None
        )

        self.feature_columns = feature_cols
        self.target_columns = target_columns

        return X_train, X_test, y_train, y_test, targets_scaled

    def crear_modelo_regresion_avanzado(self, input_dim, output_dim=1):
        """Crea un modelo de red neuronal avanzado para regresión"""

        model = keras.Sequential([
            # Capa de entrada con normalización
            layers.Dense(256, activation='relu', input_shape=(input_dim,)),
            layers.BatchNormalization(),
            layers.Dropout(0.3),

            # Capas ocultas
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.2),

            layers.Dense(64, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.1),

            layers.Dense(32, activation='relu'),
            layers.Dropout(0.1),

            # Capa de salida
            layers.Dense(output_dim, activation='linear')
        ])

        # Compilar con optimizador Adam y métricas personalizadas
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='huber',  # Más robusto a outliers que MSE
            metrics=['mae', 'mse']
        )

        return model

    def crear_modelo_clasificacion_avanzado(self, input_dim, num_classes):
        """Crea un modelo de red neuronal avanzado para clasificación"""

        model = keras.Sequential([
            # Capa de entrada
            layers.Dense(256, activation='relu', input_shape=(input_dim,)),
            layers.BatchNormalization(),
            layers.Dropout(0.4),

            # Capas ocultas
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),

            layers.Dense(64, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.2),

            layers.Dense(32, activation='relu'),
            layers.Dropout(0.1),

            # Capa de salida
            layers.Dense(num_classes, activation='softmax')
        ])

        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy', 'precision', 'recall']
        )

        return model

    def entrenar_modelo_prediccion_ventas(self, X_train, y_train, X_test, y_test):
        """Entrena modelo para predicción de ventas"""

        print("\n=== Entrenando Modelo de Predicción de Ventas ===")

        # Crear modelo
        model = self.crear_modelo_regresion_avanzado(X_train.shape[1])

        # Callbacks
        early_stopping = callbacks.EarlyStopping(
            monitor='val_loss', patience=15, restore_best_weights=True
        )

        reduce_lr = callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=8, min_lr=0.00001
        )

        # Entrenar
        history = model.fit(
            X_train, y_train[['Ventas Netas']],
            epochs=100,
            batch_size=32,
            validation_data=(X_test, y_test[['Ventas Netas']]),
            callbacks=[early_stopping, reduce_lr],
            verbose=1
        )

        # Evaluar
        y_pred = model.predict(X_test)
        mae = mean_absolute_error(y_test[['Ventas Netas']], y_pred)
        mse = mean_squared_error(y_test[['Ventas Netas']], y_pred)
        r2 = r2_score(y_test[['Ventas Netas']], y_pred)

        print(f"MAE: {mae:.2f}")
        print(f"RMSE: {np.sqrt(mse):.2f}")
        print(f"R²: {r2:.4f}")

        self.models['ventas'] = model
        return model, history

    def entrenar_modelo_prediccion_ganancia(self, X_train, y_train, X_test, y_test):
        """Entrena modelo para predicción de ganancia"""

        print("\n=== Entrenando Modelo de Predicción de Ganancia ===")

        model = self.crear_modelo_regresion_avanzado(X_train.shape[1])

        early_stopping = callbacks.EarlyStopping(
            monitor='val_loss', patience=15, restore_best_weights=True
        )

        reduce_lr = callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=8, min_lr=0.00001
        )

        history = model.fit(
            X_train, y_train[['Ganancia']],
            epochs=100,
            batch_size=32,
            validation_data=(X_test, y_test[['Ganancia']]),
            callbacks=[early_stopping, reduce_lr],
            verbose=1
        )

        # Evaluar
        y_pred = model.predict(X_test)
        mae = mean_absolute_error(y_test[['Ganancia']], y_pred)
        mse = mean_squared_error(y_test[['Ganancia']], y_pred)
        r2 = r2_score(y_test[['Ganancia']], y_pred)

        print(f"MAE: {mae:.2f}")
        print(f"RMSE: {np.sqrt(mse):.2f}")
        print(f"R²: {r2:.4f}")

        self.models['ganancia'] = model
        return model, history

    def entrenar_modelo_clasificacion_rendimiento(self, X_train, y_train, X_test, y_test):
        """Entrena modelo para clasificación de rendimiento"""

        print("\n=== Entrenando Modelo de Clasificación de Rendimiento ===")

        # Crear categorías de rendimiento basadas en margen de ganancia
        def categorizar_rendimiento(margen):
            if margen >= 50:
                return 3  # Alto Rendimiento
            elif margen >= 30:
                return 2  # Rendimiento Medio
            elif margen > 0:
                return 1  # Bajo Rendimiento
            else:
                return 0  # Sin Ganancia

        # Calcular margen y categorizar
        y_train_cat = y_train.copy()
        y_test_cat = y_test.copy()

        y_train_cat['Categoria'] = np.where(y_train_cat['Ventas Netas'] != 0,
                                            (y_train_cat['Ganancia'] / y_train_cat['Ventas Netas']) * 100, 0)
        y_test_cat['Categoria'] = np.where(y_test_cat['Ventas Netas'] != 0,
                                           (y_test_cat['Ganancia'] / y_test_cat['Ventas Netas']) * 100, 0)

        y_train_cat['Categoria'] = y_train_cat['Categoria'].apply(categorizar_rendimiento)
        y_test_cat['Categoria'] = y_test_cat['Categoria'].apply(categorizar_rendimiento)

        # Crear modelo
        model = self.crear_modelo_clasificacion_avanzado(X_train.shape[1], 4)

        # Callbacks
        early_stopping = callbacks.EarlyStopping(
            monitor='val_accuracy', patience=15, restore_best_weights=True
        )

        # Entrenar
        history = model.fit(
            X_train, y_train_cat['Categoria'],
            epochs=100,
            batch_size=32,
            validation_data=(X_test, y_test_cat['Categoria']),
            callbacks=[early_stopping],
            verbose=1
        )

        # Evaluar
        y_pred = model.predict(X_test)
        y_pred_classes = np.argmax(y_pred, axis=1)

        print("Reporte de clasificación:")
        print(classification_report(y_test_cat['Categoria'], y_pred_classes,
                                    target_names=['Sin Ganancia', 'Bajo', 'Medio', 'Alto']))

        self.models['rendimiento'] = model
        return model, history

    def predecir_nuevos_datos(self, nuevos_datos):
        """Realiza predicciones con nuevos datos"""

        print("\n=== Realizando Predicciones ===")

        # Preparar datos
        nuevos_datos_processed = nuevos_datos.copy()

        # Aplicar encoders
        for col, encoder in self.encoders.items():
            if col in nuevos_datos_processed.columns:
                nuevos_datos_processed[col] = encoder.transform(nuevos_datos_processed[col].astype(str))

        # Seleccionar características
        X_new = nuevos_datos_processed[self.feature_columns].fillna(0)
        X_new_scaled = self.scalers['features'].transform(X_new)

        resultados = {}

        # Predicción de ventas
        if 'ventas' in self.models:
            pred_ventas = self.models['ventas'].predict(X_new_scaled)
            resultados['ventas_predichas'] = pred_ventas.flatten()

        # Predicción de ganancia
        if 'ganancia' in self.models:
            pred_ganancia = self.models['ganancia'].predict(X_new_scaled)
            resultados['ganancia_predicha'] = pred_ganancia.flatten()

        # Predicción de rendimiento
        if 'rendimiento' in self.models:
            pred_rendimiento = self.models['rendimiento'].predict(X_new_scaled)
            pred_rendimiento_classes = np.argmax(pred_rendimiento, axis=1)

            categoria_map = {0: 'Sin Ganancia', 1: 'Bajo', 2: 'Medio', 3: 'Alto'}
            resultados['categoria_rendimiento'] = [categoria_map[i] for i in pred_rendimiento_classes]
            resultados['probabilidades_rendimiento'] = pred_rendimiento

        return resultados

    def visualizar_resultados_entrenamiento(self, history, model_name):
        """Visualiza los resultados del entrenamiento"""

        plt.figure(figsize=(15, 5))

        # Loss
        plt.subplot(1, 3, 1)
        plt.plot(history.history['loss'], label='Training Loss')
        plt.plot(history.history['val_loss'], label='Validation Loss')
        plt.title(f'{model_name} - Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)

        # Métricas
        if 'accuracy' in history.history:
            plt.subplot(1, 3, 2)
            plt.plot(history.history['accuracy'], label='Training Accuracy')
            plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
            plt.title(f'{model_name} - Accuracy')
            plt.xlabel('Epoch')
            plt.ylabel('Accuracy')
            plt.legend()
            plt.grid(True)
        else:
            plt.subplot(1, 3, 2)
            plt.plot(history.history['mae'], label='Training MAE')
            plt.plot(history.history['val_mae'], label='Validation MAE')
            plt.title(f'{model_name} - MAE')
            plt.xlabel('Epoch')
            plt.ylabel('MAE')
            plt.legend()
            plt.grid(True)

        # Learning rate si está disponible
        if 'lr' in history.history:
            plt.subplot(1, 3, 3)
            plt.plot(history.history['lr'], label='Learning Rate')
            plt.title(f'{model_name} - Learning Rate')
            plt.xlabel('Epoch')
            plt.ylabel('Learning Rate')
            plt.legend()
            plt.grid(True)

        plt.tight_layout()
        plt.show()

    def generar_reporte_predicciones(self, df, resultados_predicciones):
        """Genera un reporte completo de las predicciones"""

        print("\n" + "=" * 60)
        print("REPORTE DE PREDICCIONES AVANZADAS")
        print("=" * 60)

        if 'ventas_predichas' in resultados_predicciones:
            ventas_pred = resultados_predicciones['ventas_predichas']
            print(f"\nPREDICCIONES DE VENTAS:")
            print(f"Promedio predicho: ${np.mean(ventas_pred):,.2f}")
            print(f"Rango: ${np.min(ventas_pred):,.2f} - ${np.max(ventas_pred):,.2f}")

        if 'ganancia_predicha' in resultados_predicciones:
            ganancia_pred = resultados_predicciones['ganancia_predicha']
            print(f"\nPREDICCIONES DE GANANCIA:")
            print(f"Promedio predicho: ${np.mean(ganancia_pred):,.2f}")
            print(f"Rango: ${np.min(ganancia_pred):,.2f} - ${np.max(ganancia_pred):,.2f}")

        if 'categoria_rendimiento' in resultados_predicciones:
            categorias = resultados_predicciones['categoria_rendimiento']
            print(f"\nDISTRIBUCIÓN DE RENDIMIENTO PREDICHO:")
            unique, counts = np.unique(categorias, return_counts=True)
            for cat, count in zip(unique, counts):
                pct = (count / len(categorias)) * 100
                print(f"{cat}: {count} casos ({pct:.1f}%)")


# Función principal de ejecución
def main():
    """Función principal para ejecutar el sistema de predicciones"""

    print("Inicializando Sistema de Predicciones Financieras con Deep Learning")
    print("=" * 70)

    # Crear instancia del predictor
    predictor = FinancialPredictor()

    # Cargar datos (ajusta la ruta según sea necesario)
    ruta_archivo = 'datos_financiero_procesado.csv'  # o 'csv/Financials.csv' para datos originales

    df = predictor.cargar_y_preparar_datos(ruta_archivo)

    if df is None:
        print("No se pudieron cargar los datos. Verifica la ruta del archivo.")
        return

    print(f"\nDatos preparados exitosamente: {df.shape}")
    print(f"Características creadas: {df.columns.tolist()}")

    # Definir targets para predicción
    target_columns = ['Ventas Netas', 'Ganancia']

    # Preparar datos para ML
    X_train, X_test, y_train, y_test, targets_scaled = predictor.preparar_datos_ml(
        df, target_columns, test_size=0.2
    )

    print(f"\nDatos divididos - Entrenamiento: {X_train.shape}, Prueba: {X_test.shape}")

    # Entrenar modelos
    print("\nIniciando entrenamiento de modelos...")

    # 1. Modelo de predicción de ventas
    modelo_ventas, history_ventas = predictor.entrenar_modelo_prediccion_ventas(
        X_train, y_train, X_test, y_test
    )

    # 2. Modelo de predicción de ganancia
    modelo_ganancia, history_ganancia = predictor.entrenar_modelo_prediccion_ganancia(
        X_train, y_train, X_test, y_test
    )

    # 3. Modelo de clasificación de rendimiento
    modelo_rendimiento, history_rendimiento = predictor.entrenar_modelo_clasificacion_rendimiento(
        X_train, y_train, X_test, y_test
    )

    print("\n¡Entrenamiento completado!")

    # Ejemplo de predicción con datos de prueba
    muestra_datos = df.sample(5)  # Tomar una muestra pequeña
    resultados = predictor.predecir_nuevos_datos(muestra_datos)

    # Generar reporte
    predictor.generar_reporte_predicciones(df, resultados)

    print(f"\nModelos entrenados y listos para usar:")
    print(f"- Predicción de Ventas: {type(predictor.models['ventas']).__name__}")
    print(f"- Predicción de Ganancia: {type(predictor.models['ganancia']).__name__}")
    print(f"- Clasificación de Rendimiento: {type(predictor.models['rendimiento']).__name__}")


if __name__ == "__main__":
    main()
