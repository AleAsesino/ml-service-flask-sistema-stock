import os
import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify

app = Flask(__name__)

# ---------------------------------------------------------
# 1. CARGA DE MODELOS Y ARTEFACTOS DE ENTRENAMIENTO
# ---------------------------------------------------------
BASE_DIR = os.path.dirname(__file__)

# Rutas actualizadas según la estructura de la imagen
RF_MODEL_PATH = os.path.join(BASE_DIR, 'model', 'randomForest', 'random_forest_regressor_model.joblib')
# Si el modelo RF dejó de ser un diccionario y ahora las columnas están separadas, 
# se cargará x_columns.joblib. Si sigue siendo diccionario, usaremos el mismo fallback.
RF_COLS_PATH = os.path.join(BASE_DIR, 'model', 'randomForest', 'x_columns.joblib')

LR_MODEL_PATH = os.path.join(BASE_DIR, 'model', 'regresion_lineal', 'modelo_regresion_lineal_ventas_bundle.joblib')

# Variables globales para Random Forest
model_rf = None
rf_x_columns = []

# Variables globales para Regresión Lineal
model_lr = None
lr_x_columns = []

# Cargar Random Forest
try:
    artefacto_rf = joblib.load(RF_MODEL_PATH)
    
    # Manejar el caso de si es un diccionario (bundle) o solo el modelo
    if isinstance(artefacto_rf, dict) and 'modelo_ventas' in artefacto_rf:
        model_rf = artefacto_rf['modelo_ventas']
        rf_x_columns = artefacto_rf['columnas_entrada']
    else:
        # Fallback por si están separados (basado en la imagen)
        model_rf = artefacto_rf
        rf_x_columns = joblib.load(RF_COLS_PATH)
        
    print("✅ Modelo Random Forest cargado correctamente.")
except Exception as e:
    print(f"❌ Error al cargar Random Forest: {e}")

# Cargar Regresión Lineal (Bundle)
try:
    artefacto_lr = joblib.load(LR_MODEL_PATH)
    
    # Al ser un bundle (según tu instrucción), extraemos del diccionario
    model_lr = artefacto_lr['modelo_ventas']
    lr_x_columns = artefacto_lr['columnas_entrada']
    
    print("✅ Modelo de Regresión Lineal cargado correctamente.")
except Exception as e:
    print(f"❌ Error al cargar Regresión Lineal: {e}")

# ---------------------------------------------------------
# 2. FUNCIONES AUXILIARES DE LIMPIEZA (Sin Cambios)
# ---------------------------------------------------------
def _parsear_fechas_mixtas(serie):
    texto = serie.astype('string').str.strip()
    resultado = pd.Series(pd.NaT, index=serie.index, dtype='datetime64[ns]')

    for formato in ('%Y-%m-%d', '%d/%m/%Y', '%m-%d-%Y'):
        pendientes = resultado.isna() & texto.notna()
        resultado.loc[pendientes] = pd.to_datetime(
            texto.loc[pendientes], format=formato, errors='coerce'
        )

    pendientes = resultado.isna() & texto.notna()
    resultado.loc[pendientes] = pd.to_datetime(
        texto.loc[pendientes], errors='coerce', dayfirst=True
    )
    return resultado

def _estandarizar_variantes_texto(serie):
    valores = serie.astype('string').str.strip().str.replace(r'\s+', ' ', regex=True)
    claves = valores.str.casefold()
    catalogo = (
        pd.DataFrame({'clave': claves, 'valor': valores})
        .dropna()
        .groupby('clave')['valor']
        .agg(lambda s: s.value_counts().index[0])
    )
    return claves.map(catalogo).astype('string')

def _moda_no_nula(serie):
    valores = serie.dropna()
    if valores.empty:
        return pd.NA
    moda = valores.mode()
    return moda.iloc[0] if not moda.empty else valores.iloc[0]

def limpiar_dataset_compras(data, requiere_target=False):
    df_limpio = data.copy()

    # 1) Encabezados y texto vacío
    df_limpio.columns = (
        df_limpio.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r'\s+', '_', regex=True)
    )
    columnas_texto = df_limpio.select_dtypes(include=['object', 'string']).columns
    for col in columnas_texto:
        df_limpio[col] = (
            df_limpio[col].astype('string')
            .str.strip()
            .str.replace(r'\s+', ' ', regex=True)
            .replace({'': pd.NA, 'nan': pd.NA, 'None': pd.NA, 'null': pd.NA})
        )

    # 2) Fechas con formatos mixtos
    for col in ['fecha_inicio_semana', 'fecha_lanzamiento']:
        if col in df_limpio.columns:
            df_limpio[col] = _parsear_fechas_mixtas(df_limpio[col])

    # 3) Duplicados exactos
    df_limpio = df_limpio.drop_duplicates(keep='first').copy()

    # 4) Estandarización de catálogo
    for col in ['nombre_juego', 'categoria', 'editorial']:
        if col in df_limpio.columns:
            df_limpio[col] = _estandarizar_variantes_texto(df_limpio[col])
            df_limpio[f'{col}_faltante'] = df_limpio[col].isna().astype('int8')
            if 'id_producto' in df_limpio.columns:
                referencia = df_limpio.groupby('id_producto')[col].transform(_moda_no_nula)
                df_limpio[col] = df_limpio[col].fillna(referencia)
            df_limpio[col] = df_limpio[col].fillna('Desconocido')

    # 5) Conversión segura de columnas numéricas
    columnas_numericas = [
        'precio_normal_usd', 'porcentaje_descuento', 'precio_venta_usd',
        'costo_unitario_usd', 'inventario_inicial', 'unidades_repuestas',
        'unidades_vendidas', 'unidades_devueltas', 'unidades_netasp',
        'inventario_final', 'dias_sin_stock', 'indice_popularidad',
        'valoracion_promedio_10', 'ingresos_netos_usd', 'costo_ventas_usd',
        'beneficio_bruto_usd', 'margen_bruto_pct'
    ]
    for col in columnas_numericas:
        if col in df_limpio.columns:
            df_limpio[col] = pd.to_numeric(df_limpio[col], errors='coerce')

    # 6) Precios y descuentos
    if 'precio_normal_usd' in df_limpio:
        df_limpio.loc[df_limpio['precio_normal_usd'].le(0), 'precio_normal_usd'] = np.nan

    if 'costo_unitario_usd' in df_limpio:
        df_limpio.loc[df_limpio['costo_unitario_usd'].lt(0), 'costo_unitario_usd'] = np.nan

    if 'porcentaje_descuento' in df_limpio:
        invalidos = ~df_limpio['porcentaje_descuento'].between(0, 100) & df_limpio['porcentaje_descuento'].notna()
        df_limpio.loc[invalidos, 'porcentaje_descuento'] = np.nan

    columnas_precio = {'precio_normal_usd', 'porcentaje_descuento', 'precio_venta_usd'}
    if columnas_precio.issubset(df_limpio.columns):
        precio_esperado = (
            df_limpio['precio_normal_usd'] * (1 - df_limpio['porcentaje_descuento'] / 100)
        ).round(2)
        corregible = precio_esperado.notna()
        precio_invalido = (
            df_limpio['precio_venta_usd'].isna()
            | df_limpio['precio_venta_usd'].le(0)
            | (df_limpio['precio_venta_usd'].sub(precio_esperado).abs() > 0.02)
        )
        corregidos = corregible & precio_invalido
        df_limpio.loc[corregidos, 'precio_venta_usd'] = precio_esperado.loc[corregidos]

    # 7) Popularidad y valoración
    rangos = {
        'indice_popularidad': (0, 100),
        'valoracion_promedio_10': (0, 10),
    }
    for col, (lim_inf, lim_sup) in rangos.items():
        if col in df_limpio.columns:
            fuera = ~df_limpio[col].between(lim_inf, lim_sup) & df_limpio[col].notna()
            df_limpio.loc[fuera, col] = np.nan
            df_limpio[f'{col}_imputado'] = df_limpio[col].isna().astype('int8')
            if 'id_producto' in df_limpio.columns:
                mediana_producto = df_limpio.groupby('id_producto')[col].transform('median')
                df_limpio[col] = df_limpio[col].fillna(mediana_producto)

    # 8) Inventario y movimientos no negativos
    columnas_no_negativas = [
        'inventario_inicial', 'unidades_repuestas', 'unidades_vendidas',
        'unidades_devueltas', 'inventario_final', 'dias_sin_stock'
    ]
    for col in columnas_no_negativas:
        if col in df_limpio.columns:
            df_limpio.loc[df_limpio[col].lt(0), col] = np.nan

    if {'unidades_vendidas', 'unidades_devueltas'}.issubset(df_limpio.columns):
        df_limpio['unidades_netasp'] = df_limpio['unidades_vendidas'] - df_limpio['unidades_devueltas']

    componentes_inventario = {
        'inventario_inicial', 'unidades_repuestas', 'unidades_vendidas',
        'unidades_devueltas', 'inventario_final'
    }
    if componentes_inventario.issubset(df_limpio.columns):
        inventario_calculado = (
            df_limpio['inventario_inicial']
            + df_limpio['unidades_repuestas']
            - df_limpio['unidades_vendidas']
            + df_limpio['unidades_devueltas']
        )
        componentes_validos = df_limpio[[
            'inventario_inicial', 'unidades_repuestas', 'unidades_vendidas', 'unidades_devueltas'
        ]].notna().all(axis=1)
        
        inconsistente = (
            componentes_validos & (
                df_limpio['inventario_final'].isna() | df_limpio['inventario_final'].ne(inventario_calculado)
            )
        )
        imposible = componentes_validos & inventario_calculado.lt(0)
        df_limpio['inventario_inconsistente'] = inconsistente.astype('int8')
        df_limpio['venta_inconsistente_stock'] = imposible.astype('int8')
        df_limpio.loc[inconsistente & ~imposible, 'inventario_final'] = inventario_calculado.loc[inconsistente & ~imposible]
        df_limpio.loc[imposible, 'inventario_final'] = np.nan

    # 9) Atípicos IQR por producto
    if {'id_producto', 'unidades_vendidas'}.issubset(df_limpio.columns):
        q1 = df_limpio.groupby('id_producto')['unidades_vendidas'].transform(lambda s: s.quantile(0.25))
        q3 = df_limpio.groupby('id_producto')['unidades_vendidas'].transform(lambda s: s.quantile(0.75))
        iqr = q3 - q1
        limite_inf = (q1 - 1.5 * iqr).clip(lower=0)
        limite_sup = q3 + 1.5 * iqr
        atipico = (
            df_limpio['unidades_vendidas'].notna()
            & ((df_limpio['unidades_vendidas'] < limite_inf) | (df_limpio['unidades_vendidas'] > limite_sup))
        )
        df_limpio['venta_atipica_iqr'] = atipico.astype('int8')

    # 10) Finanzas recalculadas
    base_financiera = {'unidades_netasp', 'precio_venta_usd', 'costo_unitario_usd'}
    if base_financiera.issubset(df_limpio.columns):
        df_limpio['ingresos_netos_usd'] = (df_limpio['unidades_netasp'] * df_limpio['precio_venta_usd']).round(2)
        df_limpio['costo_ventas_usd'] = (df_limpio['unidades_netasp'] * df_limpio['costo_unitario_usd']).round(2)
        df_limpio['beneficio_bruto_usd'] = (df_limpio['ingresos_netos_usd'] - df_limpio['costo_ventas_usd']).round(2)
        df_limpio['margen_bruto_pct'] = np.where(
            df_limpio['ingresos_netos_usd'] > 0,
            100 * df_limpio['beneficio_bruto_usd'] / df_limpio['ingresos_netos_usd'],
            0
        ).round(2)

    # 11) Eliminar filas sin clave ni fecha
    columnas_criticas = [col for col in ['id_producto', 'fecha_inicio_semana'] if col in df_limpio.columns]
    df_limpio = df_limpio.dropna(subset=columnas_criticas).copy()

    # 12) Agrupar duplicados
    if len(columnas_criticas) == 2:
        df_limpio['_puntaje_calidad'] = df_limpio.notna().sum(axis=1)
        if 'venta_inconsistente_stock' in df_limpio:
            df_limpio['_puntaje_calidad'] -= 10 * df_limpio['venta_inconsistente_stock']
        if 'inventario_inconsistente' in df_limpio:
            df_limpio['_puntaje_calidad'] -= 3 * df_limpio['inventario_inconsistente']

        df_limpio = (
            df_limpio.sort_values(columnas_criticas + ['_puntaje_calidad'], ascending=[True, True, False])
            .drop_duplicates(columnas_criticas, keep='first')
            .drop(columns='_puntaje_calidad')
        )

    return df_limpio.sort_values(['id_producto', 'fecha_inicio_semana']).reset_index(drop=True)

# ---------------------------------------------------------
# 3. INGENIERÍA DE CARACTERÍSTICAS (Sin Cambios)
# ---------------------------------------------------------
def crear_caracteristicas_ventas(data):
    features = data.copy().sort_values(['id_producto', 'fecha_inicio_semana'])
    grupo = features.groupby('id_producto', sort=False)

    fecha_objetivo = features['fecha_inicio_semana'] + pd.Timedelta(days=7)
    iso_objetivo = fecha_objetivo.dt.isocalendar()

    features['fecha_semana_objetivo'] = fecha_objetivo
    features['anio_iso_prediccion'] = iso_objetivo.year.astype('int16')
    features['semana_prediccion'] = iso_objetivo.week.astype('int16')
    features['mes_prediccion'] = fecha_objetivo.dt.month.astype('int8')
    features['trimestre_prediccion'] = fecha_objetivo.dt.quarter.astype('int8')

    features['semana_sin'] = np.sin(2 * np.pi * features['semana_prediccion'] / 52.18)
    features['semana_cos'] = np.cos(2 * np.pi * features['semana_prediccion'] / 52.18)
    features['mes_sin'] = np.sin(2 * np.pi * features['mes_prediccion'] / 12)
    features['mes_cos'] = np.cos(2 * np.pi * features['mes_prediccion'] / 12)

    if 'fecha_lanzamiento' in features.columns:
        features['antiguedad_producto_dias'] = (
            fecha_objetivo - features['fecha_lanzamiento']
        ).dt.days.clip(lower=0)

    features['ventas_semana_actual'] = features['unidades_vendidas']
    features['ventas_semana_anterior'] = grupo['unidades_vendidas'].shift(1)
    features['ventas_hace_2s'] = grupo['unidades_vendidas'].shift(2)
    features['ventas_hace_4s'] = grupo['unidades_vendidas'].shift(4)
    features['ventas_hace_12s'] = grupo['unidades_vendidas'].shift(12)

    features['ventas_media_4s'] = grupo['unidades_vendidas'].transform(lambda s: s.rolling(4, min_periods=1).mean())
    features['ventas_media_12s'] = grupo['unidades_vendidas'].transform(lambda s: s.rolling(12, min_periods=1).mean())
    features['ventas_std_4s'] = grupo['unidades_vendidas'].transform(lambda s: s.rolling(4, min_periods=2).std())
    features['ventas_max_4s'] = grupo['unidades_vendidas'].transform(lambda s: s.rolling(4, min_periods=1).max())
    features['ventas_min_4s'] = grupo['unidades_vendidas'].transform(lambda s: s.rolling(4, min_periods=1).min())
    features['tendencia_ventas_4s'] = features['ventas_semana_actual'] - features['ventas_media_4s']

    if 'precio_venta_usd' in features.columns:
        precio_anterior = grupo['precio_venta_usd'].shift(1)
        features['variacion_precio_pct'] = (
            100 * (features['precio_venta_usd'] - precio_anterior) / precio_anterior.replace(0, np.nan)
        )

    if {'inventario_final', 'ventas_media_4s'}.issubset(features.columns):
        features['cobertura_stock_historica'] = (
            features['inventario_final'] / features['ventas_media_4s'].replace(0, np.nan)
        ).clip(upper=52)

    if 'dias_sin_stock' in features.columns:
        features['hubo_quiebre_stock_actual'] = (features['dias_sin_stock'] > 0).astype('int8')

    return features

# ---------------------------------------------------------
# 4. PREPROCESAMIENTO COMPLETO PARA INFERENCIA
# ---------------------------------------------------------
def preprocess_for_prediction(raw_df, target_x_columns):
    # 1. Limpieza inicial
    df_limpio = limpiar_dataset_compras(raw_df, requiere_target=False)

    # 2. Generar variables temporales y de lag
    df_modelo = crear_caracteristicas_ventas(df_limpio)

    # 3. Eliminar columnas no necesarias en inferencia
    columnas_a_eliminar = [
        'id_registro', 'nombre_juego', 'fecha_inicio_semana',
        'fecha_semana_objetivo', 'fecha_lanzamiento', 'ventas_semana_siguiente',
        'anio_iso', 'numero_semana_iso', 'mes', 'trimestre',
        'unidades_netasp', 'ingresos_netos_usd', 'costo_ventas_usd',
        'beneficio_bruto_usd', 'margen_bruto_pct', 'codigo_calibracion_anual'
    ]
    X_processed = df_modelo.drop(columns=columnas_a_eliminar, errors='ignore')

    # 4. Normalizar columnas categóricas como tipos compatibles
    columnas_categoricas = X_processed.select_dtypes(include=['object', 'string', 'category']).columns.tolist()
    for col in columnas_categoricas:
        X_processed[col] = X_processed[col].astype('object').where(X_processed[col].notna(), np.nan)

    # 5. One-Hot Encoding
    X_processed = pd.get_dummies(X_processed, columns=columnas_categoricas, drop_first=True)

    # 6. Alineación de columnas con las esperadas por el modelo en entrenamiento
    missing_cols = set(target_x_columns) - set(X_processed.columns)
    for c in missing_cols:
        X_processed[c] = 0

    # Retornar exactamente con las columnas y orden con el que fue entrenado el modelo respectivo
    return X_processed[target_x_columns].copy()

# ---------------------------------------------------------
# 5. LÓGICA COMPARTIDA Y ENDPOINTS HTTP
# ---------------------------------------------------------

def _ejecutar_prediccion(modelo, columnas_esperadas):
    """Función centralizada para procesar la petición y devolver predicciones"""
    if modelo is None:
        return jsonify({'error': 'El modelo no está disponible o no se cargó correctamente.'}), 500

    json_data = request.get_json()

    if not json_data:
        return jsonify({'error': 'No se recibieron datos JSON válidos.'}), 400

    try:
        if isinstance(json_data, dict):
            raw_df = pd.DataFrame([json_data])
        elif isinstance(json_data, list):
            raw_df = pd.DataFrame(json_data)
        else:
            return jsonify({'error': 'Estructura JSON no soportada.'}), 400

        # Preprocesar datos usando las columnas que requiere el modelo específico
        X_ready = preprocess_for_prediction(raw_df, columnas_esperadas)

        # Realizar predicciones
        predictions = modelo.predict(X_ready)

        return jsonify({
            'status': 'success',
            'predictions': predictions.tolist()
        }), 200

    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': f'Error al procesar la predicción: {str(e)}'
        }), 500


@app.route('/predict/random_forest', methods=['POST'])
def predict_rf():
    """Endpoint exclusivo para el modelo de Random Forest"""
    return _ejecutar_prediccion(model_rf, rf_x_columns)

@app.route('/predict/regresion_lineal', methods=['POST'])
def predict_lr():
    """Endpoint exclusivo para el modelo de Regresión Lineal"""
    return _ejecutar_prediccion(model_lr, lr_x_columns)


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)