"""
Script de Analisis Profundo de Resultados
Comparacion ARIMA vs Elastic Net para Pronostico del PBI Peru

Este script:
1. Carga todos los datos y modelos guardados
2. Calcula metricas exhaustivas de comparacion
3. Exporta graficos a carpeta RESULTADOS/
4. Exporta valores numericos a resultados_numericos.txt

Los valores numericos permiten interpretacion sin ver graficos
"""

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from datetime import datetime

# Configuracion de estilo
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette('husl')
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12

# Crear carpeta para resultados
RESULTS_DIR = '../RESULTADOS'
os.makedirs(RESULTS_DIR, exist_ok=True)

# ============================================================================
# FUNCIONES DE METRICAS
# ============================================================================

def calcular_rmse(y_real, y_pred):
    """Raiz del Error Cuadratico Medio"""
    return np.sqrt(np.mean((y_real - y_pred) ** 2))

def calcular_mae(y_real, y_pred):
    """Error Absoluto Medio"""
    return np.mean(np.abs(y_real - y_pred))

def calcular_mape(y_real, y_pred):
    """Error Porcentual Absoluto Medio"""
    mask = y_real != 0
    return np.mean(np.abs((y_real[mask] - y_pred[mask]) / y_real[mask])) * 100

def calcular_theil_u(y_real, y_pred):
    """Coeficiente U de Theil con descomposicion"""
    n = len(y_real)
    
    # RMSE del modelo
    mse = np.mean((y_real - y_pred) ** 2)
    rmse = np.sqrt(mse)
    
    # RMSE del modelo naive (prediccion = valor anterior)
    y_naive = np.roll(y_real, 1)
    y_naive[0] = y_real[0]
    mse_naive = np.mean((y_real[1:] - y_naive[1:]) ** 2)
    rmse_naive = np.sqrt(mse_naive)
    
    # Theil U
    theil_u = rmse / rmse_naive if rmse_naive != 0 else np.inf
    
    # Descomposicion del error
    mean_real = np.mean(y_real)
    mean_pred = np.mean(y_pred)
    std_real = np.std(y_real)
    std_pred = np.std(y_pred)
    corr = np.corrcoef(y_real, y_pred)[0, 1]
    
    # Proporciones de sesgo, varianza y covarianza
    u_m = (mean_real - mean_pred) ** 2 / mse  # Sesgo
    u_s = (std_real - std_pred) ** 2 / mse     # Varianza
    u_c = 2 * (1 - corr) * std_real * std_pred / mse  # Covarianza
    
    return {
        'theil_u': theil_u,
        'u_m_sesgo': u_m,
        'u_s_varianza': u_s,
        'u_c_covarianza': u_c,
        'rmse_modelo': rmse,
        'rmse_naive': rmse_naive
    }

def calcular_exactitud_direccional(y_real, y_pred):
    """Porcentaje de aciertos en la direccion del cambio"""
    cambio_real = np.diff(y_real)
    cambio_pred = np.diff(y_pred)
    
    # Direccion correcta si ambos tienen el mismo signo
    direccion_correcta = np.sign(cambio_real) == np.sign(cambio_pred)
    exactitud = np.mean(direccion_correcta) * 100
    
    return {
        'exactitud_pct': exactitud,
        'aciertos': np.sum(direccion_correcta),
        'total': len(direccion_correcta)
    }

def test_diebold_mariano(y_real, pred1, pred2, h=1):
    """Test de Diebold-Mariano para comparar modelos"""
    e1 = y_real - pred1
    e2 = y_real - pred2
    
    # Diferencia de perdidas cuadraticas
    d = e1**2 - e2**2
    
    # Estadistico DM
    mean_d = np.mean(d)
    var_d = np.var(d, ddof=1)
    
    # Autocorrelacion para ajuste de Newey-West
    T = len(d)
    
    # Varianza de largo plazo (Newey-West con h-1 lags)
    gamma_0 = np.var(d, ddof=1)
    gamma_sum = 0
    for k in range(1, h):
        gamma_k = np.cov(d[k:], d[:-k])[0, 1]
        gamma_sum += 2 * (1 - k/h) * gamma_k
    
    var_lp = gamma_0 + gamma_sum
    se = np.sqrt(var_lp / T) if var_lp > 0 else np.sqrt(gamma_0 / T)
    
    dm_stat = mean_d / se if se > 0 else 0
    
    # P-value (dos colas)
    p_value = 2 * (1 - stats.t.cdf(np.abs(dm_stat), df=T-1))
    
    return {
        'dm_statistic': dm_stat,
        'p_value': p_value,
        'mean_loss_diff': mean_d,
        'se': se,
        'conclusion': 'significativo' if p_value < 0.05 else 'no_significativo'
    }

def test_ljung_box(residuos, lags=12):
    """Test de Ljung-Box para autocorrelacion de residuos"""
    n = len(residuos)
    acf_vals = []
    
    for k in range(1, lags + 1):
        if k < n:
            acf_k = np.corrcoef(residuos[k:], residuos[:-k])[0, 1]
            acf_vals.append(acf_k)
    
    # Estadistico Q de Ljung-Box
    Q = n * (n + 2) * sum([(acf**2) / (n - k - 1) for k, acf in enumerate(acf_vals)])
    
    # P-value (chi-cuadrado)
    p_value = 1 - stats.chi2.cdf(Q, df=lags)
    
    return {
        'q_statistic': Q,
        'p_value': p_value,
        'lags': lags,
        'conclusion': 'ruido_blanco' if p_value > 0.05 else 'autocorrelacion'
    }

def test_normalidad_jarque_bera(residuos):
    """Test de Jarque-Bera para normalidad de residuos"""
    n = len(residuos)
    media = np.mean(residuos)
    std = np.std(residuos, ddof=1)
    
    # Skewness y Kurtosis
    skewness = stats.skew(residuos)
    kurtosis = stats.kurtosis(residuos)  # Exceso de kurtosis
    
    # Estadistico JB
    jb = (n / 6) * (skewness**2 + (kurtosis**2) / 4)
    
    # P-value (chi-cuadrado con 2 gl)
    p_value = 1 - stats.chi2.cdf(jb, df=2)
    
    return {
        'jb_statistic': jb,
        'p_value': p_value,
        'skewness': skewness,
        'kurtosis': kurtosis,
        'conclusion': 'normal' if p_value > 0.05 else 'no_normal'
    }

# ============================================================================
# METRICAS ADICIONALES
# ============================================================================

def calcular_mse(y_real, y_pred):
    """Error Cuadratico Medio"""
    return np.mean((y_real - y_pred) ** 2)

def calcular_medae(y_real, y_pred):
    """Error Absoluto Mediano - robusto a outliers"""
    return np.median(np.abs(y_real - y_pred))

def calcular_smape(y_real, y_pred):
    """Error Porcentual Absoluto Simetrico Medio"""
    numerador = np.abs(y_real - y_pred)
    denominador = (np.abs(y_real) + np.abs(y_pred)) / 2
    mask = denominador != 0
    return np.mean(numerador[mask] / denominador[mask]) * 100

def calcular_mase(y_real, y_pred, y_train):
    """Error Absoluto Escalado Medio (MASE)
    MASE < 1 indica mejor desempeño que naive
    """
    # Error del modelo
    mae_modelo = np.mean(np.abs(y_real - y_pred))
    
    # Error del modelo naive en training (walk-forward)
    n = len(y_train)
    mae_naive = np.mean(np.abs(np.diff(y_train)))
    
    return mae_modelo / mae_naive if mae_naive != 0 else np.inf

def calcular_max_error(y_real, y_pred):
    """Error Maximo Absoluto"""
    errores = np.abs(y_real - y_pred)
    return {
        'max_error': np.max(errores),
        'idx_max_error': np.argmax(errores),
        'min_error': np.min(errores),
        'percentil_95': np.percentile(errores, 95),
        'percentil_99': np.percentile(errores, 99)
    }

def calcular_tracking_signal(y_real, y_pred):
    """Tracking Signal - detecta sesgo sistematico"""
    errores = y_real - y_pred
    error_acumulado = np.cumsum(errores)
    mad = np.mean(np.abs(errores))
    
    # Tracking signal = error acumulado / MAD
    ts = error_acumulado[-1] / mad if mad != 0 else 0
    
    # |TS| > 4 indica sesgo significativo
    return {
        'tracking_signal': ts,
        'error_acumulado': error_acumulado[-1],
        'mad': mad,
        'tiene_sesgo': np.abs(ts) > 4
    }

def calcular_coef_variacion_error(y_real, y_pred):
    """Coeficiente de Variacion del Error"""
    errores = y_real - y_pred
    std_error = np.std(errores)
    media_abs = np.mean(np.abs(y_real))
    return (std_error / media_abs) * 100 if media_abs != 0 else np.inf

def calcular_ratio_varianzas(y_real, y_pred):
    """Ratio de Varianzas (prediccion vs real)
    Idealmente cercano a 1
    """
    var_pred = np.var(y_pred)
    var_real = np.var(y_real)
    return var_pred / var_real if var_real != 0 else np.inf

def test_durbin_watson(residuos):
    """Test de Durbin-Watson para autocorrelacion de orden 1
    DW ~ 2: no autocorrelacion
    DW < 2: autocorrelacion positiva
    DW > 2: autocorrelacion negativa
    """
    n = len(residuos)
    diff_residuos = np.diff(residuos)
    
    suma_diff_sq = np.sum(diff_residuos ** 2)
    suma_res_sq = np.sum(residuos ** 2)
    
    dw = suma_diff_sq / suma_res_sq if suma_res_sq != 0 else 2
    
    # Interpretacion aproximada
    if dw < 1.5:
        conclusion = 'autocorr_positiva'
    elif dw > 2.5:
        conclusion = 'autocorr_negativa'
    else:
        conclusion = 'sin_autocorr'
    
    return {
        'dw_statistic': dw,
        'conclusion': conclusion
    }

def calcular_r2_ajustado(y_real, y_pred, n_predictores):
    """R-cuadrado Ajustado por numero de predictores"""
    n = len(y_real)
    ss_res = np.sum((y_real - y_pred) ** 2)
    ss_tot = np.sum((y_real - np.mean(y_real)) ** 2)
    
    r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
    r2_adj = 1 - ((1 - r2) * (n - 1) / (n - n_predictores - 1))
    
    return {
        'r2': r2,
        'r2_ajustado': r2_adj,
        'ss_residual': ss_res,
        'ss_total': ss_tot
    }

def calcular_intervalos_confianza(y_real, y_pred, nivel=0.95):
    """Calcula cobertura de intervalos de confianza"""
    residuos = y_real - y_pred
    std_res = np.std(residuos)
    
    z = stats.norm.ppf((1 + nivel) / 2)
    
    # Intervalo de prediccion
    lower = y_pred - z * std_res
    upper = y_pred + z * std_res
    
    # Cobertura: % de valores reales dentro del intervalo
    dentro = (y_real >= lower) & (y_real <= upper)
    cobertura = np.mean(dentro) * 100
    
    # Ancho promedio del intervalo
    ancho_promedio = np.mean(upper - lower)
    
    return {
        'cobertura_pct': cobertura,
        'nivel_confianza': nivel * 100,
        'ancho_promedio': ancho_promedio,
        'std_residuos': std_res
    }

def analisis_por_periodo(y_real, y_pred, fechas=None):
    """Analiza rendimiento por periodos economicos"""
    n = len(y_real)
    
    # Si no hay fechas, dividir en cuartiles
    if fechas is None:
        cuartil = n // 4
        periodos = {
            'Q1 (inicio)': (0, cuartil),
            'Q2': (cuartil, 2*cuartil),
            'Q3': (2*cuartil, 3*cuartil),
            'Q4 (fin)': (3*cuartil, n)
        }
    else:
        # Periodos economicos relevantes para Peru
        periodos = {
            'Pre_COVID': (0, int(n * 0.3)),
            'COVID': (int(n * 0.3), int(n * 0.5)),
            'Post_COVID': (int(n * 0.5), int(n * 0.7)),
            'Recuperacion': (int(n * 0.7), n)
        }
    
    resultados = {}
    for nombre, (inicio, fin) in periodos.items():
        if fin > inicio:
            y_r = y_real[inicio:fin]
            y_p = y_pred[inicio:fin]
            resultados[nombre] = {
                'n_obs': fin - inicio,
                'rmse': calcular_rmse(y_r, y_p),
                'mae': calcular_mae(y_r, y_p),
                'correlacion': np.corrcoef(y_r, y_p)[0, 1] if len(y_r) > 1 else 0
            }
    
    return resultados

# ============================================================================
# CARGA DE DATOS
# ============================================================================

def cargar_datos():
    """Carga todos los datos necesarios"""
    datos = {}
    
    # Predicciones ARIMA
    try:
        pred_arima = pd.read_csv('predicciones_arima.csv')
        datos['pred_arima'] = pred_arima
        print("OK: Cargado predicciones_arima.csv")
    except Exception as e:
        print(f"ADVERTENCIA: No se pudo cargar predicciones_arima.csv - {e}")
    
    # Predicciones Elastic Net
    try:
        pred_en_test = pd.read_csv('predicciones_elastic_net_test.csv')
        datos['pred_en_test'] = pred_en_test
        print("OK: Cargado predicciones_elastic_net_test.csv")
    except Exception as e:
        print(f"ADVERTENCIA: No se pudo cargar predicciones_elastic_net_test.csv - {e}")
    
    # Datos de entrenamiento y prueba
    try:
        y_train = pd.read_csv('../DATA/elastic_net_y_train.csv')
        y_test = pd.read_csv('../DATA/elastic_net_y_test.csv')
        datos['y_train'] = y_train
        datos['y_test'] = y_test
        print("OK: Cargado y_train y y_test")
    except Exception as e:
        print(f"ADVERTENCIA: No se pudieron cargar datos de train/test - {e}")
    
    # Metricas guardadas
    try:
        with open('metricas_elastic_net.pkl', 'rb') as f:
            datos['metricas_en'] = pickle.load(f)
        print("OK: Cargado metricas_elastic_net.pkl")
    except Exception as e:
        print(f"ADVERTENCIA: No se pudo cargar metricas_elastic_net.pkl - {e}")
    
    # Modelo Elastic Net
    try:
        with open('mejor_modelo_elastic_net.pkl', 'rb') as f:
            datos['modelo_en'] = pickle.load(f)
        print("OK: Cargado mejor_modelo_elastic_net.pkl")
    except Exception as e:
        print(f"ADVERTENCIA: No se pudo cargar mejor_modelo_elastic_net.pkl - {e}")
    
    # Validacion cruzada Elastic Net
    try:
        cv_en = pd.read_csv('resultados_validacion_cruzada_elastic_net.csv')
        datos['cv_en'] = cv_en
        print("OK: Cargado resultados_validacion_cruzada_elastic_net.csv")
    except Exception as e:
        print(f"ADVERTENCIA: No se pudo cargar resultados_validacion_cruzada_elastic_net.csv - {e}")
    
    return datos

# ============================================================================
# ANALISIS Y EXPORTACION
# ============================================================================

def analizar_y_exportar():
    """Funcion principal de analisis"""
    
    # Archivo de salida para valores numericos
    txt_output = []
    txt_output.append("=" * 80)
    txt_output.append("RESULTADOS NUMERICOS - COMPARACION ARIMA vs ELASTIC NET")
    txt_output.append(f"Generado: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    txt_output.append("=" * 80)
    txt_output.append("")
    
    # Cargar datos
    datos = cargar_datos()
    
    if 'pred_en_test' not in datos:
        print("ERROR: Datos insuficientes para analisis")
        return
    
    # Extraer series - Elastic Net tiene y_real y y_pred
    pred_en_df = datos['pred_en_test']
    if 'y_real' in pred_en_df.columns and 'y_pred' in pred_en_df.columns:
        y_test = pred_en_df['y_real'].values
        pred_en = pred_en_df['y_pred'].values
    else:
        print(f"ERROR: Columnas inesperadas en pred_en_test: {pred_en_df.columns.tolist()}")
        return
    
    # ARIMA tiene fecha, prediccion, residual
    if 'pred_arima' in datos:
        pred_arima_df = datos['pred_arima']
        if 'prediccion' in pred_arima_df.columns:
            pred_arima = pred_arima_df['prediccion'].values
        else:
            # Buscar columna que contenga prediccion
            pred_cols = [c for c in pred_arima_df.columns if 'pred' in c.lower()]
            if pred_cols:
                pred_arima = pred_arima_df[pred_cols[0]].values
            else:
                print(f"ERROR: No se encontro columna de prediccion en ARIMA: {pred_arima_df.columns.tolist()}")
                return
    else:
        print("ERROR: No hay predicciones ARIMA")
        return
    
    # Asegurar misma longitud
    min_len = min(len(y_test), len(pred_en), len(pred_arima))
    y_test = y_test[:min_len]
    pred_en = pred_en[:min_len]
    pred_arima = pred_arima[:min_len]
    
    # Calcular residuos temprano (necesarios para varias metricas)
    residuos_arima = y_test - pred_arima
    residuos_en = y_test - pred_en
    
    # ========================================================================
    # 1. METRICAS PRINCIPALES
    # ========================================================================
    txt_output.append("\n" + "=" * 80)
    txt_output.append("SECCION 1: METRICAS PRINCIPALES DE ERROR")
    txt_output.append("=" * 80)
    
    # RMSE
    rmse_arima = calcular_rmse(y_test, pred_arima)
    rmse_en = calcular_rmse(y_test, pred_en)
    mejora_rmse = (rmse_arima - rmse_en) / rmse_arima * 100
    
    txt_output.append(f"\nRMSE_ARIMA = {rmse_arima:.6f}")
    txt_output.append(f"RMSE_ELASTIC_NET = {rmse_en:.6f}")
    txt_output.append(f"MEJORA_RMSE_PCT = {mejora_rmse:.2f}")
    
    # MAE
    mae_arima = calcular_mae(y_test, pred_arima)
    mae_en = calcular_mae(y_test, pred_en)
    mejora_mae = (mae_arima - mae_en) / mae_arima * 100
    
    txt_output.append(f"\nMAE_ARIMA = {mae_arima:.6f}")
    txt_output.append(f"MAE_ELASTIC_NET = {mae_en:.6f}")
    txt_output.append(f"MEJORA_MAE_PCT = {mejora_mae:.2f}")
    
    # MAPE
    mape_arima = calcular_mape(y_test, pred_arima)
    mape_en = calcular_mape(y_test, pred_en)
    
    txt_output.append(f"\nMAPE_ARIMA = {mape_arima:.2f}")
    txt_output.append(f"MAPE_ELASTIC_NET = {mape_en:.2f}")
    
    # MSE
    mse_arima = calcular_mse(y_test, pred_arima)
    mse_en = calcular_mse(y_test, pred_en)
    
    txt_output.append(f"\nMSE_ARIMA = {mse_arima:.6f}")
    txt_output.append(f"MSE_ELASTIC_NET = {mse_en:.6f}")
    
    # MedAE (Error Absoluto Mediano)
    medae_arima = calcular_medae(y_test, pred_arima)
    medae_en = calcular_medae(y_test, pred_en)
    
    txt_output.append(f"\nMEDAE_ARIMA = {medae_arima:.6f}")
    txt_output.append(f"MEDAE_ELASTIC_NET = {medae_en:.6f}")
    
    # SMAPE
    smape_arima = calcular_smape(y_test, pred_arima)
    smape_en = calcular_smape(y_test, pred_en)
    
    txt_output.append(f"\nSMAPE_ARIMA = {smape_arima:.2f}")
    txt_output.append(f"SMAPE_ELASTIC_NET = {smape_en:.2f}")
    
    # MASE (necesita datos de training)
    if 'y_train' in datos:
        y_train_vals = datos['y_train'].values.flatten()
        mase_arima = calcular_mase(y_test, pred_arima, y_train_vals)
        mase_en = calcular_mase(y_test, pred_en, y_train_vals)
        
        txt_output.append(f"\nMASE_ARIMA = {mase_arima:.6f}")
        txt_output.append(f"MASE_ELASTIC_NET = {mase_en:.6f}")
        txt_output.append(f"NOTA: MASE < 1 indica mejor que modelo naive")
    
    # Max Error y Percentiles
    maxerr_arima = calcular_max_error(y_test, pred_arima)
    maxerr_en = calcular_max_error(y_test, pred_en)
    
    txt_output.append(f"\n[ERRORES EXTREMOS - ARIMA]")
    txt_output.append(f"MAX_ERROR = {maxerr_arima['max_error']:.6f}")
    txt_output.append(f"MIN_ERROR = {maxerr_arima['min_error']:.6f}")
    txt_output.append(f"PERCENTIL_95 = {maxerr_arima['percentil_95']:.6f}")
    txt_output.append(f"PERCENTIL_99 = {maxerr_arima['percentil_99']:.6f}")
    
    txt_output.append(f"\n[ERRORES EXTREMOS - ELASTIC NET]")
    txt_output.append(f"MAX_ERROR = {maxerr_en['max_error']:.6f}")
    txt_output.append(f"MIN_ERROR = {maxerr_en['min_error']:.6f}")
    txt_output.append(f"PERCENTIL_95 = {maxerr_en['percentil_95']:.6f}")
    txt_output.append(f"PERCENTIL_99 = {maxerr_en['percentil_99']:.6f}")
    
    # Tracking Signal
    ts_arima = calcular_tracking_signal(y_test, pred_arima)
    ts_en = calcular_tracking_signal(y_test, pred_en)
    
    txt_output.append(f"\n[TRACKING SIGNAL - ARIMA]")
    txt_output.append(f"TRACKING_SIGNAL = {ts_arima['tracking_signal']:.6f}")
    txt_output.append(f"ERROR_ACUMULADO = {ts_arima['error_acumulado']:.6f}")
    txt_output.append(f"TIENE_SESGO = {ts_arima['tiene_sesgo']}")
    
    txt_output.append(f"\n[TRACKING SIGNAL - ELASTIC NET]")
    txt_output.append(f"TRACKING_SIGNAL = {ts_en['tracking_signal']:.6f}")
    txt_output.append(f"ERROR_ACUMULADO = {ts_en['error_acumulado']:.6f}")
    txt_output.append(f"TIENE_SESGO = {ts_en['tiene_sesgo']}")
    
    # Coef Variacion del Error
    cve_arima = calcular_coef_variacion_error(y_test, pred_arima)
    cve_en = calcular_coef_variacion_error(y_test, pred_en)
    
    txt_output.append(f"\nCOEF_VAR_ERROR_ARIMA = {cve_arima:.2f}")
    txt_output.append(f"COEF_VAR_ERROR_EN = {cve_en:.2f}")
    
    # Ratio de Varianzas
    rv_arima = calcular_ratio_varianzas(y_test, pred_arima)
    rv_en = calcular_ratio_varianzas(y_test, pred_en)
    
    txt_output.append(f"\nRATIO_VARIANZAS_ARIMA = {rv_arima:.6f}")
    txt_output.append(f"RATIO_VARIANZAS_EN = {rv_en:.6f}")
    txt_output.append(f"NOTA: Ratio cercano a 1 indica buena captura de volatilidad")
    
    # Durbin-Watson
    dw_arima = test_durbin_watson(residuos_arima)
    dw_en = test_durbin_watson(residuos_en)
    
    txt_output.append(f"\n[DURBIN-WATSON - ARIMA]")
    txt_output.append(f"DW_STATISTIC = {dw_arima['dw_statistic']:.6f}")
    txt_output.append(f"CONCLUSION = {dw_arima['conclusion']}")
    
    txt_output.append(f"\n[DURBIN-WATSON - ELASTIC NET]")
    txt_output.append(f"DW_STATISTIC = {dw_en['dw_statistic']:.6f}")
    txt_output.append(f"CONCLUSION = {dw_en['conclusion']}")
    txt_output.append(f"NOTA: DW ~ 2 indica ausencia de autocorrelacion")
    
    # R² Ajustado (asumiendo 1 predictor para ARIMA y varios para EN)
    r2_adj_arima = calcular_r2_ajustado(y_test, pred_arima, n_predictores=1)
    r2_adj_en = calcular_r2_ajustado(y_test, pred_en, n_predictores=5)  # Ajustar según modelo EN
    
    txt_output.append(f"\n[R-CUADRADO AJUSTADO - ARIMA]")
    txt_output.append(f"R2 = {r2_adj_arima['r2']:.6f}")
    txt_output.append(f"R2_AJUSTADO = {r2_adj_arima['r2_ajustado']:.6f}")
    
    txt_output.append(f"\n[R-CUADRADO AJUSTADO - ELASTIC NET]")
    txt_output.append(f"R2 = {r2_adj_en['r2']:.6f}")
    txt_output.append(f"R2_AJUSTADO = {r2_adj_en['r2_ajustado']:.6f}")
    
    # Intervalos de Confianza (95%)
    ic_arima = calcular_intervalos_confianza(y_test, pred_arima, nivel=0.95)
    ic_en = calcular_intervalos_confianza(y_test, pred_en, nivel=0.95)
    
    txt_output.append(f"\n[INTERVALOS DE CONFIANZA 95% - ARIMA]")
    txt_output.append(f"COBERTURA_PCT = {ic_arima['cobertura_pct']:.2f}")
    txt_output.append(f"ANCHO_PROMEDIO = {ic_arima['ancho_promedio']:.6f}")
    txt_output.append(f"STD_RESIDUOS = {ic_arima['std_residuos']:.6f}")
    
    txt_output.append(f"\n[INTERVALOS DE CONFIANZA 95% - ELASTIC NET]")
    txt_output.append(f"COBERTURA_PCT = {ic_en['cobertura_pct']:.2f}")
    txt_output.append(f"ANCHO_PROMEDIO = {ic_en['ancho_promedio']:.6f}")
    txt_output.append(f"STD_RESIDUOS = {ic_en['std_residuos']:.6f}")
    txt_output.append(f"NOTA: Cobertura esperada ~ {ic_arima['nivel_confianza']:.0f}% para intervalo de confianza")
    
    # Grafico 1: Barras de metricas
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Comparacion de Metricas de Error - ARIMA vs Elastic Net', fontsize=14, fontweight='bold')
    
    modelos = ['ARIMA', 'Elastic Net']
    colores = ['#3498db', '#e74c3c']
    
    # RMSE
    ax = axes[0, 0]
    bars = ax.bar(modelos, [rmse_arima, rmse_en], color=colores, width=0.6, edgecolor='black')
    ax.set_ylabel('RMSE')
    ax.set_title('Error Cuadratico Medio (menor es mejor)')
    ax.grid(axis='y', alpha=0.3)
    for bar, val in zip(bars, [rmse_arima, rmse_en]):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height(), f'{val:.4f}',
                ha='center', va='bottom', fontweight='bold')
    
    # MAE
    ax = axes[0, 1]
    bars = ax.bar(modelos, [mae_arima, mae_en], color=colores, width=0.6, edgecolor='black')
    ax.set_ylabel('MAE')
    ax.set_title('Error Absoluto Medio (menor es mejor)')
    ax.grid(axis='y', alpha=0.3)
    for bar, val in zip(bars, [mae_arima, mae_en]):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height(), f'{val:.4f}',
                ha='center', va='bottom', fontweight='bold')
    
    # MAPE
    ax = axes[1, 0]
    bars = ax.bar(modelos, [mape_arima, mape_en], color=colores, width=0.6, edgecolor='black')
    ax.set_ylabel('MAPE (%)')
    ax.set_title('Error Porcentual Absoluto Medio (menor es mejor)')
    ax.grid(axis='y', alpha=0.3)
    for bar, val in zip(bars, [mape_arima, mape_en]):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height(), f'{val:.2f}%',
                ha='center', va='bottom', fontweight='bold')
    
    # Mejora porcentual
    ax = axes[1, 1]
    mejoras = [mejora_rmse, mejora_mae]
    bars = ax.bar(['RMSE', 'MAE'], mejoras, color='#27ae60', width=0.6, edgecolor='black')
    ax.set_ylabel('Mejora (%)')
    ax.set_title('Reduccion de Error: Elastic Net vs ARIMA')
    ax.grid(axis='y', alpha=0.3)
    for bar, val in zip(bars, mejoras):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height(), f'{val:.1f}%',
                ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/fig1_metricas_principales.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # ========================================================================
    # 2. THEIL U Y DESCOMPOSICION
    # ========================================================================
    txt_output.append("\n" + "=" * 80)
    txt_output.append("SECCION 2: COEFICIENTE U DE THEIL Y DESCOMPOSICION")
    txt_output.append("=" * 80)
    
    theil_arima = calcular_theil_u(y_test, pred_arima)
    theil_en = calcular_theil_u(y_test, pred_en)
    
    txt_output.append(f"\n[ARIMA]")
    txt_output.append(f"THEIL_U = {theil_arima['theil_u']:.6f}")
    txt_output.append(f"U_M_SESGO = {theil_arima['u_m_sesgo']:.6f}")
    txt_output.append(f"U_S_VARIANZA = {theil_arima['u_s_varianza']:.6f}")
    txt_output.append(f"U_C_COVARIANZA = {theil_arima['u_c_covarianza']:.6f}")
    
    txt_output.append(f"\n[ELASTIC NET]")
    txt_output.append(f"THEIL_U = {theil_en['theil_u']:.6f}")
    txt_output.append(f"U_M_SESGO = {theil_en['u_m_sesgo']:.6f}")
    txt_output.append(f"U_S_VARIANZA = {theil_en['u_s_varianza']:.6f}")
    txt_output.append(f"U_C_COVARIANZA = {theil_en['u_c_covarianza']:.6f}")
    
    # Grafico 2: Theil U y descomposicion
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Theil U total
    ax = axes[0]
    bars = ax.bar(modelos, [theil_arima['theil_u'], theil_en['theil_u']], 
                  color=colores, width=0.6, edgecolor='black')
    ax.axhline(y=1.0, color='red', linestyle='--', alpha=0.5, linewidth=2, label='Modelo ingenuo')
    ax.axhline(y=0.5, color='orange', linestyle='--', alpha=0.5, linewidth=2, label='Umbral aceptable')
    ax.axhline(y=0.05, color='green', linestyle='--', alpha=0.5, linewidth=2, label='Umbral excelente')
    ax.set_ylabel('Theil U')
    ax.set_title('Coeficiente U de Theil (menor es mejor)')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    for bar, val in zip(bars, [theil_arima['theil_u'], theil_en['theil_u']]):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height(), f'{val:.4f}',
                ha='center', va='bottom', fontweight='bold')
    
    # Descomposicion
    ax = axes[1]
    width = 0.35
    x = np.arange(3)
    labels = ['Sesgo (U_M)', 'Varianza (U_S)', 'Covarianza (U_C)']
    arima_vals = [theil_arima['u_m_sesgo'], theil_arima['u_s_varianza'], theil_arima['u_c_covarianza']]
    en_vals = [theil_en['u_m_sesgo'], theil_en['u_s_varianza'], theil_en['u_c_covarianza']]
    
    bars1 = ax.bar(x - width/2, arima_vals, width, label='ARIMA', color=colores[0], edgecolor='black')
    bars2 = ax.bar(x + width/2, en_vals, width, label='Elastic Net', color=colores[1], edgecolor='black')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel('Proporcion del Error')
    ax.set_title('Descomposicion del Error de Theil')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/fig2_theil_descomposicion.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # ========================================================================
    # 3. EXACTITUD DIRECCIONAL
    # ========================================================================
    txt_output.append("\n" + "=" * 80)
    txt_output.append("SECCION 3: EXACTITUD DIRECCIONAL")
    txt_output.append("=" * 80)
    
    dir_arima = calcular_exactitud_direccional(y_test, pred_arima)
    dir_en = calcular_exactitud_direccional(y_test, pred_en)
    
    txt_output.append(f"\n[ARIMA]")
    txt_output.append(f"EXACTITUD_PCT = {dir_arima['exactitud_pct']:.2f}")
    txt_output.append(f"ACIERTOS = {dir_arima['aciertos']}")
    txt_output.append(f"TOTAL = {dir_arima['total']}")
    
    txt_output.append(f"\n[ELASTIC NET]")
    txt_output.append(f"EXACTITUD_PCT = {dir_en['exactitud_pct']:.2f}")
    txt_output.append(f"ACIERTOS = {dir_en['aciertos']}")
    txt_output.append(f"TOTAL = {dir_en['total']}")
    
    # Grafico 3: Exactitud direccional
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(modelos, [dir_arima['exactitud_pct'], dir_en['exactitud_pct']], 
                  color=colores, width=0.6, edgecolor='black')
    ax.axhline(y=50, color='red', linestyle='--', alpha=0.5, linewidth=2, label='Azar (50%)')
    ax.set_ylabel('Exactitud Direccional (%)')
    ax.set_title('Precision en Prediccion de Direccion del Cambio')
    ax.set_ylim([0, 105])
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    for bar, val in zip(bars, [dir_arima['exactitud_pct'], dir_en['exactitud_pct']]):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height(), f'{val:.1f}%',
                ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/fig3_exactitud_direccional.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # ========================================================================
    # 4. TEST DE DIEBOLD-MARIANO
    # ========================================================================
    txt_output.append("\n" + "=" * 80)
    txt_output.append("SECCION 4: TEST DE DIEBOLD-MARIANO")
    txt_output.append("=" * 80)
    
    dm_test = test_diebold_mariano(y_test, pred_arima, pred_en)
    
    txt_output.append(f"\nDM_STATISTIC = {dm_test['dm_statistic']:.6f}")
    txt_output.append(f"P_VALUE = {dm_test['p_value']:.6f}")
    txt_output.append(f"MEAN_LOSS_DIFF = {dm_test['mean_loss_diff']:.6f}")
    txt_output.append(f"STANDARD_ERROR = {dm_test['se']:.6f}")
    txt_output.append(f"CONCLUSION = {dm_test['conclusion']}")
    txt_output.append(f"NIVEL_SIGNIFICANCIA = 0.05")
    
    # ========================================================================
    # 5. ANALISIS DE RESIDUOS
    # ========================================================================
    txt_output.append("\n" + "=" * 80)
    txt_output.append("SECCION 5: ANALISIS DE RESIDUOS")
    txt_output.append("=" * 80)
    
    # Estadisticas descriptivas de residuos
    txt_output.append(f"\n[ARIMA - Residuos]")
    txt_output.append(f"MEDIA = {np.mean(residuos_arima):.6f}")
    txt_output.append(f"STD = {np.std(residuos_arima):.6f}")
    txt_output.append(f"MIN = {np.min(residuos_arima):.6f}")
    txt_output.append(f"MAX = {np.max(residuos_arima):.6f}")
    
    txt_output.append(f"\n[ELASTIC NET - Residuos]")
    txt_output.append(f"MEDIA = {np.mean(residuos_en):.6f}")
    txt_output.append(f"STD = {np.std(residuos_en):.6f}")
    txt_output.append(f"MIN = {np.min(residuos_en):.6f}")
    txt_output.append(f"MAX = {np.max(residuos_en):.6f}")
    
    # Tests de residuos
    txt_output.append(f"\n[Test Ljung-Box (12 lags)]")
    lb_arima = test_ljung_box(residuos_arima)
    lb_en = test_ljung_box(residuos_en)
    txt_output.append(f"ARIMA_Q_STAT = {lb_arima['q_statistic']:.4f}")
    txt_output.append(f"ARIMA_P_VALUE = {lb_arima['p_value']:.4f}")
    txt_output.append(f"ARIMA_CONCLUSION = {lb_arima['conclusion']}")
    txt_output.append(f"EN_Q_STAT = {lb_en['q_statistic']:.4f}")
    txt_output.append(f"EN_P_VALUE = {lb_en['p_value']:.4f}")
    txt_output.append(f"EN_CONCLUSION = {lb_en['conclusion']}")
    
    txt_output.append(f"\n[Test Jarque-Bera]")
    jb_arima = test_normalidad_jarque_bera(residuos_arima)
    jb_en = test_normalidad_jarque_bera(residuos_en)
    txt_output.append(f"ARIMA_JB_STAT = {jb_arima['jb_statistic']:.4f}")
    txt_output.append(f"ARIMA_P_VALUE = {jb_arima['p_value']:.4f}")
    txt_output.append(f"ARIMA_SKEWNESS = {jb_arima['skewness']:.4f}")
    txt_output.append(f"ARIMA_KURTOSIS = {jb_arima['kurtosis']:.4f}")
    txt_output.append(f"ARIMA_CONCLUSION = {jb_arima['conclusion']}")
    txt_output.append(f"EN_JB_STAT = {jb_en['jb_statistic']:.4f}")
    txt_output.append(f"EN_P_VALUE = {jb_en['p_value']:.4f}")
    txt_output.append(f"EN_SKEWNESS = {jb_en['skewness']:.4f}")
    txt_output.append(f"EN_KURTOSIS = {jb_en['kurtosis']:.4f}")
    txt_output.append(f"EN_CONCLUSION = {jb_en['conclusion']}")
    
    # Grafico 4: Residuos
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle('Analisis de Residuos', fontsize=14, fontweight='bold')
    
    # Histograma ARIMA
    ax = axes[0, 0]
    ax.hist(residuos_arima, bins=20, color=colores[0], edgecolor='black', alpha=0.7)
    ax.axvline(x=0, color='red', linestyle='--', linewidth=2)
    ax.set_xlabel('Residuo')
    ax.set_ylabel('Frecuencia')
    ax.set_title('Distribucion Residuos ARIMA')
    
    # Histograma Elastic Net
    ax = axes[0, 1]
    ax.hist(residuos_en, bins=20, color=colores[1], edgecolor='black', alpha=0.7)
    ax.axvline(x=0, color='red', linestyle='--', linewidth=2)
    ax.set_xlabel('Residuo')
    ax.set_ylabel('Frecuencia')
    ax.set_title('Distribucion Residuos Elastic Net')
    
    # QQ-plot combinado
    ax = axes[0, 2]
    stats.probplot(residuos_arima, dist="norm", plot=ax)
    ax.get_lines()[0].set_color(colores[0])
    ax.get_lines()[0].set_label('ARIMA')
    ax.set_title('Q-Q Plot ARIMA')
    
    # Residuos vs tiempo ARIMA
    ax = axes[1, 0]
    ax.plot(range(len(residuos_arima)), residuos_arima, color=colores[0], alpha=0.7)
    ax.axhline(y=0, color='red', linestyle='--', linewidth=2)
    ax.set_xlabel('Observacion')
    ax.set_ylabel('Residuo')
    ax.set_title('Residuos vs Tiempo - ARIMA')
    ax.grid(alpha=0.3)
    
    # Residuos vs tiempo EN
    ax = axes[1, 1]
    ax.plot(range(len(residuos_en)), residuos_en, color=colores[1], alpha=0.7)
    ax.axhline(y=0, color='red', linestyle='--', linewidth=2)
    ax.set_xlabel('Observacion')
    ax.set_ylabel('Residuo')
    ax.set_title('Residuos vs Tiempo - Elastic Net')
    ax.grid(alpha=0.3)
    
    # Boxplot comparativo
    ax = axes[1, 2]
    bp = ax.boxplot([residuos_arima, residuos_en], labels=modelos, patch_artist=True)
    bp['boxes'][0].set_facecolor(colores[0])
    bp['boxes'][1].set_facecolor(colores[1])
    ax.axhline(y=0, color='red', linestyle='--', linewidth=2)
    ax.set_ylabel('Residuo')
    ax.set_title('Comparacion de Residuos')
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/fig4_residuos.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # ========================================================================
    # 6. PREDICCIONES VS VALORES REALES
    # ========================================================================
    txt_output.append("\n" + "=" * 80)
    txt_output.append("SECCION 6: PREDICCIONES VS VALORES REALES")
    txt_output.append("=" * 80)
    
    # Correlaciones
    corr_arima = np.corrcoef(y_test, pred_arima)[0, 1]
    corr_en = np.corrcoef(y_test, pred_en)[0, 1]
    
    txt_output.append(f"\nCORRELACION_ARIMA = {corr_arima:.6f}")
    txt_output.append(f"CORRELACION_EN = {corr_en:.6f}")
    txt_output.append(f"R2_ARIMA = {corr_arima**2:.6f}")
    txt_output.append(f"R2_EN = {corr_en**2:.6f}")
    
    # Grafico 5: Predicciones vs Reales
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # Serie temporal
    ax = axes[0, 0]
    ax.plot(range(len(y_test)), y_test, 'k-', label='Real', linewidth=2, alpha=0.8)
    ax.plot(range(len(pred_arima)), pred_arima, color=colores[0], label='ARIMA', linewidth=1.5, alpha=0.7)
    ax.plot(range(len(pred_en)), pred_en, color=colores[1], label='Elastic Net', linewidth=1.5, alpha=0.7)
    ax.set_xlabel('Observacion')
    ax.set_ylabel('VPI PBI (%)')
    ax.set_title('Predicciones vs Valores Reales')
    ax.legend()
    ax.grid(alpha=0.3)
    
    # Scatter ARIMA
    ax = axes[0, 1]
    ax.scatter(y_test, pred_arima, color=colores[0], alpha=0.6, edgecolor='black', s=30)
    min_val = min(y_test.min(), pred_arima.min())
    max_val = max(y_test.max(), pred_arima.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Linea perfecta')
    ax.set_xlabel('Valor Real')
    ax.set_ylabel('Prediccion ARIMA')
    ax.set_title(f'ARIMA: R² = {corr_arima**2:.4f}')
    ax.legend()
    ax.grid(alpha=0.3)
    
    # Scatter Elastic Net
    ax = axes[1, 0]
    ax.scatter(y_test, pred_en, color=colores[1], alpha=0.6, edgecolor='black', s=30)
    min_val = min(y_test.min(), pred_en.min())
    max_val = max(y_test.max(), pred_en.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Linea perfecta')
    ax.set_xlabel('Valor Real')
    ax.set_ylabel('Prediccion Elastic Net')
    ax.set_title(f'Elastic Net: R² = {corr_en**2:.4f}')
    ax.legend()
    ax.grid(alpha=0.3)
    
    # Errores en el tiempo
    ax = axes[1, 1]
    ax.fill_between(range(len(residuos_arima)), 0, residuos_arima, color=colores[0], alpha=0.4, label='Error ARIMA')
    ax.fill_between(range(len(residuos_en)), 0, residuos_en, color=colores[1], alpha=0.4, label='Error EN')
    ax.axhline(y=0, color='black', linewidth=1)
    ax.set_xlabel('Observacion')
    ax.set_ylabel('Error de Prediccion')
    ax.set_title('Errores de Prediccion en el Tiempo')
    ax.legend()
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/fig5_predicciones.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # ========================================================================
    # 7. RESUMEN CONSOLIDADO
    # ========================================================================
    txt_output.append("\n" + "=" * 80)
    txt_output.append("SECCION 7: RESUMEN CONSOLIDADO")
    txt_output.append("=" * 80)
    
    txt_output.append(f"\n[METRICAS COMPARATIVAS]")
    txt_output.append(f"{'Metrica':<25} {'ARIMA':>15} {'Elastic Net':>15} {'Diferencia':>15}")
    txt_output.append("-" * 75)
    txt_output.append(f"{'RMSE':<25} {rmse_arima:>15.4f} {rmse_en:>15.4f} {rmse_arima - rmse_en:>15.4f}")
    txt_output.append(f"{'MAE':<25} {mae_arima:>15.4f} {mae_en:>15.4f} {mae_arima - mae_en:>15.4f}")
    txt_output.append(f"{'MAPE (%)':<25} {mape_arima:>15.2f} {mape_en:>15.2f} {mape_arima - mape_en:>15.2f}")
    txt_output.append(f"{'Theil U':<25} {theil_arima['theil_u']:>15.4f} {theil_en['theil_u']:>15.4f} {theil_arima['theil_u'] - theil_en['theil_u']:>15.4f}")
    txt_output.append(f"{'Exactitud Direccional (%)':<25} {dir_arima['exactitud_pct']:>15.2f} {dir_en['exactitud_pct']:>15.2f} {dir_en['exactitud_pct'] - dir_arima['exactitud_pct']:>15.2f}")
    txt_output.append(f"{'Correlacion':<25} {corr_arima:>15.4f} {corr_en:>15.4f} {corr_en - corr_arima:>15.4f}")
    txt_output.append(f"{'R-cuadrado':<25} {corr_arima**2:>15.4f} {corr_en**2:>15.4f} {corr_en**2 - corr_arima**2:>15.4f}")
    
    txt_output.append(f"\n[OBSERVACIONES]")
    txt_output.append(f"N_OBSERVACIONES_TEST = {len(y_test)}")
    txt_output.append(f"RANGO_Y_TEST = [{y_test.min():.2f}, {y_test.max():.2f}]")
    txt_output.append(f"MEDIA_Y_TEST = {np.mean(y_test):.4f}")
    txt_output.append(f"STD_Y_TEST = {np.std(y_test):.4f}")
    
    # ========================================================================
    # GUARDAR ARCHIVO TXT
    # ========================================================================
    with open(f'{RESULTS_DIR}/resultados_numericos.txt', 'w', encoding='utf-8') as f:
        f.write('\n'.join(txt_output))
    
    print(f"\n{'='*60}")
    print("EXPORTACION COMPLETADA")
    print(f"{'='*60}")
    print(f"Graficos exportados a: {RESULTS_DIR}/")
    print(f"  - fig1_metricas_principales.png")
    print(f"  - fig2_theil_descomposicion.png")
    print(f"  - fig3_exactitud_direccional.png")
    print(f"  - fig4_residuos.png")
    print(f"  - fig5_predicciones.png")
    print(f"\nValores numericos: {RESULTS_DIR}/resultados_numericos.txt")
    print(f"{'='*60}")

# ============================================================================
# EJECUCION
# ============================================================================

if __name__ == "__main__":
    analizar_y_exportar()
