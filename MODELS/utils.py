import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox
import matplotlib.pyplot as plt

def calcular_rmse(y_real, y_pred):
    """Calcula Raiz del Error Cuadratico Medio"""
    return np.sqrt(np.mean((y_real - y_pred)**2))

def calcular_mae(y_real, y_pred):
    """Calcula Error Absoluto Medio"""
    return np.mean(np.abs(y_real - y_pred))

def calcular_mape(y_real, y_pred):
    """Calcula Error Porcentual Absoluto Medio"""
    epsilon = 1e-10
    mask = np.abs(y_real) > epsilon
    if np.sum(mask) == 0:
        return np.nan
    return 100 * np.mean(np.abs((y_real[mask] - y_pred[mask]) / y_real[mask]))

def calcular_theil_u(y_real, y_pred):
    """Calcula coeficiente U de Theil y sus componentes"""
    errors = y_real - y_pred
    
    # Coeficiente U
    numerator = np.sqrt(np.mean(errors**2))
    denominator = np.sqrt(np.mean(y_real**2)) + np.sqrt(np.mean(y_pred**2))
    U = numerator / denominator if denominator != 0 else np.nan
    
    # Descomposicion
    if len(errors) > 0:
        U_M = (np.mean(y_real) - np.mean(y_pred))**2 / np.mean(errors**2) if np.mean(errors**2) != 0 else 0
        std_real, std_pred = np.std(y_real), np.std(y_pred)
        U_S = (std_real - std_pred)**2 / np.mean(errors**2) if np.mean(errors**2) != 0 else 0
        corr = np.corrcoef(y_real, y_pred)[0,1] if (std_real > 0 and std_pred > 0) else 0
        U_C = 2 * (1 - corr) * std_real * std_pred / np.mean(errors**2) if np.mean(errors**2) != 0 else 0
    else:
        U_M = U_S = U_C = np.nan
    
    return U, U_M, U_S, U_C

def accuracy_direccional(y_real, y_pred):
    """Calcula precision en direccion de cambio"""
    if len(y_real) < 2:
        return np.nan
    true_changes = np.sign(np.diff(y_real))
    pred_changes = np.sign(np.diff(y_pred))
    mask = (true_changes != 0) & (pred_changes != 0)
    if np.sum(mask) == 0:
        return np.nan
    return 100 * np.mean(true_changes[mask] == pred_changes[mask])

def calcular_metricas_completas(y_real, y_pred):
    """Calcula todas las metricas principales"""
    metrics = {
        'RMSE': calcular_rmse(y_real, y_pred),
        'MAE': calcular_mae(y_real, y_pred),
        'MAPE': calcular_mape(y_real, y_pred),
        'Accuracy_Direccional': accuracy_direccional(y_real, y_pred)
    }
    
    U, U_M, U_S, U_C = calcular_theil_u(y_real, y_pred)
    metrics.update({
        'Theil_U': U,
        'Theil_U_M': U_M,
        'Theil_U_S': U_S,
        'Theil_U_C': U_C
    })
    
    return metrics

def test_diebold_mariano(errors1, errors2, h=1):
    """Test de Diebold-Mariano para comparar pronosticos"""
    n = len(errors1)
    d = errors1**2 - errors2**2
    d_bar = np.mean(d)
    var_d = np.var(d, ddof=1)
    
    if var_d > 0:
        dm_stat = d_bar / np.sqrt(var_d / n)
        p_value = 2 * (1 - stats.t.cdf(np.abs(dm_stat), df=n-1))
    else:
        dm_stat = 0
        p_value = 1.0
    
    return dm_stat, p_value

def test_residuales_arima(residuales, lags=12):
    """Pruebas de diagnostico para residuales ARIMA"""
    results = {}
    
    # Ljung-Box
    lb_test = acorr_ljungbox(residuales, lags=[lags], return_df=True)
    results['LjungBox_pvalue'] = lb_test['lb_pvalue'].iloc[0]
    
    # Jarque-Bera
    jb_stat, jb_pvalue = stats.jarque_bera(residuales)[:2]
    results['JarqueBera_pvalue'] = jb_pvalue
    
    return results

def crear_grafico_comparacion(y_real, y_pred_arima, y_pred_elastic, fechas=None):
    """Crea grafico comparativo triple"""
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    
    # Serie completa
    x_vals = fechas if fechas is not None else range(len(y_real))
    axes[0].plot(x_vals, y_real, 'k-', linewidth=1.5, label='Real', alpha=0.7)
    axes[0].set_ylabel('VPI PBI')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # ARIMA
    axes[1].plot(x_vals, y_real, 'k-', linewidth=1, label='Real', alpha=0.5)
    axes[1].plot(x_vals, y_pred_arima, 'b-', linewidth=1.5, label='ARIMA', alpha=0.8)
    axes[1].set_ylabel('VPI PBI')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # Elastic Net
    axes[2].plot(x_vals, y_real, 'k-', linewidth=1, label='Real', alpha=0.5)
    axes[2].plot(x_vals, y_pred_elastic, 'r-', linewidth=1.5, label='Elastic Net', alpha=0.8)
    axes[2].set_ylabel('VPI PBI')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    if fechas is not None:
        fig.autofmt_xdate()
    
    plt.tight_layout()
    return fig

def guardar_metricas_csv(metricas_dict, nombre_archivo):
    """Guarda metricas en archivo CSV"""
    df_metricas = pd.DataFrame([metricas_dict])
    df_metricas.to_csv(nombre_archivo, index=False)
    return df_metricas