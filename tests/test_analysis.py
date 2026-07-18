"""Smoke tests para o módulo de análise."""

import os
import json
import pytest
import numpy as np

from analysis.analyze import (
    smooth_curve,
    load_results,
)


def test_smooth_curve_reduces_noise():
    """Suavização deve reduzir variância do sinal."""
    noisy = np.random.RandomState(42).randn(100).tolist()
    smoothed = smooth_curve(noisy, window=10)
    assert np.std(smoothed) < np.std(noisy)


def test_smooth_curve_short_input_unchanged():
    """Entradas menores que a janela devem ser retornadas sem mudança."""
    short = [1.0, 2.0, 3.0]
    result = smooth_curve(short, window=10)
    assert result == short


def test_smooth_curve_preserves_mean():
    """Suavização com média móvel deve preservar a média aproximada."""
    values = np.random.RandomState(0).randn(200).tolist()
    smoothed = smooth_curve(values, window=10)
    assert abs(np.mean(values) - np.mean(smoothed)) < 0.5


def test_load_results_returns_dict():
    """load_results deve retornar dicionário quando resultados existem."""
    if os.path.exists('results/all_results.json'):
        results = load_results()
        assert isinstance(results, dict)
        assert 'experiments' in results
        assert 'baselines' in results
    else:
        pytest.skip("Arquivo de resultados não encontrado")


def test_load_results_has_expected_structure():
    """Resultados devem ter a estrutura esperada."""
    if not os.path.exists('results/all_results.json'):
        pytest.skip("Arquivo de resultados não encontrado")
    
    results = load_results()
    
    # Verifica baselines
    assert len(results['baselines']) >= 2, "Deve haver pelo menos 2 baselines"
    for name, bl in results['baselines'].items():
        assert 'mean_reward' in bl, f"Baseline {name}: falta mean_reward"
        assert 'std_reward' in bl, f"Baseline {name}: falta std_reward"
    
    # Verifica experimentos
    assert 'exp1_algorithms' in results['experiments']
    for config_name, config_results in results['experiments']['exp1_algorithms'].items():
        assert len(config_results) >= 1, f"{config_name}: sem resultados"
        for run in config_results:
            assert 'mean_reward' in run
            assert 'seed' in run
