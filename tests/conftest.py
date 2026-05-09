"""
Pytest configuration and fixtures for legaldeuda-rag tests.
"""
import sys
from pathlib import Path

# Add project root to Python path so we can import app modules
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pytest
from unittest.mock import AsyncMock, MagicMock, patch


@pytest.fixture
def mock_db_pool():
    """
    Mock database pool for stats tests.
    Returns a configurable mock that simulates asyncpg behavior.
    """
    pool = MagicMock()
    conn = AsyncMock()
    
    # Configure context manager behavior
    pool.acquire.return_value.__aenter__ = AsyncMock(return_value=conn)
    pool.acquire.return_value.__aexit__ = AsyncMock(return_value=None)
    
    return pool, conn


@pytest.fixture
def sample_stats_row():
    """Sample database row for stats aggregation tests."""
    return {
        "total_casos": 15,
        "casos_exito": 11,
        "quita_promedio": 28.5,
        "tiempo_promedio": 45.3,
        "casos_salida_dicom": 8,
        "casos_con_dicom_info": 12,
    }


@pytest.fixture
def empty_stats_row():
    """Empty database row for cold start tests."""
    return {
        "total_casos": 0,
        "casos_exito": 0,
        "quita_promedio": None,
        "tiempo_promedio": None,
        "casos_salida_dicom": 0,
        "casos_con_dicom_info": 0,
    }


@pytest.fixture
def insufficient_sample_row():
    """Database row with insufficient sample (N < 10)."""
    return {
        "total_casos": 5,
        "casos_exito": 3,
        "quita_promedio": 20.0,
        "tiempo_promedio": 30.0,
        "casos_salida_dicom": 2,
        "casos_con_dicom_info": 4,
    }
