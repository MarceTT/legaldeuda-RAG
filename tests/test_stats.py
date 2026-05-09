"""
Tests for app/stats.py — Stats aggregation for RAG learning system.

Task 7.1: Unit test stats.py aggregation with mocked database
- Test get_stats_por_perfil() with mocked database
- Test filtering by clasificacion, alternativa, tipo_deuda
- Test muestra_suficiente flag (N < 10 vs N >= 10)
- Test empty results handling
"""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch


class TestGetStatsPorPerfil:
    """Tests for get_stats_por_perfil() function."""

    @pytest.mark.asyncio
    async def test_returns_stats_with_sufficient_sample(
        self, mock_db_pool, sample_stats_row
    ):
        """When N >= 10, muestra_suficiente should be True."""
        pool, conn = mock_db_pool
        conn.fetchrow = AsyncMock(return_value=sample_stats_row)

        # Patch where _pool is USED (in stats module), not where it's defined
        import app.stats as stats_module
        with patch.object(stats_module, "_pool", pool):
            from app.stats import get_stats_por_perfil

            result = await get_stats_por_perfil(
                clasificacion="deudor_buena_fe_con_capacidad",
                alternativa="renegociacion_directa",
            )

        assert result["total_casos"] == 15
        assert result["muestra_suficiente"] is True
        assert result["tasa_exito"] == pytest.approx(73.3, rel=0.1)
        assert result["quita_promedio"] == pytest.approx(28.5, rel=0.1)
        assert result["tiempo_promedio_dias"] == 45

    @pytest.mark.asyncio
    async def test_returns_insufficient_sample_flag_when_n_less_than_10(
        self, mock_db_pool, insufficient_sample_row
    ):
        """When N < 10, muestra_suficiente should be False."""
        pool, conn = mock_db_pool
        conn.fetchrow = AsyncMock(return_value=insufficient_sample_row)

        # Patch where _pool is USED (in stats module), not where it's defined
        import app.stats as stats_module
        with patch.object(stats_module, "_pool", pool):
            from app.stats import get_stats_por_perfil

            result = await get_stats_por_perfil(clasificacion="deudor_situacion_critica")

        assert result["total_casos"] == 5
        assert result["muestra_suficiente"] is False
        assert result["tasa_exito"] == pytest.approx(60.0, rel=0.1)

    @pytest.mark.asyncio
    async def test_handles_empty_results(self, mock_db_pool, empty_stats_row):
        """When no outcomes exist, should return zeros and muestra_suficiente=False."""
        pool, conn = mock_db_pool
        conn.fetchrow = AsyncMock(return_value=empty_stats_row)

        # Patch where _pool is USED (in stats module), not where it's defined
        import app.stats as stats_module
        with patch.object(stats_module, "_pool", pool):
            from app.stats import get_stats_por_perfil

            result = await get_stats_por_perfil(clasificacion="nonexistent_profile")

        assert result["total_casos"] == 0
        assert result["muestra_suficiente"] is False
        assert result["tasa_exito"] == 0.0
        assert result["quita_promedio"] == 0.0
        assert result["salida_dicom_pct"] == 0.0

    @pytest.mark.asyncio
    async def test_handles_no_database_connection(self):
        """When _pool is None, should return error response."""
        import app.stats as stats_module
        with patch.object(stats_module, "_pool", None):
            from app.stats import get_stats_por_perfil

            result = await get_stats_por_perfil()

        assert result["total_casos"] == 0
        assert result["muestra_suficiente"] is False
        assert "error" in result
        assert "No hay conexión" in result["error"]

    @pytest.mark.asyncio
    async def test_filters_by_clasificacion(self, mock_db_pool, sample_stats_row):
        """Query should include clasificacion filter when provided."""
        pool, conn = mock_db_pool
        conn.fetchrow = AsyncMock(return_value=sample_stats_row)

        # Patch where _pool is USED (in stats module), not where it's defined
        import app.stats as stats_module
        with patch.object(stats_module, "_pool", pool):
            from app.stats import get_stats_por_perfil

            result = await get_stats_por_perfil(
                clasificacion="deudor_prescripcion_aplicable"
            )

        # Verify query was called with clasificacion parameter
        conn.fetchrow.assert_called_once()
        call_args = conn.fetchrow.call_args
        query = call_args[0][0]
        params = call_args[0][1:]

        assert "clasificacion" in query.lower() or "perfil_interno" in query
        assert "deudor_prescripcion_aplicable" in params
        assert result["filtros_aplicados"]["clasificacion"] == "deudor_prescripcion_aplicable"

    @pytest.mark.asyncio
    async def test_filters_by_alternativa(self, mock_db_pool, sample_stats_row):
        """Query should include alternativa filter when provided."""
        pool, conn = mock_db_pool
        conn.fetchrow = AsyncMock(return_value=sample_stats_row)

        # Patch where _pool is USED (in stats module), not where it's defined
        import app.stats as stats_module
        with patch.object(stats_module, "_pool", pool):
            from app.stats import get_stats_por_perfil

            result = await get_stats_por_perfil(alternativa="prescripcion")

        conn.fetchrow.assert_called_once()
        call_args = conn.fetchrow.call_args
        params = call_args[0][1:]

        assert "prescripcion" in params
        assert result["filtros_aplicados"]["alternativa"] == "prescripcion"

    @pytest.mark.asyncio
    async def test_filters_by_tipo_deuda(self, mock_db_pool, sample_stats_row):
        """Query should include tipo_deuda filter when provided."""
        pool, conn = mock_db_pool
        conn.fetchrow = AsyncMock(return_value=sample_stats_row)

        # Patch where _pool is USED (in stats module), not where it's defined
        import app.stats as stats_module
        with patch.object(stats_module, "_pool", pool):
            from app.stats import get_stats_por_perfil

            result = await get_stats_por_perfil(tipo_deuda="consumo")

        conn.fetchrow.assert_called_once()
        call_args = conn.fetchrow.call_args
        params = call_args[0][1:]

        assert "consumo" in params
        assert result["filtros_aplicados"]["tipo_deuda"] == "consumo"

    @pytest.mark.asyncio
    async def test_filters_by_rango_monto(self, mock_db_pool, sample_stats_row):
        """Query should include monto range filter when provided."""
        pool, conn = mock_db_pool
        conn.fetchrow = AsyncMock(return_value=sample_stats_row)

        # Patch where _pool is USED (in stats module), not where it's defined
        import app.stats as stats_module
        with patch.object(stats_module, "_pool", pool):
            from app.stats import get_stats_por_perfil

            result = await get_stats_por_perfil(rango_monto="1m_5m")

        conn.fetchrow.assert_called_once()
        call_args = conn.fetchrow.call_args
        params = call_args[0][1:]

        # Should have range boundaries for 1m_5m
        assert 1000000 in params
        assert 5000000 in params
        assert result["filtros_aplicados"]["rango_monto"] == "1m_5m"

    @pytest.mark.asyncio
    async def test_handles_database_error(self, mock_db_pool):
        """When database query fails, should return error response."""
        pool, conn = mock_db_pool
        conn.fetchrow = AsyncMock(side_effect=Exception("Database error"))

        # Patch where _pool is USED (in stats module), not where it's defined
        import app.stats as stats_module
        with patch.object(stats_module, "_pool", pool):
            from app.stats import get_stats_por_perfil

            result = await get_stats_por_perfil()

        assert result["total_casos"] == 0
        assert result["muestra_suficiente"] is False
        assert "error" in result
        assert "Database error" in result["error"]

    @pytest.mark.asyncio
    async def test_calculates_salida_dicom_percentage(self, mock_db_pool):
        """salida_dicom_pct should be calculated correctly from dicom info."""
        pool, conn = mock_db_pool
        conn.fetchrow = AsyncMock(
            return_value={
                "total_casos": 20,
                "casos_exito": 15,
                "quita_promedio": 30.0,
                "tiempo_promedio": 60.0,
                "casos_salida_dicom": 8,
                "casos_con_dicom_info": 16,  # 50% with salida_dicom=true
            }
        )

        # Patch where _pool is USED (in stats module), not where it's defined
        import app.stats as stats_module
        with patch.object(stats_module, "_pool", pool):
            from app.stats import get_stats_por_perfil

            result = await get_stats_por_perfil()

        assert result["salida_dicom_pct"] == pytest.approx(50.0, rel=0.1)

    @pytest.mark.asyncio
    async def test_all_filters_combined(self, mock_db_pool, sample_stats_row):
        """Query should handle all filters applied at once."""
        pool, conn = mock_db_pool
        conn.fetchrow = AsyncMock(return_value=sample_stats_row)

        # Patch where _pool is USED (in stats module), not where it's defined
        import app.stats as stats_module
        with patch.object(stats_module, "_pool", pool):
            from app.stats import get_stats_por_perfil

            result = await get_stats_por_perfil(
                clasificacion="deudor_buena_fe_con_capacidad",
                alternativa="renegociacion_directa",
                tipo_deuda="consumo",
                rango_monto="5m_10m",
            )

        assert result["filtros_aplicados"] == {
            "clasificacion": "deudor_buena_fe_con_capacidad",
            "alternativa": "renegociacion_directa",
            "tipo_deuda": "consumo",
            "rango_monto": "5m_10m",
        }
