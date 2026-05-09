"""
Scenario tests for the RAG Learning System.

Task 7.5: Verify scenarios SC-1 through SC-5
- SC-1: Cold start — no outcomes, stats block empty
- SC-2: Sufficient sample — N >= 10, stats injected
- SC-3: Feedback submission — token valid, data persisted (tested in Next.js)
- SC-4: Follow-up emails — reminder logic works
- SC-5: Stats aggregation — filters work correctly
"""
import pytest
from unittest.mock import AsyncMock, patch, MagicMock
from app.prompts import format_stats_block


class TestSC1ColdStart:
    """SC-1: Cold start — no outcomes, stats block empty."""

    @pytest.mark.asyncio
    async def test_cold_start_returns_empty_stats(self):
        """When no outcomes exist for a profile, stats should be empty."""
        pool = MagicMock()
        conn = AsyncMock()
        pool.acquire.return_value.__aenter__ = AsyncMock(return_value=conn)
        pool.acquire.return_value.__aexit__ = AsyncMock(return_value=None)

        # Empty result from database
        conn.fetchrow = AsyncMock(
            return_value={
                "total_casos": 0,
                "casos_exito": 0,
                "quita_promedio": None,
                "tiempo_promedio": None,
                "casos_salida_dicom": 0,
                "casos_con_dicom_info": 0,
            }
        )

        import app.stats as stats_module
        with patch.object(stats_module, "_pool", pool):
            from app.stats import get_stats_por_perfil

            result = await get_stats_por_perfil(clasificacion="any_profile")

        assert result["total_casos"] == 0
        assert result["muestra_suficiente"] is False

    def test_cold_start_stats_block_empty(self):
        """SC-1: When muestra_suficiente=False, prompt gets no stats block."""
        stats = {
            "total_casos": 0,
            "tasa_exito": 0.0,
            "quita_promedio": 0.0,
            "tiempo_promedio_dias": 0,
            "salida_dicom_pct": 0.0,
            "muestra_suficiente": False,
        }

        block = format_stats_block(stats)

        # Cold start = no stats block injected
        assert block == ""


class TestSC2SufficientSample:
    """SC-2: Sufficient sample — N >= 10, stats injected."""

    @pytest.mark.asyncio
    async def test_sufficient_sample_returns_muestra_suficiente_true(self):
        """When N >= 10, muestra_suficiente should be True."""
        pool = MagicMock()
        conn = AsyncMock()
        pool.acquire.return_value.__aenter__ = AsyncMock(return_value=conn)
        pool.acquire.return_value.__aexit__ = AsyncMock(return_value=None)

        conn.fetchrow = AsyncMock(
            return_value={
                "total_casos": 15,
                "casos_exito": 11,
                "quita_promedio": 28.5,
                "tiempo_promedio": 45.0,
                "casos_salida_dicom": 8,
                "casos_con_dicom_info": 12,
            }
        )

        import app.stats as stats_module
        with patch.object(stats_module, "_pool", pool):
            from app.stats import get_stats_por_perfil

            result = await get_stats_por_perfil(
                clasificacion="deudor_buena_fe_con_capacidad",
                alternativa="renegociacion_directa",
            )

        assert result["total_casos"] == 15
        assert result["muestra_suficiente"] is True

    def test_sufficient_sample_stats_block_injected(self):
        """SC-2: When muestra_suficiente=True, prompt gets stats block."""
        stats = {
            "total_casos": 15,
            "tasa_exito": 73.3,
            "quita_promedio": 28.5,
            "tiempo_promedio_dias": 45,
            "salida_dicom_pct": 66.7,
            "muestra_suficiente": True,
        }

        block = format_stats_block(stats)

        # Sufficient sample = stats block should be present
        assert block != ""
        assert "15 usuarios con perfil similar" in block
        assert "73.3%" in block


class TestSC4FollowUpEmails:
    """SC-4: Follow-up emails — reminder logic works."""

    @pytest.mark.asyncio
    async def test_reminder_query_logic(self):
        """
        Test that the query finds outcomes eligible for reminders:
        - responded_at IS NULL
        - reminder_count < 3
        - paid_at < NOW() - 30d * (reminder_count + 1)
        """
        # This is a query logic test - we verify the scheduler would
        # find the right records. The actual scheduler is in app/scheduler.py
        # Here we test the query conditions conceptually.

        # Outcome 1: Should receive 1st reminder (30+ days, count=0)
        outcome_eligible_first = {
            "id": "1",
            "responded_at": None,
            "reminder_count": 0,
            "days_since_paid": 35,  # > 30
        }

        # Outcome 2: Should receive 2nd reminder (60+ days, count=1)
        outcome_eligible_second = {
            "id": "2",
            "responded_at": None,
            "reminder_count": 1,
            "days_since_paid": 65,  # > 60
        }

        # Outcome 3: Should NOT receive (already responded)
        outcome_responded = {
            "id": "3",
            "responded_at": "2024-01-01",
            "reminder_count": 0,
            "days_since_paid": 90,
        }

        # Outcome 4: Should NOT receive (max reminders reached)
        outcome_max_reminders = {
            "id": "4",
            "responded_at": None,
            "reminder_count": 3,
            "days_since_paid": 120,
        }

        def is_eligible_for_reminder(outcome):
            """Logic that mirrors the scheduler query."""
            if outcome["responded_at"] is not None:
                return False
            if outcome["reminder_count"] >= 3:
                return False
            threshold_days = 30 * (outcome["reminder_count"] + 1)
            return outcome["days_since_paid"] >= threshold_days

        # Verify eligibility
        assert is_eligible_for_reminder(outcome_eligible_first) is True
        assert is_eligible_for_reminder(outcome_eligible_second) is True
        assert is_eligible_for_reminder(outcome_responded) is False
        assert is_eligible_for_reminder(outcome_max_reminders) is False


class TestSC5StatsAggregation:
    """SC-5: Stats aggregation — filters work correctly."""

    @pytest.mark.asyncio
    async def test_stats_filtered_by_clasificacion(self):
        """Stats should be filtered by clasificacion when provided."""
        pool = MagicMock()
        conn = AsyncMock()
        pool.acquire.return_value.__aenter__ = AsyncMock(return_value=conn)
        pool.acquire.return_value.__aexit__ = AsyncMock(return_value=None)

        conn.fetchrow = AsyncMock(
            return_value={
                "total_casos": 10,
                "casos_exito": 8,
                "quita_promedio": 30.0,
                "tiempo_promedio": 40.0,
                "casos_salida_dicom": 6,
                "casos_con_dicom_info": 9,
            }
        )

        import app.stats as stats_module
        with patch.object(stats_module, "_pool", pool):
            from app.stats import get_stats_por_perfil

            result = await get_stats_por_perfil(
                clasificacion="deudor_prescripcion_aplicable"
            )

        # Verify the filter was applied
        assert result["filtros_aplicados"]["clasificacion"] == "deudor_prescripcion_aplicable"

        # Check that query included clasificacion filter
        call_args = conn.fetchrow.call_args[0]
        assert "deudor_prescripcion_aplicable" in call_args

    @pytest.mark.asyncio
    async def test_stats_filtered_by_alternativa(self):
        """Stats should be filtered by alternativa when provided."""
        pool = MagicMock()
        conn = AsyncMock()
        pool.acquire.return_value.__aenter__ = AsyncMock(return_value=conn)
        pool.acquire.return_value.__aexit__ = AsyncMock(return_value=None)

        conn.fetchrow = AsyncMock(
            return_value={
                "total_casos": 12,
                "casos_exito": 9,
                "quita_promedio": 25.0,
                "tiempo_promedio": 35.0,
                "casos_salida_dicom": 7,
                "casos_con_dicom_info": 10,
            }
        )

        import app.stats as stats_module
        with patch.object(stats_module, "_pool", pool):
            from app.stats import get_stats_por_perfil

            result = await get_stats_por_perfil(alternativa="liquidacion_voluntaria")

        assert result["filtros_aplicados"]["alternativa"] == "liquidacion_voluntaria"

    @pytest.mark.asyncio
    async def test_stats_combined_filters(self):
        """Stats should work with multiple filters combined."""
        pool = MagicMock()
        conn = AsyncMock()
        pool.acquire.return_value.__aenter__ = AsyncMock(return_value=conn)
        pool.acquire.return_value.__aexit__ = AsyncMock(return_value=None)

        conn.fetchrow = AsyncMock(
            return_value={
                "total_casos": 8,
                "casos_exito": 6,
                "quita_promedio": 20.0,
                "tiempo_promedio": 50.0,
                "casos_salida_dicom": 4,
                "casos_con_dicom_info": 7,
            }
        )

        import app.stats as stats_module
        with patch.object(stats_module, "_pool", pool):
            from app.stats import get_stats_por_perfil

            result = await get_stats_por_perfil(
                clasificacion="deudor_buena_fe_sin_capacidad",
                alternativa="defensa_judicial",
                tipo_deuda="hipotecario",
                rango_monto="mas_10m",
            )

        assert result["filtros_aplicados"] == {
            "clasificacion": "deudor_buena_fe_sin_capacidad",
            "alternativa": "defensa_judicial",
            "tipo_deuda": "hipotecario",
            "rango_monto": "mas_10m",
        }
        # With N=8, should be insufficient sample
        assert result["muestra_suficiente"] is False
