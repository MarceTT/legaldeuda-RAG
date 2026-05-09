"""
Tests for app/prompts.py — STATS_BLOCK formatting.

Task 7.2: Unit test STATS_BLOCK formatting
- Test format_stats_block() with sample stats
- Test empty stats returns empty string
- Test all fields are formatted correctly
"""
import pytest
from app.prompts import format_stats_block, STATS_BLOCK_TEMPLATE


class TestFormatStatsBlock:
    """Tests for format_stats_block() function."""

    def test_formats_stats_with_sufficient_sample(self):
        """When muestra_suficiente=True, should return formatted block."""
        stats = {
            "total_casos": 15,
            "tasa_exito": 73.3,
            "quita_promedio": 28.5,
            "tiempo_promedio_dias": 45,
            "salida_dicom_pct": 66.7,
            "muestra_suficiente": True,
        }

        result = format_stats_block(stats)

        assert "ESTADÍSTICAS REALES DE CASOS SIMILARES" in result
        assert "15 usuarios con perfil similar" in result
        assert "73.3%" in result
        assert "28.5%" in result
        assert "45 días" in result
        assert "66.7%" in result

    def test_returns_empty_string_when_insufficient_sample(self):
        """When muestra_suficiente=False, should return empty string."""
        stats = {
            "total_casos": 5,
            "tasa_exito": 60.0,
            "quita_promedio": 20.0,
            "tiempo_promedio_dias": 30,
            "salida_dicom_pct": 50.0,
            "muestra_suficiente": False,
        }

        result = format_stats_block(stats)

        assert result == ""

    def test_returns_empty_string_when_muestra_suficiente_missing(self):
        """When muestra_suficiente key is missing, should return empty string."""
        stats = {
            "total_casos": 15,
            "tasa_exito": 73.3,
            "quita_promedio": 28.5,
        }

        result = format_stats_block(stats)

        assert result == ""

    def test_returns_empty_string_for_empty_dict(self):
        """Empty stats dict should return empty string."""
        result = format_stats_block({})
        assert result == ""

    def test_handles_zero_values(self):
        """Stats with zero values should still format correctly."""
        stats = {
            "total_casos": 10,
            "tasa_exito": 0,
            "quita_promedio": 0,
            "tiempo_promedio_dias": 0,
            "salida_dicom_pct": 0,
            "muestra_suficiente": True,
        }

        result = format_stats_block(stats)

        assert "10 usuarios con perfil similar" in result
        assert "0%" in result  # Should appear multiple times

    def test_includes_all_required_sections(self):
        """Formatted block should include all expected sections."""
        stats = {
            "total_casos": 20,
            "tasa_exito": 80.0,
            "quita_promedio": 35.0,
            "tiempo_promedio_dias": 60,
            "salida_dicom_pct": 70.0,
            "muestra_suficiente": True,
        }

        result = format_stats_block(stats)

        # Check all sections from the template
        assert "Tasa de éxito:" in result
        assert "Quita promedio obtenida:" in result
        assert "Tiempo promedio de resolución:" in result
        assert "Salida de DICOM:" in result
        assert "INSTRUCCIONES PARA USAR ESTAS STATS:" in result

    def test_handles_missing_keys_with_defaults(self):
        """Missing keys should use default values (0)."""
        stats = {
            "total_casos": 15,
            "muestra_suficiente": True,
            # Other keys missing
        }

        result = format_stats_block(stats)

        assert "15 usuarios con perfil similar" in result
        assert "0%" in result  # Default for missing values

    def test_instruction_block_included(self):
        """The instruction block for the LLM should be included."""
        stats = {
            "total_casos": 12,
            "tasa_exito": 75.0,
            "quita_promedio": 30.0,
            "tiempo_promedio_dias": 50,
            "salida_dicom_pct": 60.0,
            "muestra_suficiente": True,
        }

        result = format_stats_block(stats)

        assert "Incorpora estos datos en las métricas" in result
        assert "casos similares reales" in result


class TestStatsBlockTemplate:
    """Tests for the STATS_BLOCK_TEMPLATE constant."""

    def test_template_has_all_placeholders(self):
        """Template should have all required format placeholders."""
        required_placeholders = [
            "{total_casos}",
            "{tasa_exito}",
            "{quita_promedio}",
            "{tiempo_promedio_dias}",
            "{salida_dicom_pct}",
        ]

        for placeholder in required_placeholders:
            assert placeholder in STATS_BLOCK_TEMPLATE, f"Missing placeholder: {placeholder}"

    def test_template_can_be_formatted(self):
        """Template should format without errors with all values."""
        formatted = STATS_BLOCK_TEMPLATE.format(
            total_casos=10,
            tasa_exito=50.0,
            quita_promedio=25.0,
            tiempo_promedio_dias=30,
            salida_dicom_pct=40.0,
        )

        assert "10 usuarios" in formatted
        assert "50.0%" in formatted
