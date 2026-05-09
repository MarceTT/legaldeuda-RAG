"""
Tests for app/casos.py — Casos Citables for RAG Dual System.

Phase 5 Tasks:
- 5.1 Unit test anonymization: is_caso_eligible(), anonymize_outcome(), helpers
- 5.2 Unit test caso formatting: generate_caso_text(), format_casos_block()
- 5.3 Integration test vectorization endpoint: /internal/vectorize-caso
"""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch


# ══════════════════════════════════════════════════════════════
# 5.1 UNIT TESTS: ELIGIBILITY AND ANONYMIZATION
# ══════════════════════════════════════════════════════════════


class TestIsCasoEligible:
    """Tests for is_caso_eligible() function (VEC-1)."""

    def test_eligible_when_all_criteria_met(self):
        """VEC-1: Eligible when resultado=EXITOSO, rating>=4, quita>=50."""
        from app.casos import is_caso_eligible

        outcome = {
            "resultado": "EXITOSO",
            "rating": 5,
            "quita_obtenida": 60,
        }

        assert is_caso_eligible(outcome) is True

    def test_not_eligible_when_resultado_not_exitoso(self):
        """Should reject when resultado is not EXITOSO."""
        from app.casos import is_caso_eligible

        outcome = {
            "resultado": "PARCIAL",
            "rating": 5,
            "quita_obtenida": 60,
        }

        assert is_caso_eligible(outcome) is False

    def test_not_eligible_when_resultado_fallido(self):
        """Should reject when resultado is FALLIDO."""
        from app.casos import is_caso_eligible

        outcome = {
            "resultado": "FALLIDO",
            "rating": 5,
            "quita_obtenida": 60,
        }

        assert is_caso_eligible(outcome) is False

    def test_not_eligible_when_rating_below_threshold(self):
        """Should reject when rating < caso_min_rating (4)."""
        from app.casos import is_caso_eligible

        outcome = {
            "resultado": "EXITOSO",
            "rating": 3,  # Below threshold
            "quita_obtenida": 60,
        }

        assert is_caso_eligible(outcome) is False

    def test_not_eligible_when_rating_is_none(self):
        """Should reject when rating is None."""
        from app.casos import is_caso_eligible

        outcome = {
            "resultado": "EXITOSO",
            "rating": None,
            "quita_obtenida": 60,
        }

        assert is_caso_eligible(outcome) is False

    def test_not_eligible_when_quita_below_threshold(self):
        """Should reject when quita < caso_min_quita (50)."""
        from app.casos import is_caso_eligible

        outcome = {
            "resultado": "EXITOSO",
            "rating": 5,
            "quita_obtenida": 40,  # Below threshold
        }

        assert is_caso_eligible(outcome) is False

    def test_not_eligible_when_quita_is_none(self):
        """Should reject when quita_obtenida is None."""
        from app.casos import is_caso_eligible

        outcome = {
            "resultado": "EXITOSO",
            "rating": 5,
            "quita_obtenida": None,
        }

        assert is_caso_eligible(outcome) is False

    def test_eligible_at_exact_thresholds(self):
        """Edge case: Eligible when rating=4 and quita=50 (exact boundaries)."""
        from app.casos import is_caso_eligible

        outcome = {
            "resultado": "EXITOSO",
            "rating": 4,  # Exact threshold
            "quita_obtenida": 50,  # Exact threshold
        }

        assert is_caso_eligible(outcome) is True


class TestScrubPii:
    """Tests for _scrub_pii() helper (PRI-1, PRI-4)."""

    def test_removes_email_addresses(self):
        """PRI-1: Should replace emails with [EMAIL]."""
        from app.casos import _scrub_pii

        text = "Contactar a juan.perez@gmail.com para más info"
        result = _scrub_pii(text)

        assert "[EMAIL]" in result
        assert "juan.perez@gmail.com" not in result

    def test_removes_chilean_phone_numbers_with_prefix(self):
        """PRI-1: Should replace +56 phone numbers."""
        from app.casos import _scrub_pii

        text = "Mi teléfono es +56 9 1234 5678"
        result = _scrub_pii(text)

        assert "[TELEFONO]" in result
        assert "9 1234 5678" not in result

    def test_removes_chilean_phone_numbers_without_prefix(self):
        """PRI-1: Should replace 9-digit phone numbers."""
        from app.casos import _scrub_pii

        text = "Llamar al 912345678"
        result = _scrub_pii(text)

        assert "[TELEFONO]" in result
        assert "912345678" not in result

    def test_removes_rut_with_dots(self):
        """PRI-1: Should replace RUT format XX.XXX.XXX-X."""
        from app.casos import _scrub_pii

        text = "Mi RUT es 12.345.678-9"
        result = _scrub_pii(text)

        assert "[RUT]" in result
        assert "12.345.678-9" not in result

    def test_removes_rut_without_dots(self):
        """PRI-1: Should replace RUT format XXXXXXXX-X."""
        from app.casos import _scrub_pii

        text = "RUT: 12345678-K"
        result = _scrub_pii(text)

        assert "[RUT]" in result
        assert "12345678-K" not in result

    def test_removes_name_patterns(self):
        """PRI-4: Should replace "mi nombre es X" patterns."""
        from app.casos import _scrub_pii

        text = "Hola, mi nombre es Juan Pérez y necesito ayuda"
        result = _scrub_pii(text)

        assert "[NOMBRE]" in result
        assert "Juan Pérez" not in result

    def test_removes_me_llamo_patterns(self):
        """PRI-4: Should replace "me llamo X" patterns."""
        from app.casos import _scrub_pii

        text = "Me llamo María García"
        result = _scrub_pii(text)

        assert "[NOMBRE]" in result
        assert "María García" not in result

    def test_handles_empty_string(self):
        """Should return empty string for empty input."""
        from app.casos import _scrub_pii

        assert _scrub_pii("") == ""

    def test_handles_none(self):
        """Should return empty string for None input."""
        from app.casos import _scrub_pii

        assert _scrub_pii(None) == ""

    def test_handles_text_without_pii(self):
        """Should return original text (stripped) when no PII found."""
        from app.casos import _scrub_pii

        text = "  Logré renegociar mi deuda exitosamente  "
        result = _scrub_pii(text)

        assert result == "Logré renegociar mi deuda exitosamente"


class TestRoundToNearest:
    """Tests for _round_to_nearest() helper (PRI-2, PRI-3)."""

    def test_rounds_monto_to_nearest_100k(self):
        """PRI-2: Montos rounded to nearest 100,000."""
        from app.casos import _round_to_nearest

        # 2,350,000 → 2,400,000
        assert _round_to_nearest(2_350_000, 100_000) == 2_400_000
        # 2,349,999 → 2,300,000
        assert _round_to_nearest(2_349_999, 100_000) == 2_300_000

    def test_rounds_tiempo_to_nearest_5(self):
        """PRI-3: Tiempos rounded to nearest 5 days."""
        from app.casos import _round_to_nearest

        assert _round_to_nearest(47, 5) == 45
        assert _round_to_nearest(48, 5) == 50
        assert _round_to_nearest(52, 5) == 50
        assert _round_to_nearest(53, 5) == 55

    def test_handles_zero(self):
        """Should return 0 for 0 input."""
        from app.casos import _round_to_nearest

        assert _round_to_nearest(0, 100_000) == 0
        assert _round_to_nearest(0, 5) == 0

    def test_handles_exact_multiples(self):
        """Exact multiples should stay the same."""
        from app.casos import _round_to_nearest

        assert _round_to_nearest(3_000_000, 100_000) == 3_000_000
        assert _round_to_nearest(45, 5) == 45


class TestGetRangoMonto:
    """Tests for _get_rango_monto() helper (monto categorization)."""

    def test_menos_1m_category(self):
        """Montos < 1M should be 'menos_1m'."""
        from app.casos import _get_rango_monto

        assert _get_rango_monto(500_000) == "menos_1m"
        assert _get_rango_monto(999_999) == "menos_1m"

    def test_1m_5m_category(self):
        """Montos 1M-5M should be '1m_5m'."""
        from app.casos import _get_rango_monto

        assert _get_rango_monto(1_000_000) == "1m_5m"
        assert _get_rango_monto(3_000_000) == "1m_5m"
        assert _get_rango_monto(4_999_999) == "1m_5m"

    def test_5m_10m_category(self):
        """Montos 5M-10M should be '5m_10m'."""
        from app.casos import _get_rango_monto

        assert _get_rango_monto(5_000_000) == "5m_10m"
        assert _get_rango_monto(7_500_000) == "5m_10m"
        assert _get_rango_monto(9_999_999) == "5m_10m"

    def test_mas_10m_category(self):
        """Montos >= 10M should be 'mas_10m'."""
        from app.casos import _get_rango_monto

        assert _get_rango_monto(10_000_000) == "mas_10m"
        assert _get_rango_monto(50_000_000) == "mas_10m"


class TestAnonymizeOutcome:
    """Tests for anonymize_outcome() function (PRI-1 through PRI-4)."""

    def test_returns_anonymized_dict_with_required_fields(self):
        """Should return dict with all required fields for Qdrant payload."""
        from app.casos import anonymize_outcome

        outcome = {
            "resultado": "EXITOSO",
            "rating": 5,
            "quita_obtenida": 65,
            "tiempo_resolucion": 47,
            "alternativa_usada": "renegociacion_directa",
            "salida_dicom": True,
            "comentario": "Todo salió bien",
        }
        diagnostico = {
            "tipoDeuda": "consumo",
            "montoDeuda": 2_350_000,
        }

        result = anonymize_outcome(outcome, diagnostico)

        assert "caso_texto" in result
        assert "tipo_deuda" in result
        assert "rango_monto" in result
        assert "alternativa_usada" in result
        assert "quita_lograda" in result
        assert "tiempo_dias" in result
        assert "salida_dicom" in result

    def test_rounds_monto_to_100k(self):
        """PRI-2: Monto in caso_texto should be rounded to nearest 100k."""
        from app.casos import anonymize_outcome

        outcome = {"alternativa_usada": "test", "quita_obtenida": 50}
        diagnostico = {"montoDeuda": 2_350_000, "tipoDeuda": "consumo"}

        result = anonymize_outcome(outcome, diagnostico)

        # 2,350,000 rounds to 2,400,000
        assert "2,400,000" in result["caso_texto"]

    def test_rounds_tiempo_to_5_days(self):
        """PRI-3: Tiempo should be rounded to nearest 5 days."""
        from app.casos import anonymize_outcome

        outcome = {
            "tiempo_resolucion": 47,
            "alternativa_usada": "test",
            "quita_obtenida": 50,
        }
        diagnostico = {"montoDeuda": 1_000_000, "tipoDeuda": "consumo"}

        result = anonymize_outcome(outcome, diagnostico)

        assert result["tiempo_dias"] == 45
        assert "45 días" in result["caso_texto"]

    def test_rounds_quita_to_5_percent(self):
        """Quita should be rounded to nearest 5%."""
        from app.casos import anonymize_outcome

        outcome = {
            "quita_obtenida": 67,
            "alternativa_usada": "test",
        }
        diagnostico = {"montoDeuda": 1_000_000, "tipoDeuda": "consumo"}

        result = anonymize_outcome(outcome, diagnostico)

        assert result["quita_lograda"] == 65
        assert "65%" in result["caso_texto"]

    def test_scrubs_pii_from_comentario(self):
        """PRI-1, PRI-4: PII should be removed from comentario."""
        from app.casos import anonymize_outcome

        outcome = {
            "alternativa_usada": "test",
            "quita_obtenida": 50,
            "comentario": "Mi nombre es Juan Pérez, email: juan@test.com, RUT: 12.345.678-9",
        }
        diagnostico = {"montoDeuda": 1_000_000, "tipoDeuda": "consumo"}

        result = anonymize_outcome(outcome, diagnostico)

        assert "Juan Pérez" not in result["caso_texto"]
        assert "juan@test.com" not in result["caso_texto"]
        assert "12.345.678-9" not in result["caso_texto"]
        assert "[NOMBRE]" in result["caso_texto"]
        assert "[EMAIL]" in result["caso_texto"]
        assert "[RUT]" in result["caso_texto"]

    def test_handles_camelCase_keys(self):
        """Should handle both snake_case and camelCase keys."""
        from app.casos import anonymize_outcome

        outcome = {
            "alternativaUsada": "prescripcion",
            "quitaObtenida": 70,
            "tiempoResolucion": 30,
            "salidaDicom": True,
        }
        diagnostico = {
            "tipoDeuda": "hipotecario",
            "montoDeuda": 5_000_000,
        }

        result = anonymize_outcome(outcome, diagnostico)

        assert result["alternativa_usada"] == "prescripcion"
        assert result["tipo_deuda"] == "hipotecario"
        assert result["salida_dicom"] is True

    def test_handles_missing_optional_fields(self):
        """Should handle missing optional fields gracefully."""
        from app.casos import anonymize_outcome

        outcome = {}
        diagnostico = {}

        result = anonymize_outcome(outcome, diagnostico)

        assert result["tipo_deuda"] == "desconocido"
        assert result["alternativa_usada"] == "no_especificada"
        assert result["quita_lograda"] == 0
        assert result["tiempo_dias"] == 0

    def test_caso_texto_format(self):
        """caso_texto should follow the expected narrative format."""
        from app.casos import anonymize_outcome

        outcome = {
            "alternativa_usada": "liquidacion_voluntaria",
            "quita_obtenida": 80,
            "tiempo_resolucion": 120,
            "salida_dicom": True,
            "comentario": "Proceso largo pero exitoso",
        }
        diagnostico = {
            "tipoDeuda": "consumo",
            "montoDeuda": 8_000_000,
        }

        result = anonymize_outcome(outcome, diagnostico)
        texto = result["caso_texto"]

        assert "Caso de deuda consumo" in texto
        assert "liquidacion_voluntaria" in texto
        assert "quita del 80%" in texto
        assert "120 días" in texto
        assert "Salida de DICOM: Sí" in texto
        assert "Proceso largo pero exitoso" in texto


# ══════════════════════════════════════════════════════════════
# 5.2 UNIT TESTS: CASO FORMATTING (prompts.py)
# ══════════════════════════════════════════════════════════════


class TestFormatCasoIndividual:
    """Tests for format_caso_individual() function."""

    def test_formats_caso_with_all_fields(self):
        """Should format a caso with all fields correctly."""
        from app.prompts import format_caso_individual

        caso = {
            "tipo_deuda": "consumo",
            "rango_monto": "1m_5m",
            "alternativa_usada": "renegociacion_directa",
            "quita_lograda": 65,
            "tiempo_dias": 45,
            "salida_dicom": True,
        }

        result = format_caso_individual(caso, 1)

        assert "Caso 1:" in result
        assert "Tipo de deuda: consumo" in result
        assert "Rango de monto: 1m_5m" in result
        assert "Alternativa utilizada: renegociacion_directa" in result
        assert "Quita lograda: 65%" in result
        assert "Tiempo de resolución: 45 días" in result
        assert "con salida de DICOM" in result

    def test_formats_caso_without_dicom(self):
        """Should show 'sin cambio en DICOM' when salida_dicom is False."""
        from app.prompts import format_caso_individual

        caso = {
            "tipo_deuda": "hipotecario",
            "rango_monto": "mas_10m",
            "alternativa_usada": "defensa_judicial",
            "quita_lograda": 30,
            "tiempo_dias": 180,
            "salida_dicom": False,
        }

        result = format_caso_individual(caso, 2)

        assert "Caso 2:" in result
        assert "sin cambio en DICOM" in result

    def test_handles_missing_fields(self):
        """Should use defaults for missing fields."""
        from app.prompts import format_caso_individual

        caso = {}

        result = format_caso_individual(caso, 1)

        assert "no especificado" in result
        assert "0%" in result
        assert "0 días" in result


class TestFormatCasosBlock:
    """Tests for format_casos_block() function (PRO-1, PRO-2)."""

    def test_returns_empty_string_for_empty_list(self):
        """Should return empty string when no casos provided."""
        from app.prompts import format_casos_block

        result = format_casos_block([])

        assert result == ""

    def test_returns_empty_string_for_none(self):
        """Should return empty string when casos is None-ish."""
        from app.prompts import format_casos_block

        result = format_casos_block(None)

        assert result == ""

    def test_formats_single_caso(self):
        """Should format a single caso correctly."""
        from app.prompts import format_casos_block

        casos = [
            {
                "tipo_deuda": "consumo",
                "rango_monto": "1m_5m",
                "alternativa_usada": "prescripcion",
                "quita_lograda": 100,
                "tiempo_dias": 30,
                "salida_dicom": True,
            }
        ]

        result = format_casos_block(casos)

        assert "CASOS REALES DE REFERENCIA:" in result
        assert "Caso 1:" in result
        assert "consumo" in result
        assert "INSTRUCCIONES PARA USAR ESTOS CASOS:" in result

    def test_formats_multiple_casos(self):
        """Should format multiple casos with correct numbering."""
        from app.prompts import format_casos_block

        casos = [
            {"tipo_deuda": "consumo", "quita_lograda": 60},
            {"tipo_deuda": "hipotecario", "quita_lograda": 40},
            {"tipo_deuda": "automotriz", "quita_lograda": 70},
        ]

        result = format_casos_block(casos)

        assert "Caso 1:" in result
        assert "Caso 2:" in result
        assert "Caso 3:" in result
        assert "consumo" in result
        assert "hipotecario" in result
        assert "automotriz" in result

    def test_includes_instruction_block(self):
        """PRO-3: Should include instructions for natural citation."""
        from app.prompts import format_casos_block

        casos = [{"tipo_deuda": "consumo", "quita_lograda": 50}]

        result = format_casos_block(casos)

        assert "un usuario en situación similar logró" in result
        assert "preséntalos como experiencias reales" in result


# ══════════════════════════════════════════════════════════════
# 5.3 INTEGRATION TESTS: VECTORIZATION ENDPOINT
# ══════════════════════════════════════════════════════════════


class TestVectorizeCasoEndpoint:
    """Integration tests for POST /internal/vectorize-caso endpoint."""

    @pytest.mark.asyncio
    async def test_endpoint_returns_200_and_queues_task(self):
        """Should return 200 and queue background task when case_rag enabled."""
        from fastapi.testclient import TestClient
        from app.config import settings
        from app.main import app

        # Temporarily enable case_rag for this test
        original_value = settings.enable_case_rag

        try:
            # Monkeypatch settings directly (Pydantic settings are mutable)
            object.__setattr__(settings, 'enable_case_rag', True)

            with patch("app.main.vectorize_caso", new_callable=AsyncMock) as mock_vectorize:
                mock_vectorize.return_value = True

                client = TestClient(app)

                response = client.post(
                    "/internal/vectorize-caso",
                    json={"outcome_id": "test-outcome-123"},
                )

                assert response.status_code == 200
                data = response.json()
                assert data["status"] == "queued"
                assert data["outcome_id"] == "test-outcome-123"
        finally:
            # Restore original value
            object.__setattr__(settings, 'enable_case_rag', original_value)

    @pytest.mark.asyncio
    async def test_endpoint_returns_skipped_when_disabled(self):
        """Should return skipped when case_rag is disabled."""
        from fastapi.testclient import TestClient
        from app.config import settings
        from app.main import app

        # Default is False, but let's be explicit
        original_value = settings.enable_case_rag

        try:
            object.__setattr__(settings, 'enable_case_rag', False)

            client = TestClient(app)

            response = client.post(
                "/internal/vectorize-caso",
                json={"outcome_id": "test-outcome-123"},
            )

            assert response.status_code == 200
            data = response.json()
            assert data["status"] == "skipped"
            assert data["reason"] == "case_rag_disabled"
        finally:
            object.__setattr__(settings, 'enable_case_rag', original_value)

    @pytest.mark.asyncio
    async def test_endpoint_requires_outcome_id(self):
        """Should return 422 when outcome_id is missing."""
        from fastapi.testclient import TestClient
        from app.main import app

        client = TestClient(app)

        response = client.post(
            "/internal/vectorize-caso",
            json={},
        )

        assert response.status_code == 422


class TestVectorizeCasoFunction:
    """Integration tests for vectorize_caso() function."""

    @pytest.mark.asyncio
    async def test_vectorize_caso_eligible_outcome(self):
        """Should vectorize an eligible outcome."""
        # Mock all external dependencies
        mock_pool = MagicMock()
        mock_conn = AsyncMock()
        mock_pool.acquire.return_value.__aenter__ = AsyncMock(return_value=mock_conn)
        mock_pool.acquire.return_value.__aexit__ = AsyncMock(return_value=None)

        # Mock database response
        mock_conn.fetchrow = AsyncMock(
            return_value={
                "id": "outcome-123",
                "resultado": "EXITOSO",
                "alternativaUsada": "renegociacion_directa",
                "quitaObtenida": 60,
                "tiempoResolucion": 45,
                "salidaDicom": True,
                "comentario": "Todo bien",
                "rating": 5,
                "tipoDeuda": "consumo",
                "montoDeuda": 3_000_000,
            }
        )

        mock_qdrant = MagicMock()
        mock_embeddings = MagicMock()
        mock_embeddings.embed_documents.return_value = [[0.1] * 1024]

        import app.casos as casos_module

        with patch.object(casos_module, "_pool", mock_pool), \
             patch("app.casos.QdrantClient", return_value=mock_qdrant), \
             patch("app.casos.NvidiaEmbeddings", return_value=mock_embeddings), \
             patch("app.casos.ensure_casos_collection_exists"):

            from app.casos import vectorize_caso

            result = await vectorize_caso("outcome-123")

        assert result is True
        mock_qdrant.upsert.assert_called_once()

    @pytest.mark.asyncio
    async def test_vectorize_caso_ineligible_outcome(self):
        """Should not vectorize an ineligible outcome (low rating)."""
        mock_pool = MagicMock()
        mock_conn = AsyncMock()
        mock_pool.acquire.return_value.__aenter__ = AsyncMock(return_value=mock_conn)
        mock_pool.acquire.return_value.__aexit__ = AsyncMock(return_value=None)

        # Mock database response with low rating
        mock_conn.fetchrow = AsyncMock(
            return_value={
                "id": "outcome-123",
                "resultado": "EXITOSO",
                "alternativaUsada": "renegociacion_directa",
                "quitaObtenida": 60,
                "tiempoResolucion": 45,
                "salidaDicom": True,
                "comentario": "Todo bien",
                "rating": 2,  # Below threshold
                "tipoDeuda": "consumo",
                "montoDeuda": 3_000_000,
            }
        )

        mock_qdrant = MagicMock()

        import app.casos as casos_module

        with patch.object(casos_module, "_pool", mock_pool), \
             patch("app.casos.QdrantClient", return_value=mock_qdrant):

            from app.casos import vectorize_caso

            result = await vectorize_caso("outcome-123")

        assert result is False
        mock_qdrant.upsert.assert_not_called()

    @pytest.mark.asyncio
    async def test_vectorize_caso_not_found(self):
        """Should return False when outcome not found."""
        mock_pool = MagicMock()
        mock_conn = AsyncMock()
        mock_pool.acquire.return_value.__aenter__ = AsyncMock(return_value=mock_conn)
        mock_pool.acquire.return_value.__aexit__ = AsyncMock(return_value=None)

        # Mock database response: not found
        mock_conn.fetchrow = AsyncMock(return_value=None)

        import app.casos as casos_module

        with patch.object(casos_module, "_pool", mock_pool):
            from app.casos import vectorize_caso

            result = await vectorize_caso("nonexistent-id")

        assert result is False

    @pytest.mark.asyncio
    async def test_vectorize_caso_upsert_uses_outcome_id_hash(self):
        """VEC-5: Should use outcome_id hash as point ID for updates."""
        mock_pool = MagicMock()
        mock_conn = AsyncMock()
        mock_pool.acquire.return_value.__aenter__ = AsyncMock(return_value=mock_conn)
        mock_pool.acquire.return_value.__aexit__ = AsyncMock(return_value=None)

        mock_conn.fetchrow = AsyncMock(
            return_value={
                "id": "outcome-123",
                "resultado": "EXITOSO",
                "alternativaUsada": "test",
                "quitaObtenida": 50,
                "tiempoResolucion": 30,
                "salidaDicom": False,
                "comentario": "",
                "rating": 4,
                "tipoDeuda": "consumo",
                "montoDeuda": 1_000_000,
            }
        )

        mock_qdrant = MagicMock()
        mock_embeddings = MagicMock()
        mock_embeddings.embed_documents.return_value = [[0.1] * 1024]

        import app.casos as casos_module

        with patch.object(casos_module, "_pool", mock_pool), \
             patch("app.casos.QdrantClient", return_value=mock_qdrant), \
             patch("app.casos.NvidiaEmbeddings", return_value=mock_embeddings), \
             patch("app.casos.ensure_casos_collection_exists"):

            from app.casos import vectorize_caso

            result = await vectorize_caso("outcome-123")

        assert result is True

        # Verify upsert was called with hashed ID
        upsert_call = mock_qdrant.upsert.call_args
        points = upsert_call.kwargs.get("points") or upsert_call[1].get("points")
        
        assert len(points) == 1
        point = points[0]
        # Point ID should be the hash of outcome_id
        expected_id = abs(hash("outcome-123")) % (2**63)
        assert point.id == expected_id
        # Payload should contain original outcome_id
        assert point.payload["outcome_id"] == "outcome-123"
