"""Tests for opt-in translation provider selection and availability reporting."""

from __future__ import annotations

from dataclasses import replace

import pytest

from app.config import get_settings
from app.services.translation_models import (
    UnavailableEngine,
    check_availability,
    create_engine,
)
from app.services.translation_service import ModelLoadError, NLLBEngine


def test_nllb_is_the_default_and_creates_the_nllb_engine():
    engine = create_engine(replace(get_settings(), translation_provider="nllb"))
    assert isinstance(engine, NLLBEngine)
    assert engine.supported_directions == frozenset({"ne_to_en", "en_to_ne"})


def test_unknown_provider_is_reported_instead_of_substituted():
    engine = create_engine(
        replace(get_settings(), translation_provider="not-a-provider")
    )
    assert isinstance(engine, UnavailableEngine)
    with pytest.raises(ModelLoadError):
        engine.ensure_loaded()
    assert "not-a-provider" in engine.status()["detail"]


def test_official_hplt_marian_checkpoint_reports_unavailable():
    settings = replace(
        get_settings(),
        translation_provider="hplt",
        translation_model="HPLT/translate-ne-en-v2.0-hplt",
    )
    availability = check_availability("hplt", settings)
    assert availability.available is False
    assert "Marian" in availability.detail
    engine = create_engine(settings)
    with pytest.raises(ModelLoadError):
        engine.ensure_loaded()


def test_missing_indictrans_toolkit_is_reported(monkeypatch):
    monkeypatch.setattr(
        "app.services.translation_models._module_available",
        lambda name: name != "IndicTransToolkit",
    )
    availability = check_availability("indictrans2", get_settings())
    assert availability.available is False
    assert "IndicTransToolkit" in availability.detail
