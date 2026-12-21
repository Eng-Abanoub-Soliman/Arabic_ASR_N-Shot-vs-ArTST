"""Decoupled FastAPI inference backend for the Arabic ASR Phase 2 web app.

Wraps the existing ``app.gradio_demo`` orchestration helpers (``DemoConfig``,
``ModelCache``, ``run_both_detailed``, ``load_benchmark_summary_table``) and
``src/`` model wrappers so the Next.js frontend runs against the exact same
inference, normalization, and latency measurement logic with zero duplication.
"""
