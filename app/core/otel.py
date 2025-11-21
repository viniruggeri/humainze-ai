"""OpenTelemetry configuration for traces, metrics, and logs."""
from typing import Optional

from opentelemetry import metrics, trace
from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

from app.core.config import get_settings

tracer: Optional[trace.Tracer] = None
meter: Optional[metrics.Meter] = None


def setup_otel() -> None:
    """Initialize OpenTelemetry with OTLP exporters."""
    global tracer, meter
    settings = get_settings()

    if not settings.otel_enabled:
        return

    # Resource attributes
    resource = Resource.create(
        {
            "service.name": settings.otel_service_name,
            "service.version": settings.app_version,
            "deployment.environment": "production" if not settings.debug else "development",
        }
    )

    # Trace Provider
    trace_provider = TracerProvider(resource=resource)
    otlp_trace_exporter = OTLPSpanExporter(
        endpoint=settings.otel_endpoint.replace("/traces", "/v1/traces"),
        timeout=settings.otel_export_timeout,
    )
    trace_provider.add_span_processor(BatchSpanProcessor(otlp_trace_exporter))
    trace.set_tracer_provider(trace_provider)
    tracer = trace.get_tracer(__name__)

    # Metrics Provider
    otlp_metric_exporter = OTLPMetricExporter(
        endpoint=settings.otel_endpoint.replace("/traces", "/v1/metrics"),
        timeout=settings.otel_export_timeout,
    )
    metric_reader = PeriodicExportingMetricReader(otlp_metric_exporter, export_interval_millis=60000)
    meter_provider = MeterProvider(resource=resource, metric_readers=[metric_reader])
    metrics.set_meter_provider(meter_provider)
    meter = metrics.get_meter(__name__)

    # Instrument libraries
    HTTPXClientInstrumentor().instrument()


def instrument_fastapi(app: any) -> None:
    """Instrument FastAPI application with OpenTelemetry."""
    settings = get_settings()
    if settings.otel_enabled:
        FastAPIInstrumentor.instrument_app(app)


def get_tracer() -> trace.Tracer:
    """Get the global tracer instance."""
    if tracer is None:
        return trace.get_tracer(__name__)
    return tracer


def get_meter() -> metrics.Meter:
    """Get the global meter instance."""
    if meter is None:
        return metrics.get_meter(__name__)
    return meter


from typing import Any  # noqa: E402
