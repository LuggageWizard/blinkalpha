"""EEG blink + alpha-wave (eyes open/closed) detector."""
from .detectors import BlinkDetector, AlphaDetector, EyeStateMonitor, Event

__all__ = ["BlinkDetector", "AlphaDetector", "EyeStateMonitor", "Event"]
__version__ = "0.1.0"
