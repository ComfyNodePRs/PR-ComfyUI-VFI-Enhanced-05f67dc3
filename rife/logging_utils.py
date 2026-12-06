import logging


class VFIEnhancedLoggerAdapter(logging.LoggerAdapter):
    def process(self, message, kwargs):
        return f"[VFI Enhanced] {message}", kwargs


def get_logger(name):
    return VFIEnhancedLoggerAdapter(logging.getLogger(name), {})


def configure_console_logging(level=logging.INFO):
    logging.basicConfig(level=level, format="%(message)s")
