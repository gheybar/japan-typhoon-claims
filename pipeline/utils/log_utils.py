# pipeline/utils/log_utils.py
import logging

def setup_logging(log_file='log.txt', level=logging.INFO):
    """
    Configure dual-destination logging: notebook cell output + file.

    Parameters
    ----------
    log_file : str
        Path to the log file (default: 'log.txt').
    level : int
        Minimum logging level (default: logging.INFO).

    Workflow
    --------
    1. Get the root logger and set its level.
    2. Remove any existing handlers to avoid duplicate output on re-runs.
    3. Attach a StreamHandler (prints to notebook cell / stdout).
    4. Attach a FileHandler (writes to log_file).
    5. Suppress noisy third-party loggers (HTTP client, vendor GeoEngine client) to WARNING.

    Returns
    -------
    None
        Configures the root logger in-place; does not return a value.

    """
    # Default formatter: timestamp - logger name (module path) - level - message
    default_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    # Create the main logger of the entire application
    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    # Clear existing handlers to prevent duplicates on repeated calls
    root_logger.handlers.clear()

    # Handler 1: Stream to notebook cell output (stdout)
    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(level)
    stream_handler.setFormatter(default_formatter)
    root_logger.addHandler(stream_handler)

    # Handler 2: File output
    # mode='w' ensures that the log file is overwritten on each run, preventing uncontrolled growth
    file_handler = logging.FileHandler(log_file, mode='w')
    file_handler.setLevel(level)
    file_handler.setFormatter(default_formatter)
    root_logger.addHandler(file_handler)

    # Suppress noisy third-party loggers to logging messages of WARNING and above
    for noisy in ('urllib3', 'bloomberg.geo.api.client'):
        logging.getLogger(noisy).setLevel(logging.WARNING)
