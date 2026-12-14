import logging
import os

from config.ConfigManager import config_manager
from util.ProjectRoot import get_project_root


def setup_logging(name: str = "BadmintonAgent") -> logging.Logger:
    logger = logging.getLogger(name)
    level_name = str(config_manager.get("server.logger.level", "INFO")).upper()
    level = getattr(logging, level_name, logging.INFO)
    logger.setLevel(level)

    if not logger.handlers:
        formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
        logger_file = config_manager.get("server.logger.file")
        if logger_file:
            log_path = get_project_root() / logger_file
            os.makedirs(log_path.parent, exist_ok=True)
            file_handler = logging.FileHandler(log_path, encoding="utf-8")
            file_handler.setLevel(level)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

        console_handler = logging.StreamHandler()
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    return logger


logger = setup_logging()
