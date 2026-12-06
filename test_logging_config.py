import logging
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from aiohttp.web_log import AccessLogger

from tinyllm.logging_config import TinyLLMAccessLogger


class AccessLogTests(unittest.TestCase):
    def setUp(self) -> None:
        self.logger = TinyLLMAccessLogger(logging.getLogger("test.access"))
        self.response = SimpleNamespace()

    def test_liveness_probe_is_not_logged(self):
        request = SimpleNamespace(path="/health/liveliness")

        with patch.object(AccessLogger, "log") as access_log:
            self.logger.log(request, self.response, 0.1)

        access_log.assert_not_called()

    def test_api_request_is_logged(self):
        request = SimpleNamespace(path="/v1/models")

        with patch.object(AccessLogger, "log") as access_log:
            self.logger.log(request, self.response, 0.1)

        access_log.assert_called_once_with(request, self.response, 0.1)


if __name__ == "__main__":
    unittest.main()
