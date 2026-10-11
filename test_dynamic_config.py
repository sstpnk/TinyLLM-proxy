import os
import tempfile
import textwrap
import unittest
import zipfile
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tinyllm import app as tinyllm_app
from tinyllm import handlers
from tinyllm.config import ConfigError, _extract_dynamic_yaml, load_config_with_dynamic


TEST_ENV = {
    "TINYLLM_API_KEYS": "test-key",
    "TINYLLM_ADMIN_TOKEN": "test-admin",
}


BASE_CONFIG = """
server:
  host: 127.0.0.1
  port: 4999
auth:
  api_keys_env: TINYLLM_API_KEYS
admin:
  token_env: TINYLLM_ADMIN_TOKEN
routing:
  cooldown_seconds: 60
  max_attempts: 1
timeouts:
  connect_seconds: 5
  response_seconds: 10
  stream_idle_seconds: 15
providers:
  openrouter:
    type: openai-compatible
    base_url: https://static-openrouter.example/v1
    api_key_env: OPENROUTER_API_KEY
routes:
  agent-auto:
    - provider: openrouter
      model: static-agent-model
  local-only:
    - provider: openrouter
      model: local-only-model
"""


DYNAMIC_CONFIG = """
metadata:
  schema_version: 1
  generated_by: free-ai-model-router
  generated_at: "2026-10-11T11:23:39+00:00"
providers:
  openrouter:
    type: openai-compatible
    base_url: https://dynamic-openrouter.example/v1
    api_key_env: OPENROUTER_API_KEY
  deepseek2api:
    type: openai-compatible
    base_url: https://deepseek.stpnk.tech/v1
    api_key_env: DEEPSEEK2API_API_KEY
routing:
  cooldown_seconds: 300
  max_attempts: 2
timeouts:
  connect_seconds: 30
routes:
  agent-auto:
    - provider: openrouter
      model: poolside/laguna-s-2.1:free
  coding-auto-generated:
    - provider: openrouter
      model: poolside/laguna-s-2.1:free
    - provider: deepseek2api
      model: deepseek-v4-flash
    - provider: deepseek2api
      model: deepseek-v4-pro
  empty-route: []
"""


class DynamicConfigTests(unittest.TestCase):
    def write_config(self, directory: str, name: str, content: str) -> str:
        path = Path(directory) / name
        path.write_text(textwrap.dedent(content).strip() + "\n", encoding="utf-8")
        return str(path)

    def load_pair(self, base: str = BASE_CONFIG, dynamic: str = DYNAMIC_CONFIG):
        with tempfile.TemporaryDirectory() as tmp:
            base_path = self.write_config(tmp, "config.yaml", base)
            dynamic_path = self.write_config(tmp, "dynamic.yaml", dynamic)
            with patch.dict(os.environ, TEST_ENV, clear=False):
                return load_config_with_dynamic(
                    base_path,
                    dynamic_path=dynamic_path,
                    strict_dynamic=True,
                )

    def test_dynamic_config_adds_provider_routes_and_raw_models(self):
        config = self.load_pair()

        self.assertTrue(config.dynamic_config_applied)
        self.assertIn("deepseek2api", config.providers)
        self.assertIn("coding-auto-generated", config.routes)
        self.assertIn("deepseek2api/deepseek-v4-flash", config.routes)

        raw_route = config.routes["deepseek2api/deepseek-v4-flash"]
        self.assertEqual(raw_route.route_type, "raw_model")
        self.assertEqual(raw_route.source, "dynamic")
        self.assertEqual(raw_route.provider, "deepseek2api")
        self.assertEqual(raw_route.vendor, "deepseek")
        self.assertEqual(raw_route.upstream_model, "deepseek-v4-flash")

        entry = handlers._model_entry(
            "deepseek2api/deepseek-v4-flash",
            raw_route,
            1700000000,
            config,
        )
        self.assertEqual(entry["route_type"], "raw_model")
        self.assertEqual(entry["provider"], "deepseek2api")
        self.assertEqual(entry["vendor"], "deepseek")
        self.assertEqual(entry["model_name"], "deepseek-v4-flash")
        self.assertEqual(entry["upstream_model"], "deepseek-v4-flash")

    def test_dynamic_routes_override_same_named_base_routes(self):
        config = self.load_pair()

        self.assertEqual(
            [step.model for step in config.routes["agent-auto"].steps],
            ["poolside/laguna-s-2.1:free"],
        )
        self.assertEqual(config.routes["agent-auto"].source, "dynamic")
        self.assertEqual(config.routes["agent-auto"].route_type, "route")

    def test_base_routes_missing_from_dynamic_layer_are_kept(self):
        config = self.load_pair()

        self.assertEqual(
            [step.model for step in config.routes["local-only"].steps],
            ["local-only-model"],
        )
        self.assertEqual(config.routes["local-only"].source, "static")

    def test_static_providers_win_name_conflicts(self):
        config = self.load_pair()

        self.assertEqual(
            config.providers["openrouter"].base_url,
            "https://static-openrouter.example/v1",
        )

    def test_dynamic_generated_at_is_exposed(self):
        config = self.load_pair()

        self.assertEqual(
            config.dynamic_config_generated_at,
            "2026-10-11T11:23:39+00:00",
        )

    def test_dynamic_body_is_applied_without_a_file_on_disk(self):
        with tempfile.TemporaryDirectory() as tmp:
            base_path = self.write_config(tmp, "config.yaml", BASE_CONFIG)
            dynamic_path = str(Path(tmp) / "dynamic" / "tinyllm-router-config.yaml")
            with patch.dict(os.environ, TEST_ENV, clear=False):
                config = load_config_with_dynamic(
                    base_path,
                    dynamic_path=dynamic_path,
                    dynamic_data=DYNAMIC_CONFIG,
                    strict_dynamic=True,
                )

        self.assertTrue(config.dynamic_config_applied)
        self.assertEqual(config.dynamic_config_path, dynamic_path)
        self.assertFalse(Path(dynamic_path).exists())
        self.assertIn("coding-auto-generated", config.routes)

    def test_dynamic_config_keeps_static_server_auth_and_admin(self):
        config = self.load_pair()

        self.assertEqual(config.host, "127.0.0.1")
        self.assertEqual(config.port, 4999)
        self.assertEqual(config.api_keys, {"test-key"})
        self.assertEqual(config.admin_token, "test-admin")

    def test_dynamic_config_raises_max_attempts_to_longest_route(self):
        config = self.load_pair()

        self.assertEqual(config.max_attempts, 3)

    def test_empty_dynamic_routes_are_rejected(self):
        dynamic = """
        metadata:
          schema_version: 1
        providers:
          deepseek2api:
            type: openai-compatible
            base_url: https://deepseek.stpnk.tech/v1
            api_key_env: DEEPSEEK2API_API_KEY
        routes:
          agent-auto-pay: []
        """

        with self.assertRaisesRegex(ConfigError, "no non-empty routes"):
            self.load_pair(dynamic=dynamic)

    def test_unknown_provider_in_dynamic_route_is_rejected(self):
        dynamic = """
        metadata:
          schema_version: 1
        routes:
          broken:
            - provider: missing-provider
              model: model-a
        """

        with self.assertRaisesRegex(ConfigError, "unknown provider"):
            self.load_pair(dynamic=dynamic)

    def test_inline_secret_in_dynamic_yaml_is_rejected(self):
        dynamic = """
        metadata:
          schema_version: 1
        providers:
          bad:
            type: openai-compatible
            base_url: https://bad.example/v1
            api_key: sk-inline-secret
            api_key_env: BAD_API_KEY
        routes:
          bad-route:
            - provider: bad
              model: model-a
        """

        with self.assertRaisesRegex(ConfigError, "inline secret"):
            self.load_pair(dynamic=dynamic)

    def test_invalid_dynamic_yaml_keeps_base_config_in_non_strict_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            base_path = self.write_config(tmp, "config.yaml", BASE_CONFIG)
            dynamic_path = self.write_config(tmp, "dynamic.yaml", "not-a-mapping")
            with patch.dict(os.environ, TEST_ENV, clear=False):
                config = load_config_with_dynamic(
                    base_path,
                    dynamic_path=dynamic_path,
                    strict_dynamic=False,
                )

        self.assertFalse(config.dynamic_config_applied)
        self.assertIn("agent-auto", config.routes)
        self.assertIsNotNone(config.dynamic_config_error)

    def test_github_artifact_zip_extraction_uses_router_member(self):
        payload = b"metadata:\n  schema_version: 1\nroutes: {}\n"
        buf = BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("other.txt", "ignore")
            zf.writestr("output/tinyllm-router-config.yaml", payload)

        self.assertEqual(_extract_dynamic_yaml(buf.getvalue()), payload)


class DynamicReloadTests(unittest.IsolatedAsyncioTestCase):
    def write_config(self, directory: str, name: str, content: str) -> str:
        path = Path(directory) / name
        path.write_text(textwrap.dedent(content).strip() + "\n", encoding="utf-8")
        return str(path)

    def build_app(self, config):
        state = SimpleNamespace(config=config)
        provider = SimpleNamespace(config=config)
        return {
            "config": config,
            "state": state,
            "provider": provider,
        }

    async def test_refresh_replaces_app_state_and_provider_config(self):
        updated_dynamic = DYNAMIC_CONFIG.replace(
            "deepseek-v4-pro",
            "deepseek-v4-reasoner",
        )

        with tempfile.TemporaryDirectory() as tmp:
            base_path = self.write_config(tmp, "config.yaml", BASE_CONFIG)
            dynamic_path = self.write_config(tmp, "dynamic.yaml", DYNAMIC_CONFIG)
            with patch.dict(os.environ, TEST_ENV, clear=False):
                config = load_config_with_dynamic(
                    base_path,
                    dynamic_path=dynamic_path,
                    strict_dynamic=True,
                )
                app = self.build_app(config)
                Path(dynamic_path).write_text(
                    textwrap.dedent(updated_dynamic).strip() + "\n",
                    encoding="utf-8",
                )

                new_signature = await tinyllm_app._refresh_dynamic_config_if_needed(
                    app,
                    None,
                )

        self.assertIsNotNone(new_signature)
        self.assertIs(app["config"], app["state"].config)
        self.assertIs(app["config"], app["provider"].config)
        self.assertIn("deepseek2api/deepseek-v4-reasoner", app["config"].routes)

    async def test_downloaded_config_is_applied_when_disk_is_read_only(self):
        body = (textwrap.dedent(DYNAMIC_CONFIG).strip() + "\n").encode()
        env = dict(
            TEST_ENV,
            TINYLLM_DYNAMIC_CONFIG_URL="https://example.test/router.yaml",
        )

        with tempfile.TemporaryDirectory() as tmp:
            base_path = self.write_config(tmp, "config.yaml", BASE_CONFIG)
            dynamic_path = str(Path(tmp) / "read-only" / "router.yaml")
            with patch.dict(os.environ, env, clear=False):
                config = load_config_with_dynamic(base_path, dynamic_path=dynamic_path)
                self.assertFalse(config.dynamic_config_applied)

                app = self.build_app(config)
                with patch.object(
                    tinyllm_app, "fetch_dynamic_config", return_value=body
                ), patch.object(
                    tinyllm_app,
                    "persist_dynamic_config",
                    side_effect=PermissionError(13, "Permission denied"),
                ), self.assertLogs("tinyllm", level="WARNING") as captured:
                    signature = await tinyllm_app._refresh_dynamic_config_if_needed(
                        app,
                        None,
                    )

        self.assertTrue(
            any("persist failed" in line for line in captured.output),
            captured.output,
        )
        self.assertIsNotNone(signature)
        self.assertTrue(app["config"].dynamic_config_applied)
        self.assertEqual(
            app["config"].dynamic_config_generated_at,
            "2026-10-11T11:23:39+00:00",
        )
        self.assertIn("coding-auto-generated", app["config"].routes)
        self.assertFalse(Path(dynamic_path).exists())

    async def test_repeated_refresh_of_same_body_is_skipped(self):
        body = (textwrap.dedent(DYNAMIC_CONFIG).strip() + "\n").encode()
        env = dict(
            TEST_ENV,
            TINYLLM_DYNAMIC_CONFIG_URL="https://example.test/router.yaml",
        )

        with tempfile.TemporaryDirectory() as tmp:
            base_path = self.write_config(tmp, "config.yaml", BASE_CONFIG)
            dynamic_path = self.write_config(tmp, "dynamic.yaml", DYNAMIC_CONFIG)
            with patch.dict(os.environ, env, clear=False):
                config = load_config_with_dynamic(
                    base_path,
                    dynamic_path=dynamic_path,
                    strict_dynamic=True,
                )
                app = self.build_app(config)
                with patch.object(
                    tinyllm_app, "fetch_dynamic_config", return_value=body
                ), patch.object(
                    tinyllm_app, "persist_dynamic_config", return_value=False
                ) as persist:
                    first = await tinyllm_app._refresh_dynamic_config_if_needed(
                        app,
                        None,
                    )
                    applied = app["config"]
                    second = await tinyllm_app._refresh_dynamic_config_if_needed(
                        app,
                        first,
                    )

        self.assertEqual(first, second)
        self.assertIs(app["config"], applied)
        self.assertEqual(persist.call_count, 1)


    async def test_persist_is_retried_after_a_failed_write(self):
        body = (textwrap.dedent(DYNAMIC_CONFIG).strip() + "\n").encode()
        env = dict(
            TEST_ENV,
            TINYLLM_DYNAMIC_CONFIG_URL="https://example.test/router.yaml",
        )

        with tempfile.TemporaryDirectory() as tmp:
            base_path = self.write_config(tmp, "config.yaml", BASE_CONFIG)
            dynamic_path = self.write_config(tmp, "dynamic.yaml", DYNAMIC_CONFIG)
            with patch.dict(os.environ, env, clear=False):
                config = load_config_with_dynamic(
                    base_path,
                    dynamic_path=dynamic_path,
                    strict_dynamic=True,
                )
                app = self.build_app(config)
                with patch.object(
                    tinyllm_app, "fetch_dynamic_config", return_value=body
                ), patch.object(
                    tinyllm_app,
                    "persist_dynamic_config",
                    side_effect=[PermissionError(13, "Permission denied"), False],
                ) as persist, self.assertLogs("tinyllm", level="WARNING"):
                    first = await tinyllm_app._refresh_dynamic_config_if_needed(
                        app,
                        None,
                    )
                    applied = app["config"]
                    second = await tinyllm_app._refresh_dynamic_config_if_needed(
                        app,
                        first,
                    )

        self.assertEqual(first, second)
        self.assertEqual(persist.call_count, 2)
        self.assertIs(app["config"], applied)


class RepeatLoggerTests(unittest.TestCase):
    def test_repeat_logger_warns_once_per_distinct_message(self):
        repeat = tinyllm_app._RepeatLogger("boom")

        with self.assertLogs("tinyllm", level="DEBUG") as captured:
            repeat.failure("first")
            repeat.failure("first")
            repeat.failure("second")
            repeat.reset()
            repeat.failure("first")

        warnings = [line for line in captured.output if "WARNING" in line]
        self.assertEqual(len(warnings), 3)


if __name__ == "__main__":
    unittest.main()
