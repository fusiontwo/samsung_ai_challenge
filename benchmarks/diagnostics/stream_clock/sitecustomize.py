"""Install the same diagnostic hooks in both immutable vLLM images."""
import os

if os.environ.get("HERMES_STREAM_CLOCK") == "1":
    from vllm import plugins

    original = plugins.load_general_plugins

    def load_with_clock():
        original()
        from stream_clock_hooks import install
        install()

    plugins.load_general_plugins = load_with_clock
